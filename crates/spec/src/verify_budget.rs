//! Online acceptance-calibrated verify-row budget allocator for single- and
//! multi-lane speculative decoding.
//!
//! Balances expected accepted tokens per round against target verification
//! step cost across dense and sparse Mixture-of-Experts (`SparseMoe`) regimes:
//! - Models coupon-collector active-expert growth `E * (1 - (1 - k / E)^R)`
//!   and register/tile regime transitions (`_m1`/`_m8` indirect GEMV, `<= 16`
//!   indirect GEMV, and FP16 vs W4A8 bucketed grouped GEMM).
//! - Refines per-concurrency (`1..=8` lanes) marginal row cost online from
//!   observed verification wall-clock durations via an exponentially weighted
//!   covariance tracker (`CostLine`) anchored across step cliffs, with bounded
//!   periodic `+1` row exploration when row variance collapses.
//! - Allocates a cross-lane best-first verify budget (`proposals_per_lane`)
//!   maximizing expected useful tokens per unit round time.

/// Maximum concurrent speculative lanes tracked by [`VerifyBudget`].
pub const MAX_VERIFY_LANES: usize = 8;

const DEFAULT_EWMA_ALPHA: f64 = 0.12;
const MIN_OBSERVATIONS_FOR_EMPIRICAL: u64 = 4;
const MIN_ROW_VARIANCE_FOR_SLOPE: f64 = 0.75;
const EXPLORE_PERIOD_STEPS: u64 = 24;

/// Target architecture cost regime used to seed [`VerifyBudget`] before and
/// alongside online step-time observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VerifyCostRegime {
    /// Dense transformer target where small-batch verify cost grows gently
    /// with row count up to the hardware matrix tile width.
    Dense {
        /// Marginal verify cost per additional row relative to a 1-row step.
        per_row_slope: f32,
    },
    /// Sparse Mixture-of-Experts target where disjoint token routing wakes
    /// `E * (1 - (1 - top_k / E)^R)` experts per MoE layer.
    SparseMoe {
        /// Total routed experts per MoE layer (`E`).
        num_experts: usize,
        /// Active experts selected per token (`top_k`).
        top_k: usize,
        /// Fraction of 1-token step latency attributable to MoE expert weights
        /// (`0.0..=1.0`; e.g. `0.25` when 1-token active experts equal ~25% of
        /// total per-step bytes+overhead).
        moe_weight_share: f32,
        /// Maximum total batch rows served by register-tiled `_m8` indirect GEMV.
        register_gemv_cap: usize,
        /// Maximum total batch rows served by indirect GEMV before switching
        /// to bucketed grouped GEMM.
        indirect_gemv_cap: usize,
        /// Minimum total batch rows at which W4A8 grouped MoE GEMM activates
        /// (`None` when activations stay in `BF16`/`FP16`/`FP32`).
        w4a8_cutoff: Option<usize>,
    },
}

impl Default for VerifyCostRegime {
    fn default() -> Self {
        Self::Dense {
            per_row_slope: 0.025,
        }
    }
}

impl VerifyCostRegime {
    /// Standard regime preset for `128`-expert `top-8` looped Sparse-MoE
    /// targets (`indirect_gemv_cap = 16`, `_m8` cap `8`).
    pub const fn looped_moe_128_top8(use_w4a8: bool) -> Self {
        Self::SparseMoe {
            num_experts: 128,
            top_k: 8,
            moe_weight_share: 0.25,
            register_gemv_cap: 8,
            indirect_gemv_cap: 16,
            w4a8_cutoff: if use_w4a8 { Some(16) } else { None },
        }
    }

    /// Apple10+ TensorOps regime preset for `128`-expert `top-8` looped Sparse-MoE
    /// targets (`1..=8` `_m8`/`hw2` indirect GEMV, `>= 9` bucketed Metal 4 TensorOps
    /// GEMM `m16`/`m32`/`m64`, and W4A8 at `>= 32` rows).
    pub const fn looped_moe_128_top8_tensor(use_w4a8: bool) -> Self {
        Self::SparseMoe {
            num_experts: 128,
            top_k: 8,
            moe_weight_share: 0.24,
            register_gemv_cap: 1,
            indirect_gemv_cap: 1,
            w4a8_cutoff: if use_w4a8 { Some(32) } else { None },
        }
    }

    /// Universal / Apple8 regime preset for `512`-expert `top-16` Sparse-MoE
    /// targets (`indirect_gemv_cap = 16`, `_m8` register GEMV cap `8`, e.g.
    /// `Hy4-flash` + `DFly2` Tree-8 verify on M2 Ultra).
    pub const fn sparse_moe_512_top16(use_w4a8: bool) -> Self {
        Self::SparseMoe {
            num_experts: 512,
            top_k: 16,
            moe_weight_share: 0.28,
            register_gemv_cap: 8,
            indirect_gemv_cap: 16,
            w4a8_cutoff: if use_w4a8 { Some(16) } else { None },
        }
    }

    /// Apple10+ TensorOps regime preset for `512`-expert `top-16` Sparse-MoE
    /// targets (`1..=8` indirect GEMV, `>= 9` bucketed Metal 4 TensorOps GEMM,
    /// and W4A8 at `>= 32` rows).
    pub const fn sparse_moe_512_top16_tensor(use_w4a8: bool) -> Self {
        Self::SparseMoe {
            num_experts: 512,
            top_k: 16,
            moe_weight_share: 0.28,
            register_gemv_cap: 1,
            indirect_gemv_cap: 1,
            w4a8_cutoff: if use_w4a8 { Some(32) } else { None },
        }
    }

    /// Relative target verification cost (`1.0 ==` single-token target step)
    /// for `total_rows >= 1` across `num_lanes == total_rows` independent anchors.
    pub fn relative_verify_cost(self, total_rows: usize) -> f32 {
        let r = total_rows.max(1);
        match self {
            Self::Dense { per_row_slope } => {
                let slope = per_row_slope.max(0.0);
                1.0 + slope * ((r - 1) as f32)
            }
            Self::SparseMoe {
                num_experts,
                top_k,
                moe_weight_share,
                register_gemv_cap,
                indirect_gemv_cap,
                w4a8_cutoff,
            } => {
                let e = num_experts.max(1) as f32;
                let k = top_k.clamp(1, num_experts.max(1)) as f32;
                let share = moe_weight_share.clamp(0.05, 0.95);
                let fixed = 1.0 - share;

                let inactive_one = (1.0 - k / e).clamp(0.0, 1.0);
                let active_experts = e * (1.0 - inactive_one.powi(r as i32));
                let w4a8_active = w4a8_cutoff.is_some_and(|cut| r >= cut);

                if indirect_gemv_cap <= register_gemv_cap {
                    if r == 1 {
                        return 1.0;
                    }
                    if r <= 8 {
                        // Hybrid Apple10 `1..=8`: `moe_gemv_w13_situ_q4_m8` + `moe_gemv_w2_q4_hw2_bf16_r8`
                        // (`13.0 ms` at `r=1`, `21.0 ms` at `r=8` single-lane, `~23.5 ms` across `2..8` lanes).
                        let expert_term = 0.060 * ((active_experts / k) - 1.0).max(0.0);
                        return (1.14 + expert_term + 0.024 * ((r - 2) as f32)).max(1.0);
                    }
                    // `r >= 9`: zero-SRAM Metal 4 TensorOps (`m16`/`m32`/`m64`) + `q6_sg_tensor_m32` + `loop_down_m16`:
                    let m16_entry = if w4a8_active { 0.34 } else { 0.42 };
                    let expert_weight = if w4a8_active { 0.052 } else { 0.064 };
                    let expert_term = expert_weight * ((active_experts / k) - 1.0).max(0.0);
                    let in_tile_rows = r.min(16).saturating_sub(9) as f32;
                    let mid_rows = r.min(32).saturating_sub(16) as f32;
                    let tail_rows = r.saturating_sub(32) as f32;
                    let in_tile_slope = if w4a8_active { 0.018 } else { 0.022 };
                    let mid_slope = if w4a8_active { 0.018 } else { 0.022 };
                    let tail_slope = if w4a8_active { 0.026 } else { 0.044 };
                    let mut t_cost = 1.0
                        + m16_entry
                        + expert_term
                        + in_tile_slope * in_tile_rows
                        + mid_slope * mid_rows
                        + tail_slope * tail_rows;
                    if r > 16 {
                        t_cost += if w4a8_active { 0.012 } else { 0.016 };
                    }
                    if r > 32 {
                        t_cost += if w4a8_active { 0.036 } else { 0.055 };
                    }
                    if r > 48 {
                        t_cost += (if w4a8_active { 0.034 } else { 0.045 })
                            + (if w4a8_active { 0.011 } else { 0.014 }) * ((r - 48) as f32);
                    }
                    return t_cost.max(1.0);
                }

                let moe_rel = active_experts / k;

                // Account for both unique expert weight DRAM reads (`moe_rel`) and
                // linear per-row compute/state work (`top_k * r` assignments, loop
                // controllers, KV prep, and RelPos query heads).
                let per_row_work = if w4a8_active { 0.018 } else { 0.028 };
                let mut cost = fixed + share * moe_rel + per_row_work * ((r - 1) as f32);

                if r > register_gemv_cap {
                    let reg_extra = (r.min(indirect_gemv_cap) - register_gemv_cap) as f32;
                    cost += 0.022 * reg_extra;
                }
                if w4a8_active && r > indirect_gemv_cap {
                    // W4A8 grouped GEMM amortizes 4-bit expert loads and INT8
                    // tensor tiles cleanly past `indirect_gemv_cap`.
                    let extra = (r - indirect_gemv_cap) as f32;
                    cost = cost * 0.90 + 0.14 + 0.022 * extra;
                } else if r > indirect_gemv_cap {
                    // FP16 bucketed grouped GEMM incurs 3-pass sort + gather +
                    // multi-bucket indirect dispatch overhead plus linear tile work.
                    let extra = (r - indirect_gemv_cap) as f32;
                    cost += 0.20 + 0.045 * extra;
                }
                cost.max(1.0)
            }
        }
    }

    /// Relative target verification cost for `total_rows >= num_lanes` across
    /// `num_lanes` active sequences.
    ///
    /// Unlike adding a new sequence lane (which adds a distinct KV cache scan and
    /// uncorrelated token routing), adding speculative tree/chain proposals within
    /// existing lanes shares each lane's GQA Split-KV cache scan (`<= 8` rows/pass)
    /// and exhibits intra-sequence expert reuse inside `BM = 8` / TensorOps tiles.
    pub fn relative_verify_cost_for_lanes(self, num_lanes: usize, total_rows: usize) -> f32 {
        let lanes = num_lanes.max(1);
        let r = total_rows.max(lanes);
        if r == lanes {
            return self.relative_verify_cost(lanes);
        }
        match self {
            Self::Dense { .. } => self.relative_verify_cost(r),
            Self::SparseMoe {
                num_experts,
                top_k,
                moe_weight_share,
                register_gemv_cap,
                indirect_gemv_cap,
                w4a8_cutoff,
            } => {
                if indirect_gemv_cap <= register_gemv_cap {
                    let base = self.relative_verify_cost(lanes);
                    let w4a8_active = w4a8_cutoff.is_some_and(|cut| r >= cut);
                    if lanes == 1 {
                        // Single-lane Apple10:
                        // - `r = 2..=8` stays inside ONE `b8` GQA Split-KV pass, `q6_matmul_skinny`,
                        //   and hybrid `mma_r8` indirect GEMV;
                        // - `r = 9..=16` crosses into `moe_tensor_m16` + `q6_tensor_m32` + a second
                        //   `b8` Split-KV pass (`+0.105` step cliff) amortized when high-confidence
                        //   branches or verbatim lookup nodes survive past `r = 8`.
                        let entry = 1.12;
                        let b8_rows = r.min(8).saturating_sub(2) as f32;
                        let wide_rows = r.min(16).saturating_sub(8) as f32;
                        let extra_rows = r.saturating_sub(16) as f32;
                        let b8_slope = if num_experts >= 256 { 0.115 } else { 0.072 };
                        let wide_slope = if w4a8_active { 0.038 } else { 0.045 };
                        let mut c = entry + b8_slope * b8_rows + wide_slope * wide_rows;
                        if r > 8 {
                            c += if w4a8_active { 0.078 } else { 0.095 };
                        }
                        if r > 16 {
                            c += (if w4a8_active { 0.16 } else { 0.24 })
                                + (if w4a8_active { 0.052 } else { 0.085 }) * extra_rows;
                        }
                        return c.max(base);
                    }
                    let full = self.relative_verify_cost(r);
                    let sharing_discount = if r <= 16 {
                        0.45
                    } else if lanes <= 4 && r <= 24 {
                        0.48
                    } else if w4a8_active {
                        0.55
                    } else if lanes <= 4 {
                        0.62
                    } else {
                        0.64
                    };
                    return (base + sharing_discount * (full - base)).max(base);
                }
                if lanes == 1 && r <= register_gemv_cap {
                    if num_experts >= 256 {
                        // Ultra-sparse MoE (`E = 512, top_k = 16`): intra-sequence routing wakes
                        // ~55% of independent coupon-collector growth inside the `BM = 8` indirect
                        // GEMV tile (`cost(7)/cost(1) ≈ 1.95`, `cost(8)/cost(1) ≈ 2.09`).
                        let e = num_experts.max(1) as f32;
                        let k = top_k.clamp(1, num_experts.max(1)) as f32;
                        let share = moe_weight_share.clamp(0.05, 0.95);
                        let inactive_one = (1.0 - k / e).clamp(0.0, 1.0);
                        let active_indep = e * (1.0 - inactive_one.powi(r as i32));
                        let corr_active = k + 0.55 * (active_indep - k).max(0.0);
                        return ((1.0 - share)
                            + share * (corr_active / k)
                            + 0.020 * ((r - 1) as f32))
                            .max(1.0);
                    }
                    // Single-lane `1..=8` stays 100% inside the register-tiled `_m8`
                    // GEMV and single-pass GQA Split-KV (measured `cost(8)/cost(1) ≈ 1.44`).
                    return 1.0 + 0.062 * ((r - 1) as f32);
                }
                let base = self.relative_verify_cost(lanes);
                let full = self.relative_verify_cost(r);
                let sharing_discount = if w4a8_cutoff.is_some_and(|cut| r >= cut) {
                    if lanes >= 5 {
                        0.78
                    } else {
                        0.68
                    }
                } else if r <= indirect_gemv_cap.max(register_gemv_cap) {
                    0.68
                } else if lanes >= 5 {
                    0.92
                } else {
                    0.80
                };
                (base + sharing_discount * (full - base)).max(base)
            }
        }
    }
}

/// Online EWMA linear cost estimator `cost(R) ≈ mean_c + slope * (R - mean_r)`
/// for one active lane count `L`, anchored at `base_rows` so local in-tile slopes
/// never extrapolate across the `GEMV -> TensorOps` step cliff.
#[derive(Debug, Clone, Copy)]
pub struct CostLine {
    mean_rows: f64,
    mean_cost_us: f64,
    var_rows: f64,
    cov_rows_cost: f64,
    base_cost_us: f64,
    base_observations: u64,
    observations: u64,
    explore_counter: u64,
}

impl Default for CostLine {
    fn default() -> Self {
        Self::new()
    }
}

impl CostLine {
    /// Construct an empty cost tracker.
    pub const fn new() -> Self {
        Self {
            mean_rows: 0.0,
            mean_cost_us: 0.0,
            var_rows: 0.0,
            cov_rows_cost: 0.0,
            base_cost_us: 0.0,
            base_observations: 0,
            observations: 0,
            explore_counter: 0,
        }
    }

    /// Number of recorded verify steps at this lane count.
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Record one completed target verification step (`total_rows`, `verify_us`).
    pub fn observe(&mut self, total_rows: usize, verify_us: f64) {
        self.observe_for_lanes(0, total_rows, verify_us);
    }

    /// Record one completed target verification step for `num_lanes` active lanes.
    pub fn observe_for_lanes(&mut self, num_lanes: usize, total_rows: usize, verify_us: f64) {
        if total_rows == 0 || !verify_us.is_finite() || verify_us <= 0.0 {
            return;
        }
        let alpha = DEFAULT_EWMA_ALPHA;
        if num_lanes > 0 && total_rows == num_lanes {
            if self.base_observations == 0 {
                self.base_cost_us = verify_us;
            } else {
                self.base_cost_us += alpha * (verify_us - self.base_cost_us);
            }
            self.base_observations = self.base_observations.saturating_add(1);
        }
        let r = total_rows as f64;
        if self.observations == 0 {
            self.mean_rows = r;
            self.mean_cost_us = verify_us;
            self.var_rows = 0.0;
            self.cov_rows_cost = 0.0;
            self.observations = 1;
            return;
        }
        // Bound transient OS/GPU stalls at 2x current mean so a single hiccup never
        // distorts covariance.
        let capped_us = verify_us.min(self.mean_cost_us * 2.0);
        let dr = r - self.mean_rows;
        let dc = capped_us - self.mean_cost_us;
        self.mean_rows += alpha * dr;
        self.mean_cost_us += alpha * dc;
        let dr_post = r - self.mean_rows;
        self.var_rows = (1.0 - alpha) * self.var_rows + alpha * dr * dr_post;
        self.cov_rows_cost = (1.0 - alpha) * self.cov_rows_cost + alpha * dr_post * dc;
        self.observations = self.observations.saturating_add(1);
    }

    /// Empirical normalized cost ratio `cost(r) / cost(base_rows)` when row
    /// variance is sufficient to identify a positive slope.
    fn empirical_relative_cost(
        &self,
        total_rows: usize,
        base_rows: usize,
        prior_at_mean: f32,
        prior_base: f32,
    ) -> Option<f32> {
        if self.observations < MIN_OBSERVATIONS_FOR_EMPIRICAL
            || self.var_rows < MIN_ROW_VARIANCE_FOR_SLOPE
            || self.mean_cost_us <= 1.0
        {
            return None;
        }
        // Never extrapolate a single-lane `r <= 8` (`_m8` + 1-pass `b8`) secant across the
        // `r = 8 -> 9` (`moe_tensor_m16` + 2-pass `b8`) step-class boundary.
        if base_rows == 1 && (self.mean_rows <= 8.25) != (total_rows <= 8) {
            return None;
        }
        if total_rows <= base_rows {
            return Some(1.0);
        }
        let slope_us = (self.cov_rows_cost / self.var_rows).max(0.0);
        let pred_base = if self.base_observations >= 2 {
            self.base_cost_us.max(1.0)
        } else {
            // When all observations lie at `mean_rows > base_rows` (e.g. inside an `m16`
            // TensorOps tile while `base_rows == 1` uses `moe_gemv_m1`), anchor `pred_base`
            // via the regime prior ratio at `mean_rows` instead of extrapolating a shallow
            // in-tile secant across the step cliff.
            let linear_base =
                (self.mean_cost_us + slope_us * (base_rows as f64 - self.mean_rows)).max(1.0);
            let ratio_at_mean = (prior_at_mean / prior_base.max(1.0e-3)).max(1.0) as f64;
            let anchored_base = (self.mean_cost_us / ratio_at_mean).max(1.0);
            linear_base.min(anchored_base)
        };
        let pred_r =
            (self.mean_cost_us + slope_us * (total_rows as f64 - self.mean_rows)).max(pred_base);
        Some((pred_r / pred_base) as f32)
    }

    fn should_explore(&mut self) -> bool {
        self.explore_counter = self.explore_counter.wrapping_add(1);
        self.observations >= MIN_OBSERVATIONS_FOR_EMPIRICAL
            && self.var_rows < MIN_ROW_VARIANCE_FOR_SLOPE
            && self.explore_counter.is_multiple_of(EXPLORE_PERIOD_STEPS)
    }
}

/// Static configuration for [`VerifyBudget`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyBudgetConfig {
    /// Maximum concurrent lanes (`1..=MAX_VERIFY_LANES`).
    pub max_lanes: usize,
    /// Maximum drafted proposals per lane (`block_size - 1`, typically `7`..`15`).
    pub max_lane_proposals: usize,
    /// Hard ceiling on total verify rows across all active lanes
    /// (e.g. target capture buffer capacity).
    pub max_total_rows: usize,
    /// Drafter forward + selector latency expressed as a fraction of a 1-row
    /// target step (e.g. `0.15` when DFlash2 takes ~2.0 ms vs ~13.5 ms target).
    pub draft_overhead_ratio: f32,
    /// Minimum marginal path acceptance probability required to include a
    /// drafted node even when step cost is flat.
    pub min_node_probability: f32,
    /// Target architecture cost prior.
    pub regime: VerifyCostRegime,
}

impl Default for VerifyBudgetConfig {
    fn default() -> Self {
        Self {
            max_lanes: MAX_VERIFY_LANES,
            max_lane_proposals: 7,
            max_total_rows: MAX_VERIFY_LANES * 8,
            draft_overhead_ratio: 0.12,
            min_node_probability: 0.08,
            regime: VerifyCostRegime::default(),
        }
    }
}

/// Per-lane candidate summary passed to [`VerifyBudget::allocate`].
#[derive(Debug, Clone, Copy)]
pub struct LaneVerifyInput<'a> {
    /// Monotonically non-increasing path acceptance estimates for drafted nodes
    /// (`ScoredDraftTree::node_estimates()`).
    pub estimates: &'a [f32],
    /// Hard cap on proposals this lane can accept this round (e.g. remaining
    /// context / `max_tokens` room).
    pub max_proposals: usize,
    /// Remaining tokens before `max_tokens` completion, used to prioritize
    /// straggler lanes near completion.
    pub remaining_tokens: Option<usize>,
}

/// Cross-lane verify-row allocation returned by [`VerifyBudget::allocate`].
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyBudgetPlan {
    /// Number of drafted nodes (`0..=max_proposals`) allocated to each lane.
    /// Lane `l` verifies `1 + proposals_per_lane[l]` rows (anchor + proposals).
    pub proposals_per_lane: Vec<usize>,
    /// Total verify batch rows `sum_l (1 + proposals_per_lane[l])`.
    pub total_rows: usize,
    /// Expected total accepted+bonus tokens across all lanes in this round.
    pub expected_tokens: f32,
    /// Whether bounded `+1` exploration perturbed the allocation.
    pub explored: bool,
}

/// Online adaptive speculative verification row budget controller.
#[derive(Debug, Clone)]
pub struct VerifyBudget {
    config: VerifyBudgetConfig,
    lines: [CostLine; MAX_VERIFY_LANES],
}

impl VerifyBudget {
    /// Create a new [`VerifyBudget`] with the given configuration.
    pub fn new(mut config: VerifyBudgetConfig) -> Self {
        config.max_lanes = config.max_lanes.clamp(1, MAX_VERIFY_LANES);
        config.max_total_rows = config.max_total_rows.max(config.max_lanes);
        config.draft_overhead_ratio = config.draft_overhead_ratio.clamp(0.0, 2.0);
        config.min_node_probability = config.min_node_probability.clamp(0.0, 1.0);
        Self {
            config,
            lines: [CostLine::new(); MAX_VERIFY_LANES],
        }
    }

    /// Borrow the active configuration.
    pub const fn config(&self) -> &VerifyBudgetConfig {
        &self.config
    }

    /// Update the underlying cost regime (for example when switching activation formats).
    pub fn set_regime(&mut self, regime: VerifyCostRegime) {
        self.config.regime = regime;
    }

    /// Borrow the [`CostLine`] for `num_lanes` (`1..=MAX_VERIFY_LANES`).
    pub fn cost_line(&self, num_lanes: usize) -> Option<&CostLine> {
        if (1..=MAX_VERIFY_LANES).contains(&num_lanes) {
            Some(&self.lines[num_lanes - 1])
        } else {
            None
        }
    }

    /// Upper bound on proposals a single lane could usefully verify at
    /// concurrency `num_lanes`, used to bound drafter selector work before
    /// candidate scores are read back.
    pub fn max_candidate_proposals_per_lane(&self, num_lanes: usize) -> usize {
        let lanes = num_lanes.clamp(1, MAX_VERIFY_LANES);
        let global_cap_per_lane = self.config.max_total_rows.saturating_sub(lanes).max(1);
        let regime_cap = match self.config.regime {
            VerifyCostRegime::Dense { .. } => self.config.max_lane_proposals,
            VerifyCostRegime::SparseMoe {
                register_gemv_cap,
                indirect_gemv_cap,
                w4a8_cutoff,
                ..
            } => {
                let w4a8 = w4a8_cutoff.is_some();
                if indirect_gemv_cap <= register_gemv_cap {
                    match lanes {
                        // Single-lane TensorOps fits `1..=8` rows in 1 `b8` Split-KV pass and
                        // expands up to `16` rows (`15` proposals) on high-confidence trees or lookup chains.
                        1 => self.config.max_lane_proposals.min(15),
                        // 2x TensorOps fits `<= 16` rows in 1 `m16` MoE bucket; 3..4x caps at `6`
                        // proposals/lane (`<= 28` rows) to avoid `32`-row disjoint-expert bloat.
                        2 => self.config.max_lane_proposals.min(7),
                        3..=4 => self.config.max_lane_proposals.min(6),
                        _ => self.config.max_lane_proposals.min(7),
                    }
                } else {
                    match lanes {
                        // Keep 1x non-TensorOps Sparse-MoE within the zero-sort `BM = 8` `_m8` tile (`7` proposals).
                        1 => self
                            .config
                            .max_lane_proposals
                            .min(register_gemv_cap.saturating_sub(1).max(7)),
                        2 => self.config.max_lane_proposals.min(7),
                        3..=4 => {
                            if w4a8 {
                                self.config.max_lane_proposals.min(6)
                            } else {
                                self.config
                                    .max_lane_proposals
                                    .min((indirect_gemv_cap / 3).max(5))
                            }
                        }
                        _ => {
                            if w4a8 {
                                self.config.max_lane_proposals.min(5)
                            } else {
                                self.config.max_lane_proposals.min(4)
                            }
                        }
                    }
                }
            }
        };
        regime_cap
            .min(self.config.max_lane_proposals)
            .min(global_cap_per_lane)
    }

    /// Record an observed verification step duration (`verify_us`) for `num_lanes`
    /// active lanes and `total_rows` verified tokens.
    pub fn observe_step(&mut self, num_lanes: usize, total_rows: usize, verify_us: f64) {
        if (1..=MAX_VERIFY_LANES).contains(&num_lanes) {
            self.lines[num_lanes - 1].observe_for_lanes(num_lanes, total_rows, verify_us);
        }
    }

    fn prior_verify_cost_interpolated(&self, num_lanes: usize, mean_rows: f64) -> f32 {
        let lo = (mean_rows.floor() as usize).max(num_lanes);
        let hi = (mean_rows.ceil() as usize).max(lo);
        let c_lo = self
            .config
            .regime
            .relative_verify_cost_for_lanes(num_lanes, lo);
        if hi == lo {
            return c_lo;
        }
        let c_hi = self
            .config
            .regime
            .relative_verify_cost_for_lanes(num_lanes, hi);
        let frac = (mean_rows - lo as f64).clamp(0.0, 1.0) as f32;
        c_lo + frac * (c_hi - c_lo)
    }

    fn total_round_cost(&self, num_lanes: usize, total_rows: usize) -> f32 {
        let prior_verify = self
            .config
            .regime
            .relative_verify_cost_for_lanes(num_lanes, total_rows);
        let prior_base = self
            .config
            .regime
            .relative_verify_cost_for_lanes(num_lanes, num_lanes);
        let verify_cost = if let Some(cl) = self.cost_line(num_lanes) {
            let prior_at_mean = self.prior_verify_cost_interpolated(num_lanes, cl.mean_rows);
            if let Some(emp_ratio) =
                cl.empirical_relative_cost(total_rows, num_lanes, prior_at_mean, prior_base)
            {
                // Blend 65% physical regime prior (exact non-linear `b8`/`m16`/`m32` tile cliffs)
                // + 35% empirical slope anchored across step cliffs.
                0.65 * prior_verify + 0.35 * (prior_base * emp_ratio)
            } else {
                prior_verify
            }
        } else {
            prior_verify
        };
        // Drafter cost scales mildly with active lane count (`1 + 0.12 * (L - 1)`).
        let draft_cost =
            self.config.draft_overhead_ratio * (1.0 + 0.12 * (num_lanes.saturating_sub(1) as f32));
        (draft_cost + verify_cost).max(1.0e-3)
    }

    fn total_round_cost_for_distinct(
        &self,
        num_lanes: usize,
        distinct_lanes: usize,
        total_rows: usize,
    ) -> f32 {
        let lanes = num_lanes.max(1);
        let distinct = distinct_lanes.clamp(1, lanes);
        if distinct >= lanes {
            return self.total_round_cost(lanes, total_rows);
        }
        // When `distinct < lanes` (e.g. shared-prefix fanout where multiple lanes draft
        // identical token trajectories), duplicate tokens coalesce into the SAME active
        // experts in grouped MoE GEMM (`8..~28` experts instead of `~127`), while the
        // anchor step already pays `lanes`-way KV/state overhead.
        let extra_rows = total_rows.saturating_sub(lanes);
        let distinct_extra = (extra_rows * distinct).div_ceil(lanes);
        let anchor_base = 1.0 + 0.10 * (lanes.saturating_sub(1) as f32);
        let expert_growth = 0.038 * (distinct_extra as f32);
        let per_row_compute = 0.0038 * (extra_rows as f32);
        let draft_cost =
            self.config.draft_overhead_ratio * (1.0 + 0.12 * (lanes.saturating_sub(1) as f32));
        (draft_cost + anchor_base + expert_growth + per_row_compute).max(1.0e-3)
    }

    /// Allocate optimal per-lane proposal counts across `lanes` (`1..=MAX_VERIFY_LANES`).
    pub fn allocate(&mut self, lanes: &[LaneVerifyInput<'_>]) -> VerifyBudgetPlan {
        self.allocate_with_distinct_lanes(lanes, lanes.len())
    }

    /// Allocate optimal per-lane proposal counts across `lanes`, accounting for
    /// `distinct_lanes` (`1..=lanes.len()`) distinct token trajectories when
    /// multiple lanes share identical drafted tokens (coalescing into identical
    /// active experts in grouped Sparse-MoE GEMM).
    pub fn allocate_with_distinct_lanes(
        &mut self,
        lanes: &[LaneVerifyInput<'_>],
        distinct_lanes: usize,
    ) -> VerifyBudgetPlan {
        let num_lanes = lanes.len();
        if num_lanes == 0 {
            return VerifyBudgetPlan {
                proposals_per_lane: Vec::new(),
                total_rows: 0,
                expected_tokens: 0.0,
                explored: false,
            };
        }

        let distinct = distinct_lanes.clamp(1, num_lanes);
        let max_total = self.config.max_total_rows.max(num_lanes);
        let per_lane_soft_cap = self.max_candidate_proposals_per_lane(num_lanes);

        // Compute mild straggler weights when a subset of lanes is close to finishing:
        // lanes with fewer remaining tokens get up to +8% priority on ties, without
        // distorting total throughput optimization.
        let lane_weights: Vec<f32> = lanes
            .iter()
            .map(|l| match l.remaining_tokens {
                Some(rem) if rem <= 16 => 1.08,
                Some(rem) if rem <= 32 => 1.04,
                _ => 1.0,
            })
            .collect();

        let lane_hard_caps: Vec<usize> = lanes
            .iter()
            .map(|l| {
                l.max_proposals
                    .min(l.estimates.len())
                    .min(self.config.max_lane_proposals)
            })
            .collect();
        let lane_caps: Vec<usize> = lane_hard_caps
            .iter()
            .map(|&hc| hc.min(per_lane_soft_cap))
            .collect();

        let mut cur_props = vec![0usize; num_lanes];
        let mut cur_rows = num_lanes;
        let mut cur_expected: f32 = lane_weights.iter().sum();
        let mut cur_unweighted_expected = num_lanes as f32;

        let mut best_props = cur_props.clone();
        let mut best_rows = cur_rows;
        let mut best_unweighted_expected = cur_unweighted_expected;
        let mut best_eff =
            cur_expected / self.total_round_cost_for_distinct(num_lanes, distinct, cur_rows);

        // Evaluate the full greedy marginal frontier up to `max_total` so non-convex
        // lookup runs or W4A8 cutoffs are never missed by early stopping.
        while cur_rows < max_total {
            let mut best_lane: Option<usize> = None;
            let mut best_gain = f32::NEG_INFINITY;
            let mut best_raw_p = 0.0f32;

            for l in 0..num_lanes {
                let idx = cur_props[l];
                if idx >= lane_hard_caps[l] {
                    continue;
                }
                let raw_p = lanes[l].estimates[idx].clamp(0.0, 1.0);
                if idx >= lane_caps[l] && raw_p < 0.35 {
                    continue;
                }
                if raw_p < self.config.min_node_probability {
                    continue;
                }
                let gain = raw_p * lane_weights[l];
                if gain > best_gain {
                    best_gain = gain;
                    best_raw_p = raw_p;
                    best_lane = Some(l);
                }
            }

            let Some(win_lane) = best_lane else {
                break;
            };
            cur_props[win_lane] += 1;
            cur_rows += 1;
            cur_expected += best_gain;
            cur_unweighted_expected += best_raw_p;

            let eff =
                cur_expected / self.total_round_cost_for_distinct(num_lanes, distinct, cur_rows);
            if eff >= best_eff {
                best_eff = eff;
                best_props.clone_from(&cur_props);
                best_rows = cur_rows;
                best_unweighted_expected = cur_unweighted_expected;
            }
        }

        // Bounded +1 row exploration when empirical variance collapsed, capped so it
        // never crosses `indirect_gemv_cap` or `m16`/`b8` tile boundaries unnecessarily.
        let mut explored = false;
        if num_lanes <= MAX_VERIFY_LANES
            && best_rows < max_total
            && self.lines[num_lanes - 1].should_explore()
        {
            let tile_barrier = match self.config.regime {
                VerifyCostRegime::SparseMoe {
                    register_gemv_cap,
                    indirect_gemv_cap,
                    w4a8_cutoff: None,
                    ..
                } => {
                    if indirect_gemv_cap <= register_gemv_cap {
                        if num_lanes == 1 {
                            8
                        } else {
                            16
                        }
                    } else {
                        indirect_gemv_cap
                    }
                }
                _ => usize::MAX,
            };
            if best_rows != tile_barrier && best_rows != 16 {
                if let Some((l, p)) = (0..num_lanes)
                    .filter(|&l| best_props[l] < lane_caps[l])
                    .map(|l| (l, lanes[l].estimates[best_props[l]].clamp(0.0, 1.0)))
                    .filter(|&(_, p)| p >= self.config.min_node_probability)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    best_props[l] += 1;
                    best_rows += 1;
                    best_unweighted_expected += p;
                    explored = true;
                }
            }
        }

        VerifyBudgetPlan {
            proposals_per_lane: best_props,
            total_rows: best_rows,
            expected_tokens: best_unweighted_expected,
            explored,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_moe_cost_curve_matches_measured_m5_max_scaling_and_penalizes_disjoint_tails() {
        let bf16 = VerifyCostRegime::looped_moe_128_top8(false);
        let w4a8 = VerifyCostRegime::looped_moe_128_top8(true);

        assert!((bf16.relative_verify_cost(1) - 1.0).abs() < 1e-5);
        let c2 = bf16.relative_verify_cost(2);
        let c4 = bf16.relative_verify_cost(4);
        let c8 = bf16.relative_verify_cost(8);
        assert!((1.20..=1.35).contains(&c2), "c2={c2}");
        assert!((1.65..=1.85).contains(&c4), "c4={c4}");
        assert!((2.35..=2.60).contains(&c8), "c8={c8}");

        // Past `indirect_gemv_cap = 16`, W4A8 must have strictly lower relative verify cost than BF16.
        assert!(w4a8.relative_verify_cost(32) < bf16.relative_verify_cost(32));
        assert!(w4a8.relative_verify_cost(64) < bf16.relative_verify_cost(64));
    }

    #[test]
    fn multi_lane_moe_budget_prunes_low_confidence_4x_8x_tails_unlike_dense() {
        let estimates = [0.82f32, 0.58, 0.36, 0.21, 0.12, 0.07, 0.04];

        let mut moe_budget = VerifyBudget::new(VerifyBudgetConfig {
            regime: VerifyCostRegime::looped_moe_128_top8(false),
            ..VerifyBudgetConfig::default()
        });
        let mut dense_budget = VerifyBudget::new(VerifyBudgetConfig {
            regime: VerifyCostRegime::Dense {
                per_row_slope: 0.02,
            },
            ..VerifyBudgetConfig::default()
        });

        // 4x concurrent moderate-confidence lanes:
        let lanes_4x = [LaneVerifyInput {
            estimates: &estimates,
            max_proposals: 7,
            remaining_tokens: Some(100),
        }; 4];
        let moe_4x = moe_budget.allocate(&lanes_4x);
        let dense_4x = dense_budget.allocate(&lanes_4x);
        assert!(
            moe_4x.total_rows <= 16,
            "Sparse-MoE 4x moderate confidence should stay within <=16 indirect GEMV rows, got {}",
            moe_4x.total_rows
        );
        assert!(
            dense_4x.total_rows > moe_4x.total_rows,
            "Dense target should verify deeper tails ({}) than Sparse-MoE ({})",
            dense_4x.total_rows,
            moe_4x.total_rows
        );

        // 8x concurrent moderate-confidence lanes: must heavily prune vs 64-row naive verify!
        let lanes_8x = [LaneVerifyInput {
            estimates: &estimates,
            max_proposals: 7,
            remaining_tokens: Some(100),
        }; 8];
        let moe_8x = moe_budget.allocate(&lanes_8x);
        assert!(
            (16..=28).contains(&moe_8x.total_rows),
            "Sparse-MoE 8x should allocate 16..=28 rows instead of 64, got {}",
            moe_8x.total_rows
        );
    }

    #[test]
    fn asymmetric_lanes_route_budget_to_high_confidence_lane_and_respect_caps() {
        let mut budget = VerifyBudget::new(VerifyBudgetConfig {
            regime: VerifyCostRegime::looped_moe_128_top8(false),
            max_total_rows: 12,
            ..VerifyBudgetConfig::default()
        });
        let high = [0.98f32, 0.95, 0.92, 0.89, 0.85, 0.80, 0.75];
        let low = [0.22f32, 0.09, 0.04, 0.01, 0.01, 0.01, 0.01];
        let capped = [0.99f32, 0.99, 0.99, 0.99];

        let plan = budget.allocate(&[
            LaneVerifyInput {
                estimates: &high,
                max_proposals: 7,
                remaining_tokens: Some(64),
            },
            LaneVerifyInput {
                estimates: &low,
                max_proposals: 7,
                remaining_tokens: Some(64),
            },
            LaneVerifyInput {
                estimates: &capped,
                max_proposals: 1, // room == 1
                remaining_tokens: Some(2),
            },
        ]);

        assert!(plan.proposals_per_lane[0] >= 4);
        assert!(plan.proposals_per_lane[1] <= 1);
        assert_eq!(plan.proposals_per_lane[2], 1);
        assert!(plan.total_rows <= 12);
    }

    #[test]
    fn online_cost_line_learns_steep_vs_flat_empirical_slopes_and_rejects_invalid_inputs() {
        let mut steep = VerifyBudget::new(VerifyBudgetConfig {
            regime: VerifyCostRegime::Dense {
                per_row_slope: 0.02,
            },
            ..VerifyBudgetConfig::default()
        });
        // Reject invalid zero-row / NaN / negative observations cleanly (negative control).
        steep.observe_step(1, 0, 10_000.0);
        steep.observe_step(1, 4, f64::NAN);
        steep.observe_step(1, 4, -5.0);
        assert_eq!(steep.cost_line(1).unwrap().observations(), 0);

        // Feed steep empirical observations (`10 ms + 8 ms * (R - 1)`), including 1-row anchor base.
        steep.observe_step(1, 1, 10_000.0);
        steep.observe_step(1, 1, 10_000.0);
        for step in 0..16 {
            let r = if step % 2 == 0 { 2 } else { 8 };
            let us = 10_000.0 + 8_000.0 * ((r - 1) as f64);
            steep.observe_step(1, r, us);
        }

        let fresh = VerifyBudget::new(VerifyBudgetConfig {
            regime: VerifyCostRegime::Dense {
                per_row_slope: 0.02,
            },
            ..VerifyBudgetConfig::default()
        });
        let probs = [0.85f32, 0.65, 0.45, 0.30, 0.20, 0.15, 0.12];
        let input = [LaneVerifyInput {
            estimates: &probs,
            max_proposals: 7,
            remaining_tokens: None,
        }];
        let mut fresh_clone = fresh;
        let fresh_plan = fresh_clone.allocate(&input);
        let steep_plan = steep.allocate(&input);
        assert!(
            steep_plan.total_rows < fresh_plan.total_rows,
            "learned steep empirical cost ({}) must prune deeper than flat prior ({})",
            steep_plan.total_rows,
            fresh_plan.total_rows
        );
    }

    #[test]
    fn cost_line_anchors_across_gemv_to_tensor_step_cliff_without_inflating_tails() {
        let mut budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 8,
            max_lane_proposals: 15,
            max_total_rows: 128,
            draft_overhead_ratio: 0.15,
            min_node_probability: 0.09,
            regime: VerifyCostRegime::looped_moe_128_top8_tensor(false),
        });
        let mod_probs = [
            0.90f32, 0.74, 0.58, 0.44, 0.33, 0.25, 0.19, 0.14, 0.11, 0.09, 0.07, 0.05,
        ];
        let before = budget.allocate(&[LaneVerifyInput {
            estimates: &mod_probs,
            max_proposals: 12,
            remaining_tokens: Some(64),
        }]);
        assert!(
            (6..=8).contains(&before.total_rows),
            "moderate 1x tree should stay inside 1 b8 block (6..=8 rows), got {}",
            before.total_rows
        );

        // Simulate 16 in-tile observations (`r = 7` at `22.6 ms`, `r = 9` at `24.0 ms`,
        // shallow `0.70 ms/row` slope inside `m16`, whereas `r = 1` GEMV is `13.6 ms`).
        for step in 0..16 {
            let (r, us) = if step % 2 == 0 {
                (7, 22_600.0)
            } else {
                (9, 24_000.0)
            };
            budget.observe_step(1, r, us);
        }

        let after = budget.allocate(&[LaneVerifyInput {
            estimates: &mod_probs,
            max_proposals: 12,
            remaining_tokens: Some(64),
        }]);
        assert!(
            after.total_rows <= 8,
            "in-tile m16 observations must never extrapolate across r=1->2 cliff and inflate moderate 1x past 8 rows, got {}",
            after.total_rows
        );
    }

    #[test]
    fn tensor_moe_regime_expands_high_confidence_1x_keeps_2x_in_m16_and_scales_8x_w4a8() {
        let mut bf16_budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 8,
            max_lane_proposals: 15,
            max_total_rows: 128,
            draft_overhead_ratio: 0.15,
            min_node_probability: 0.09,
            regime: VerifyCostRegime::looped_moe_128_top8_tensor(false),
        });
        let mut w4a8_budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 8,
            max_lane_proposals: 15,
            max_total_rows: 128,
            draft_overhead_ratio: 0.15,
            min_node_probability: 0.09,
            regime: VerifyCostRegime::looped_moe_128_top8_tensor(true),
        });

        let high_probs = [
            0.96f32, 0.90, 0.83, 0.75, 0.67, 0.59, 0.51, 0.44, 0.37, 0.30, 0.22, 0.14,
        ];
        let p1 = bf16_budget.allocate(&[LaneVerifyInput {
            estimates: &high_probs,
            max_proposals: 12,
            remaining_tokens: Some(64),
        }]);
        assert!(
            (9..=13).contains(&p1.total_rows),
            "high-confidence 1x tree/lookup must expand past 8 rows into 9..=13, got {}",
            p1.total_rows
        );

        let tree_probs = [
            0.92f32, 0.78, 0.64, 0.51, 0.39, 0.31, 0.24, 0.18, 0.13, 0.09,
        ];
        let p2 = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &tree_probs,
                max_proposals: 10,
                remaining_tokens: Some(128),
            }; 2],
        );
        assert!(
            (10..=16).contains(&p2.total_rows),
            "2x TensorOps must pack 10..=16 rows inside 1 m16 tile without spilling past 16, got {}",
            p2.total_rows
        );

        let p8_bf16 = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &tree_probs,
                max_proposals: 10,
                remaining_tokens: Some(128),
            }; 8],
        );
        let p8_w4a8 = w4a8_budget.allocate(
            &[LaneVerifyInput {
                estimates: &tree_probs,
                max_proposals: 10,
                remaining_tokens: Some(128),
            }; 8],
        );
        assert!(
            (36..=60).contains(&p8_bf16.total_rows),
            "8x TensorOps BF16 should verify 36..=60 rows across 8 trees, got {}",
            p8_bf16.total_rows
        );
        assert!(
            p8_w4a8.total_rows >= p8_bf16.total_rows,
            "8x W4A8 ({}) should verify at least as many rows as BF16 ({})",
            p8_w4a8.total_rows,
            p8_bf16.total_rows
        );

        let mod_tail = [0.86f32, 0.64, 0.44, 0.28, 0.17, 0.11, 0.08];
        let p4 = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &mod_tail,
                max_proposals: 7,
                remaining_tokens: Some(128),
            }; 4],
        );
        assert!(
            (20..=32).contains(&p4.total_rows),
            "4x TensorOps must expand smoothly into 20..=32 m32 rows instead of clamping at 16, got {}",
            p4.total_rows
        );

        let p8_disjoint = bf16_budget.allocate_with_distinct_lanes(
            &[LaneVerifyInput {
                estimates: &mod_tail,
                max_proposals: 7,
                remaining_tokens: Some(64),
            }; 8],
            8,
        );
        let p8_shared = bf16_budget.allocate_with_distinct_lanes(
            &[LaneVerifyInput {
                estimates: &mod_tail,
                max_proposals: 7,
                remaining_tokens: Some(64),
            }; 8],
            1,
        );
        assert!(
            p8_shared.total_rows > p8_disjoint.total_rows && p8_shared.total_rows >= 56,
            "8x shared-trajectory reuse (distinct=1 -> {}) must expand deeper than disjoint 8x ({})",
            p8_shared.total_rows,
            p8_disjoint.total_rows
        );
    }

    #[test]
    fn sparse_moe_512_top16_cost_curve_is_monotonic_and_sizes_apple8_and_apple10_budgets() {
        let apple8 = VerifyCostRegime::sparse_moe_512_top16(false);
        let apple10 = VerifyCostRegime::sparse_moe_512_top16_tensor(false);

        for regime in [apple8, apple10] {
            assert!((regime.relative_verify_cost(1) - 1.0).abs() < 1e-5);
            let mut prev = regime.relative_verify_cost(1);
            for r in 2..=64 {
                let c = regime.relative_verify_cost(r);
                assert!(
                    c.is_finite() && c >= prev,
                    "relative_verify_cost must be monotonic: r={r} ({c}) < prev ({prev})"
                );
                prev = c;
            }
            for lanes in [1usize, 2, 4, 8] {
                let mut prev_l = regime.relative_verify_cost_for_lanes(lanes, lanes);
                for r in (lanes + 1)..=(lanes * 8) {
                    let c = regime.relative_verify_cost_for_lanes(lanes, r);
                    assert!(
                        c.is_finite() && c >= prev_l,
                        "relative_verify_cost_for_lanes(lanes={lanes}, r={r})={c} < prev={prev_l}"
                    );
                    prev_l = c;
                }
            }
        }

        // Single-lane Apple8 `r = 7..=8` must reflect 512-expert routing cost (`1.75..=2.25x`).
        let a8_r7 = apple8.relative_verify_cost_for_lanes(1, 7);
        let a8_r8 = apple8.relative_verify_cost_for_lanes(1, 8);
        assert!((1.75..=2.15).contains(&a8_r7), "a8_r7={a8_r7}");
        assert!((1.85..=2.25).contains(&a8_r8), "a8_r8={a8_r8}");

        // High-confidence coding tree on 1x Apple8 should verify 5..=7 rows (DFly2 Tree-8 tile);
        // low-confidence tail should prune back toward 1..=3 rows.
        let mut budget_a8 = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 8,
            max_lane_proposals: 7,
            max_total_rows: 32,
            draft_overhead_ratio: 0.10,
            min_node_probability: 0.08,
            regime: apple8,
        });
        let high_coding = [0.95f32, 0.88, 0.80, 0.72, 0.62, 0.50, 0.35];
        let p_high = budget_a8.allocate(&[LaneVerifyInput {
            estimates: &high_coding,
            max_proposals: 6,
            remaining_tokens: Some(256),
        }]);
        assert!(
            (5..=7).contains(&p_high.total_rows),
            "high-confidence 1x 512-expert Apple8 should allocate 5..=7 rows, got {}",
            p_high.total_rows
        );

        let low_probs = [0.20f32, 0.08, 0.03, 0.01, 0.01, 0.01];
        let p_low = budget_a8.allocate(&[LaneVerifyInput {
            estimates: &low_probs,
            max_proposals: 6,
            remaining_tokens: Some(256),
        }]);
        assert!(
            p_low.total_rows <= 2,
            "low-confidence 1x 512-expert Apple8 must prune to <=2 rows, got {}",
            p_low.total_rows
        );

        // 2x concurrent moderate-confidence lanes must stay bounded inside <=16 indirect GEMV rows.
        let mod_probs = [0.84f32, 0.65, 0.45, 0.28, 0.16, 0.09];
        let p2 = budget_a8.allocate(
            &[LaneVerifyInput {
                estimates: &mod_probs,
                max_proposals: 6,
                remaining_tokens: Some(128),
            }; 2],
        );
        assert!(
            (4..=12).contains(&p2.total_rows),
            "2x 512-expert Apple8 should stay in 4..=12 rows, got {}",
            p2.total_rows
        );
    }
}
