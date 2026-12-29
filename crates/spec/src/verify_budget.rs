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

/// Per-cycle exponential decay (`63/64`, ~44-cycle half-life) for online
/// KV-pass slope estimation (`per_pass_ms_per_1k_kv`).
pub const KV_PASS_DECAY: f64 = 63.0 / 64.0;

/// Verify rows covered by a single KV attention pass per lane (`ceil(rows / 8)`).
pub const KV_PASS_BLOCK_ROWS: usize = 8;

/// Number of full KV attention passes incurred by one lane verifying `rows` rows.
#[inline]
pub const fn kv_passes_for_rows(rows: usize) -> usize {
    let clamped = if rows == 0 { 1 } else { rows };
    clamped.div_ceil(KV_PASS_BLOCK_ROWS)
}

/// Split-KV query-block geometry mirroring Metal's `default_tensor_split_query_tile`,
/// keeping online KV-pass slope calibration and width planning aligned on exact
/// operator/tile geometry without static magic multipliers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPassGeometry {
    /// Legacy/generic `ceil(rows / 8)` pass model (for `BM = 8` indirect-GEMV
    /// or non-tensor Split-KV attention paths).
    RowBlock8,
    /// Paged tensor Split-KV attention geometry parameterized by GQA ratio
    /// (`num_q_heads / num_kv_heads`), `head_dim`, and whether KV pages use
    /// 32-query-row (`Bq32`) quantized KV formats (`Int8` and `HqK4V3` at
    /// `HD = 256`) vs `Bf16`/`Fp16` (`Bq32` for `total_q_rows <= 64`, `Bq48`
    /// for `65..=96`, `Bq64` above `96`).
    TensorSplit {
        /// Query heads per KV head (`num_q_heads / num_kv_heads`).
        gqa: usize,
        /// Attention head dimension (`128` or `256`).
        head_dim: usize,
        /// True for 32-query-row (`Bq32`) quantized KV pages (`Int8` and `HqK4V3`),
        /// false for `Bf16`/`Fp16`.
        is_bq32_quant: bool,
    },
}

impl KvPassGeometry {
    /// Effective full-KV attention passes incurred by one lane verifying `rows`
    /// query tokens under this Split-KV tile geometry.
    ///
    /// For `HD = 256`:
    /// - `Bq32` (`tile_bq = 32`, `128` threads/TG): `1` `q_block` (`total_q_rows <= 32`)
    ///   streams KV once (`1.0` pass); `2` co-scheduled `Bq32` `q_blocks`
    ///   (`33..=64`, `64` tile rows vs `Bq48`'s `96` tile rows across `2` blocks)
    ///   account for `(q_blocks * 32) / 48 = 4/3` effective passes.
    /// - `Bq48` (`tile_bq = 48`, `192` threads/TG, `65..=96` on `Bf16`/`Fp16`):
    ///   `2` `q_blocks` (`2 * 48 / 48 = 2.0` passes).
    /// - `Bq64` (`> 96` on `Bf16`/`Fp16`, or `HD != 256`): `ceil(total_q_rows / 64)`.
    #[inline]
    pub fn effective_passes(self, rows: usize) -> f64 {
        let clamped = rows.max(1);
        match self {
            Self::RowBlock8 => kv_passes_for_rows(clamped) as f64,
            Self::TensorSplit {
                gqa,
                head_dim,
                is_bq32_quant,
            } => {
                let total_q_rows = clamped.saturating_mul(gqa.max(1));
                if head_dim == 256 {
                    if is_bq32_quant || total_q_rows <= 64 {
                        let q_blocks = total_q_rows.div_ceil(32);
                        ((q_blocks * 32) as f64 / 48.0).max(1.0)
                    } else if total_q_rows <= 96 {
                        let q_blocks = total_q_rows.div_ceil(48);
                        ((q_blocks * 48) as f64 / 48.0).max(1.0)
                    } else {
                        total_q_rows.div_ceil(64) as f64
                    }
                } else {
                    total_q_rows.div_ceil(64) as f64
                }
            }
        }
    }
}

/// Online exponentially-weighted least-squares tracker for marginal KV
/// attention pass latency (`ms` per attention pass per `1,000` KV tokens).
///
/// Updates from real verification wall-clock timings via origin regression of
/// `(wall_ms - base_table_ms)` on total KV passes `sum_l passes(rows_l) * (kv_l / 1000)`,
/// clamping transient OS/GPU stalls at `2x` the current predicted cycle cost so
/// a single hiccup cannot distort the slope while downward baseline corrections
/// recover immediately from cold startup PSO-compilation spikes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvPassCostTracker {
    passes_times_excess: f64,
    passes_squared: f64,
    per_pass_ms_per_1k_kv: f64,
    base_step_ms: f64,
    observations: u64,
    geometry: KvPassGeometry,
}

impl Default for KvPassCostTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl KvPassCostTracker {
    /// Construct an unmeasured tracker (`per_pass_ms_per_1k_kv == 0.0`) with
    /// default [`KvPassGeometry::RowBlock8`].
    pub const fn new() -> Self {
        Self::with_geometry(KvPassGeometry::RowBlock8)
    }

    /// Construct an unmeasured tracker parameterized by Split-KV tile `geometry`.
    pub const fn with_geometry(geometry: KvPassGeometry) -> Self {
        Self {
            passes_times_excess: 0.0,
            passes_squared: 0.0,
            per_pass_ms_per_1k_kv: 0.0,
            base_step_ms: 0.0,
            observations: 0,
            geometry,
        }
    }

    /// Active Split-KV pass geometry used by this tracker.
    pub const fn geometry(&self) -> KvPassGeometry {
        self.geometry
    }

    /// Update the Split-KV pass geometry used by this tracker.
    pub fn set_geometry(&mut self, geometry: KvPassGeometry) {
        self.geometry = geometry;
    }

    /// Learned marginal milliseconds per full KV attention pass per `1,000` KV tokens.
    pub const fn per_pass_ms_per_1k_kv(&self) -> f64 {
        self.per_pass_ms_per_1k_kv
    }

    /// Learned short-context baseline step latency in milliseconds (`0.0` before observation).
    pub const fn base_step_ms(&self) -> f64 {
        self.base_step_ms
    }

    /// Seed the initial short-context baseline step latency (`ms`) when uninitialized.
    pub fn seed_base_step_ms(&mut self, base_step_ms: f64) {
        if self.base_step_ms <= 0.0 && base_step_ms.is_finite() && base_step_ms > 0.0 {
            self.base_step_ms = base_step_ms;
        }
    }

    /// Number of valid verification cycles recorded.
    pub const fn observations(&self) -> u64 {
        self.observations
    }

    /// Total KV-history passes in thousands of tokens across active lanes under
    /// legacy `RowBlock8` (`ceil(max(rows_l, 1) / 8) * (kv_tokens_l / 1000.0)`).
    pub fn total_passes_1k(lane_rows: &[usize], lane_kv_tokens: &[usize]) -> f64 {
        Self::total_passes_1k_with_geometry(KvPassGeometry::RowBlock8, lane_rows, lane_kv_tokens)
    }

    /// Total KV-history passes in thousands of tokens across active lanes under
    /// an explicit [`KvPassGeometry`].
    pub fn total_passes_1k_with_geometry(
        geometry: KvPassGeometry,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
    ) -> f64 {
        let mut passes = 0.0f64;
        for (&rows, &kv_tokens) in lane_rows.iter().zip(lane_kv_tokens.iter()) {
            if kv_tokens > 0 {
                passes += geometry.effective_passes(rows) * (kv_tokens as f64 / 1_000.0);
            }
        }
        passes
    }

    /// Total KV-history passes in thousands of tokens under this tracker's geometry.
    pub fn passes_1k(&self, lane_rows: &[usize], lane_kv_tokens: &[usize]) -> f64 {
        Self::total_passes_1k_with_geometry(self.geometry, lane_rows, lane_kv_tokens)
    }

    /// Record one completed verification cycle with per-lane row counts, per-lane
    /// KV lengths, short-context baseline table cost `base_table_ms`, and measured
    /// wall-clock latency `wall_ms`.
    pub fn observe(
        &mut self,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
        base_table_ms: f64,
        wall_ms: f64,
    ) {
        if lane_rows.is_empty()
            || lane_rows.len() != lane_kv_tokens.len()
            || !base_table_ms.is_finite()
            || base_table_ms <= 0.0
            || !wall_ms.is_finite()
            || wall_ms <= 0.0
        {
            return;
        }
        if self.base_step_ms <= 0.0 {
            self.base_step_ms = base_table_ms;
        } else if self.observations <= 4
            && (base_table_ms < self.base_step_ms * 0.75 || wall_ms < self.base_step_ms * 0.75)
        {
            // A significantly faster real step or downward baseline correction
            // during early startup proves the previous `base_step_ms` was poisoned
            // by a cold PSO-compilation spike. Snap `base_step_ms` downward and
            // clear any poisoned negative regression state so calibration recovers
            // immediately.
            self.base_step_ms = base_table_ms.min(wall_ms);
            if self.passes_times_excess <= 0.0 {
                self.passes_times_excess = 0.0;
                self.passes_squared = 0.0;
                self.per_pass_ms_per_1k_kv = 0.0;
            }
        } else {
            // Symmetric EMA so steady-state `base_step_ms` tracks sustained
            // thermal DVFS in both directions instead of ratcheting downward on
            // isolated cool or narrow-tree steps.
            self.base_step_ms =
                KV_PASS_DECAY * self.base_step_ms + (1.0 - KV_PASS_DECAY) * base_table_ms;
        }
        let effective_base = self.base_step_ms;
        let passes = self.passes_1k(lane_rows, lane_kv_tokens);
        if passes <= 0.0 || !passes.is_finite() {
            self.observations = self.observations.saturating_add(1);
            return;
        }
        let predicted = (effective_base + self.per_pass_ms_per_1k_kv * passes).max(1.0e-3);
        let capped_wall = wall_ms.min(2.0 * predicted);
        let excess = capped_wall - effective_base;
        self.passes_times_excess = KV_PASS_DECAY * self.passes_times_excess + passes * excess;
        self.passes_squared = KV_PASS_DECAY * self.passes_squared + passes * passes;
        self.per_pass_ms_per_1k_kv = if self.passes_squared > 0.0 {
            (self.passes_times_excess / self.passes_squared).max(0.0)
        } else {
            0.0
        };
        self.observations = self.observations.saturating_add(1);
    }

    /// Record one completed verification cycle directly against a hardware-measured
    /// short-context table latency `table_ms` for this exact `(num_lanes, total_rows)`.
    ///
    /// Unlike [`Self::observe`], this does not blend heterogeneous `(num_lanes, total_rows)`
    /// table costs into one shared `base_step_ms` EMA, so switching between `c = 1` and
    /// `c = 2` (or `W = 8` and `W = 16`) attributes only true KV-pass excess to
    /// `per_pass_ms_per_1k_kv`.
    pub fn observe_against_table(
        &mut self,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
        table_ms: f64,
        wall_ms: f64,
    ) {
        if lane_rows.is_empty()
            || lane_rows.len() != lane_kv_tokens.len()
            || !table_ms.is_finite()
            || table_ms <= 0.0
            || !wall_ms.is_finite()
            || wall_ms <= 0.0
        {
            return;
        }
        if self.base_step_ms <= 0.0 {
            self.base_step_ms = table_ms;
        }
        let passes = self.passes_1k(lane_rows, lane_kv_tokens);
        if passes <= 0.0 || !passes.is_finite() {
            self.observations = self.observations.saturating_add(1);
            return;
        }
        let predicted = (table_ms + self.per_pass_ms_per_1k_kv * passes).max(1.0e-3);
        let capped_wall = wall_ms.min(2.0 * predicted);
        let excess = capped_wall - table_ms;
        self.passes_times_excess = KV_PASS_DECAY * self.passes_times_excess + passes * excess;
        self.passes_squared = KV_PASS_DECAY * self.passes_squared + passes * passes;
        self.per_pass_ms_per_1k_kv = if self.passes_squared > 0.0 {
            (self.passes_times_excess / self.passes_squared).max(0.0)
        } else {
            0.0
        };
        self.observations = self.observations.saturating_add(1);
    }

    /// Predicted KV-pass latency contribution in milliseconds for `(lane_rows, lane_kv_tokens)`.
    pub fn pass_cost_ms(&self, lane_rows: &[usize], lane_kv_tokens: &[usize]) -> f64 {
        if self.per_pass_ms_per_1k_kv <= 0.0 {
            return 0.0;
        }
        self.per_pass_ms_per_1k_kv * self.passes_1k(lane_rows, lane_kv_tokens)
    }

    /// Total predicted step cost in milliseconds: `base_table_ms + per_pass_ms * kv_passes`.
    pub fn step_total_ms(
        &self,
        base_table_ms: f64,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
    ) -> f64 {
        base_table_ms.max(0.0) + self.pass_cost_ms(lane_rows, lane_kv_tokens)
    }
}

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

    /// Universal / Apple8 regime preset for `256`-expert `top-8` Sparse-MoE
    /// targets (`indirect_gemv_cap = 16`, `_r8` register GEMV cap `8`), modeling
    /// the steeper unique-active-expert DRAM curve `E_active(N) = 256 * (1 - (1 - 8/256)^N)`.
    pub const fn moe_256_top8(use_w4a8: bool) -> Self {
        Self::SparseMoe {
            num_experts: 256,
            top_k: 8,
            moe_weight_share: 0.42,
            register_gemv_cap: 8,
            indirect_gemv_cap: 16,
            w4a8_cutoff: if use_w4a8 { Some(16) } else { None },
        }
    }

    /// Apple10+ TensorOps regime preset for `256`-expert `top-8` Sparse-MoE
    /// targets reflecting steeper unique-active-expert DRAM scaling
    /// (`E_active(N) = 256 * (1 - (1 - 8/256)^N)` -> `~57` experts at `N = 8`,
    /// `~102` at `N = 16`, `~137` at `N = 24`), `m16` tile cliff past `16` rows,
    /// and W4A8 grouped GEMM amortization past `128` rows (matching the
    /// `total_rows >= 128` hardware MoE dispatch boundary).
    pub const fn moe_256_top8_tensor(use_w4a8: bool) -> Self {
        Self::SparseMoe {
            num_experts: 256,
            top_k: 8,
            moe_weight_share: 0.42,
            register_gemv_cap: 1,
            indirect_gemv_cap: 1,
            w4a8_cutoff: if use_w4a8 { Some(128) } else { None },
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
                    if num_experts == 256 && top_k == 8 {
                        // Dedicated 256-expert top-8 Apple10 TensorOps DRAM scaling:
                        // `E_active(N) = 256 * (1 - (1 - 8/256)^N)` grows steeper than
                        // 128-expert MoE (`~57` at `N=8`, `~102` at `N=16`, `~137` at `N=24`),
                        // with a sharp `> 16` `m16`/router/`lm_head` cliff and smooth
                        // incremental W4A8 amortization above `w4a8_cutoff` (`128` rows,
                        // strictly monotonic).
                        let active_ratio = ((active_experts / k) - 1.0).max(0.0);
                        if r <= 8 {
                            return (1.12 + 0.088 * active_ratio + 0.020 * ((r - 2) as f32))
                                .max(1.0);
                        }
                        let w4a8_cut = w4a8_cutoff.unwrap_or(usize::MAX);
                        let expert_term = if w4a8_active && r > w4a8_cut {
                            let active_cut = e * (1.0 - inactive_one.powi(w4a8_cut as i32));
                            let ratio_cut = ((active_cut / k) - 1.0).max(0.0);
                            0.095 * ratio_cut + 0.055 * (active_ratio - ratio_cut).max(0.0)
                        } else {
                            0.095 * active_ratio
                        };
                        let in_tile_rows = r.min(16).saturating_sub(9) as f32;
                        let mid_rows = r.min(32).saturating_sub(16) as f32;
                        let pre_w4a8_tail = r.min(w4a8_cut).saturating_sub(32) as f32;
                        let w4a8_tail = r.saturating_sub(w4a8_cut.max(32)) as f32;
                        let mut t_cost = 1.30
                            + expert_term
                            + 0.020 * in_tile_rows
                            + 0.024 * mid_rows
                            + 0.040 * pre_w4a8_tail
                            + 0.020 * w4a8_tail;
                        if r > 16 {
                            t_cost += 0.16;
                        }
                        if r > 32 {
                            t_cost += if w4a8_cut <= 32 { 0.020 } else { 0.050 };
                        }
                        if r > 48 {
                            let pre_w4a8_hi = r.min(w4a8_cut).saturating_sub(48) as f32;
                            let w4a8_hi = r.saturating_sub(w4a8_cut.max(48)) as f32;
                            t_cost += (if w4a8_cut <= 48 { 0.025 } else { 0.035 })
                                + 0.012 * pre_w4a8_hi
                                + 0.008 * w4a8_hi;
                        }
                        return t_cost.max(1.0);
                    }
                    if r <= 8 {
                        // Hybrid Apple10 `1..=8`: `moe_gemv_w13_situ_q4_r8` + `moe_gemv_w2_q4_hw2_bf16_r8`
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
                        let b8_slope = if num_experts >= 256 { 0.022 } else { 0.072 };
                        if num_experts == 256 && top_k == 8 {
                            let w4a8_cut = w4a8_cutoff.unwrap_or(usize::MAX);
                            let mid_extra = r.min(32).saturating_sub(16) as f32;
                            let mut c = entry + b8_slope * b8_rows + 0.028 * wide_rows;
                            if r > 8 {
                                c += 0.055;
                            }
                            if r > 16 {
                                c += 0.16 + 0.055 * mid_extra;
                            }
                            if r > 32 {
                                let pre_w4a8_tail = r.min(w4a8_cut).saturating_sub(32) as f32;
                                let w4a8_tail = r.saturating_sub(w4a8_cut.max(32)) as f32;
                                c += 0.068 * pre_w4a8_tail + 0.042 * w4a8_tail;
                            }
                            return c.max(base);
                        }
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
                    let sharing_discount = if num_experts == 256 && top_k == 8 {
                        // Independent sequences share zero cross-lane expert routing while
                        // intra-sequence proposals share ~50% of active experts with their
                        // lane anchor (`(L - 1) / L` clamped to `[0.50, 0.75]` for `L >= 2`,
                        // superseded on real GPUs by startup hardware-measured step curves).
                        // `full` already models W4A8 amortization above `r = 32`, so keeping
                        // `sharing_discount` constant in `r` guarantees strict monotonicity.
                        ((lanes.saturating_sub(1) as f32) / (lanes as f32)).clamp(0.50, 0.75)
                    } else if r <= 16 {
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

/// Piecewise-linear hardware-measured verification step-latency curve for a
/// fixed active lane count `num_lanes`, anchored at startup tile boundaries
/// (e.g. `c=1: r in {2, 8, 16}`, `c=2: r in {4, 8, 16}`).
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredStepCurve {
    /// Active lane count (`1..=MAX_VERIFY_LANES`).
    pub num_lanes: usize,
    /// Anchor latency (`ms`) at `total_rows == num_lanes`.
    pub base_step_ms: f64,
    /// Monotonically non-decreasing `(total_rows, step_ms)` anchors sorted by `total_rows`.
    pub anchors: Vec<(usize, f64)>,
}

impl MeasuredStepCurve {
    /// Build a monotonic hardware step-latency curve from raw `(total_rows, step_ms)`
    /// startup measurements for `num_lanes`.
    pub fn from_samples(num_lanes: usize, samples: &[(usize, f64)]) -> Option<Self> {
        if !(1..=MAX_VERIFY_LANES).contains(&num_lanes) {
            return None;
        }
        let mut clean: Vec<(usize, f64)> = samples
            .iter()
            .copied()
            .filter(|&(rows, ms)| rows >= num_lanes && ms.is_finite() && ms > 0.0)
            .collect();
        if clean.is_empty() {
            return None;
        }
        clean.sort_by_key(|&(rows, _)| rows);

        // Coalesce duplicate row counts by arithmetic mean.
        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(clean.len());
        let mut idx = 0usize;
        while idx < clean.len() {
            let rows = clean[idx].0;
            let mut sum = clean[idx].1;
            let mut cnt = 1usize;
            idx += 1;
            while idx < clean.len() && clean[idx].0 == rows {
                sum += clean[idx].1;
                cnt += 1;
                idx += 1;
            }
            merged.push((rows, sum / (cnt as f64)));
        }

        // Enforce non-decreasing latency with row count so startup jitter never
        // produces a negative marginal row slope.
        for i in 1..merged.len() {
            if merged[i].1 < merged[i - 1].1 {
                merged[i].1 = merged[i - 1].1;
            }
        }

        let (r0, ms0) = merged[0];
        let base_step_ms = if r0 == num_lanes {
            ms0
        } else if merged.len() >= 2 {
            let (r1, ms1) = merged[1];
            let slope = ((ms1 - ms0) / ((r1 - r0) as f64)).max(0.0);
            let extrap = ms0 - slope * ((r0 - num_lanes) as f64);
            extrap.clamp(ms0 * 0.5, ms0)
        } else {
            ms0
        };

        if merged[0].0 > num_lanes {
            merged.insert(0, (num_lanes, base_step_ms));
        }

        Some(Self {
            num_lanes,
            base_step_ms,
            anchors: merged,
        })
    }

    /// Evaluate step latency (`ms`) at `total_rows`, interpolating piecewise-linearly
    /// between measured anchors and scaling above the highest anchor via `regime` prior.
    pub fn step_ms(&self, total_rows: usize, regime: VerifyCostRegime) -> f64 {
        let r = total_rows.max(self.num_lanes);
        if r <= self.anchors[0].0 {
            return self.anchors[0].1;
        }
        for win in self.anchors.windows(2) {
            let (r0, ms0) = win[0];
            let (r1, ms1) = win[1];
            if r <= r1 {
                let frac = (r - r0) as f64 / (r1 - r0) as f64;
                return ms0 + frac * (ms1 - ms0);
            }
        }
        let (r_max, ms_max) = *self.anchors.last().expect("non-empty anchors");
        let prior_max =
            f64::from(regime.relative_verify_cost_for_lanes(self.num_lanes, r_max)).max(1.0e-3);
        let prior_r =
            f64::from(regime.relative_verify_cost_for_lanes(self.num_lanes, r)).max(prior_max);
        ms_max * (prior_r / prior_max)
    }

    /// Relative step cost (`>= 1.0`) normalized to `base_step_ms` (`total_rows == num_lanes`).
    pub fn relative_ratio(&self, total_rows: usize, regime: VerifyCostRegime) -> f64 {
        (self.step_ms(total_rows, regime) / self.base_step_ms.max(1.0e-6)).max(1.0)
    }
}

/// Online adaptive speculative verification row budget controller.
#[derive(Debug, Clone)]
pub struct VerifyBudget {
    config: VerifyBudgetConfig,
    lines: [CostLine; MAX_VERIFY_LANES],
    kv_pass_tracker: KvPassCostTracker,
    base_step_ms_by_lanes: [f64; MAX_VERIFY_LANES],
    measured_curves: [Option<MeasuredStepCurve>; MAX_VERIFY_LANES],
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
            kv_pass_tracker: KvPassCostTracker::new(),
            base_step_ms_by_lanes: [0.0; MAX_VERIFY_LANES],
            measured_curves: std::array::from_fn(|_| None),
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

    /// Seed the short-context baseline step latency (`ms`) for `num_lanes` active lanes
    /// (at `total_rows == num_lanes`, i.e., anchors only).
    pub fn set_base_step_ms(&mut self, num_lanes: usize, base_step_ms: f64) {
        if (1..=MAX_VERIFY_LANES).contains(&num_lanes)
            && base_step_ms.is_finite()
            && base_step_ms > 0.0
        {
            self.base_step_ms_by_lanes[num_lanes - 1] = base_step_ms;
            self.kv_pass_tracker.seed_base_step_ms(base_step_ms);
        }
    }

    /// Short-context baseline step latency (`ms`) for `num_lanes`, or `0.0` if unseeded.
    pub fn base_step_ms(&self, num_lanes: usize) -> f64 {
        if (1..=MAX_VERIFY_LANES).contains(&num_lanes) {
            self.base_step_ms_by_lanes[num_lanes - 1]
        } else {
            0.0
        }
    }

    /// Seed a hardware-measured step-cost curve for `num_lanes` from startup
    /// `(total_rows, step_ms)` timings at tile boundaries (e.g. `c=1: r in {2, 8, 16}`,
    /// `c=2: r in {4, 8, 16, 24, 32}`), replacing uncalibrated prior ratios and anchoring
    /// `base_step_ms` so [`KvPassCostTracker`] learns KV-pass slopes immediately.
    pub fn seed_hardware_step_costs(&mut self, num_lanes: usize, samples_rows_ms: &[(usize, f64)]) {
        if let Some(curve) = MeasuredStepCurve::from_samples(num_lanes, samples_rows_ms) {
            self.base_step_ms_by_lanes[num_lanes - 1] = curve.base_step_ms;
            self.kv_pass_tracker.seed_base_step_ms(curve.base_step_ms);
            self.measured_curves[num_lanes - 1] = Some(curve);
        }
    }

    /// Export a round step-cost table (`draft_ms + target_verify_ms`) indexed by
    /// `total_rows` (`0..=max_total_rows`) for GPU cross-lane row pooling.
    pub fn step_cost_ms_table(&self, num_lanes: usize, max_total_rows: usize) -> Vec<f32> {
        let lanes = num_lanes.clamp(1, MAX_VERIFY_LANES);
        let prior_base = f64::from(self.anchored_verify_cost(lanes, lanes)).max(1.0e-3);
        let base_anchor_ms = self.base_step_ms_by_lanes[lanes - 1];
        let scale_to_ms = if base_anchor_ms > 0.0 {
            base_anchor_ms / prior_base
        } else {
            1.0
        };
        let mut table = vec![0.0f32; max_total_rows + 1];
        for (r, slot) in table.iter_mut().enumerate() {
            let eff_r = r.max(lanes);
            let rel = f64::from(self.total_round_cost(lanes, eff_r)).max(1.0e-3);
            *slot = (rel * scale_to_ms).max(1.0e-4) as f32;
        }
        table
    }

    /// Borrow the startup hardware-measured step curve for `num_lanes`, if seeded.
    pub fn measured_step_curve(&self, num_lanes: usize) -> Option<&MeasuredStepCurve> {
        if (1..=MAX_VERIFY_LANES).contains(&num_lanes) {
            self.measured_curves[num_lanes - 1].as_ref()
        } else {
            None
        }
    }

    /// Anchor verify cost for `(num_lanes, total_rows)` using startup hardware
    /// measurements when available, falling back to `config.regime`.
    fn anchored_verify_cost(&self, num_lanes: usize, total_rows: usize) -> f32 {
        let prior_base = self
            .config
            .regime
            .relative_verify_cost_for_lanes(num_lanes, num_lanes);
        if (1..=MAX_VERIFY_LANES).contains(&num_lanes) {
            if let Some(curve) = &self.measured_curves[num_lanes - 1] {
                let ratio = curve.relative_ratio(total_rows, self.config.regime) as f32;
                return (prior_base * ratio).max(prior_base);
            }
        }
        self.config
            .regime
            .relative_verify_cost_for_lanes(num_lanes, total_rows)
    }

    /// Borrow the online KV-pass cost tracker.
    pub const fn kv_pass_tracker(&self) -> &KvPassCostTracker {
        &self.kv_pass_tracker
    }

    /// Current online marginal latency (`ms`) per KV attention pass per `1,000` KV tokens.
    pub const fn per_pass_ms_per_1k_kv(&self) -> f64 {
        self.kv_pass_tracker.per_pass_ms_per_1k_kv()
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
                        // expands up to `32` rows (`31` proposals) on wide lookup chains or high-confidence trees.
                        1 => self.config.max_lane_proposals.min(31),
                        // 2x TensorOps allows `W <= 16` (`15` proposals) per lane so cross-lane
                        // pooling can pack asymmetric splits like `(12, 4)` inside one `M16` tile
                        // or expand to `M32` when both lanes carry high-yield branches; 3..4x caps
                        // at `6` proposals/lane (`<= 28` rows) to avoid `32`-row disjoint-expert bloat.
                        2 => self.config.max_lane_proposals.min(15),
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

    /// Record an observed verification step duration (`verify_us`) alongside each
    /// lane's verified row count and active KV length, updating both the per-lane-count
    /// [`CostLine`] and the online [`KvPassCostTracker`].
    pub fn observe_step_with_contexts(
        &mut self,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
        verify_us: f64,
    ) {
        let num_lanes = lane_rows.len();
        if !(1..=MAX_VERIFY_LANES).contains(&num_lanes)
            || lane_kv_tokens.len() != num_lanes
            || !verify_us.is_finite()
            || verify_us <= 0.0
        {
            return;
        }
        let total_rows: usize = lane_rows.iter().map(|&r| r.max(1)).sum();
        self.observe_step(num_lanes, total_rows, verify_us);

        let wall_ms = verify_us / 1_000.0;
        if let Some(curve) = &self.measured_curves[num_lanes - 1] {
            let table_ms = curve.step_ms(total_rows, self.config.regime);
            self.kv_pass_tracker.observe_against_table(
                lane_rows,
                lane_kv_tokens,
                table_ms,
                wall_ms,
            );
            return;
        }

        let prior_base = f64::from(self.anchored_verify_cost(num_lanes, num_lanes)).max(1.0e-3);
        let prior_step = f64::from(self.anchored_verify_cost(num_lanes, total_rows)).max(1.0e-3);
        let rel_step = (prior_step / prior_base).max(1.0);
        let max_kv = lane_kv_tokens.iter().copied().max().unwrap_or(0);
        if self.base_step_ms_by_lanes[num_lanes - 1] <= 0.0 {
            // If another lane count was already seeded by startup hardware probes,
            // extrapolate this lane count's short-context baseline immediately via
            // the regime ratio so `kv_pass_tracker` activates at any KV length.
            let nearest_seeded = (1..=MAX_VERIFY_LANES)
                .filter(|&l| self.base_step_ms_by_lanes[l - 1] > 0.0)
                .min_by_key(|&l| l.abs_diff(num_lanes));
            if let Some(ref_lanes) = nearest_seeded {
                let ref_prior = f64::from(
                    self.config
                        .regime
                        .relative_verify_cost_for_lanes(ref_lanes, ref_lanes),
                )
                .max(1.0e-3);
                let cur_prior = f64::from(
                    self.config
                        .regime
                        .relative_verify_cost_for_lanes(num_lanes, num_lanes),
                )
                .max(1.0e-3);
                self.base_step_ms_by_lanes[num_lanes - 1] =
                    self.base_step_ms_by_lanes[ref_lanes - 1] * (cur_prior / ref_prior);
            } else if max_kv <= 4_096 {
                self.base_step_ms_by_lanes[num_lanes - 1] = wall_ms / rel_step;
            }
        } else {
            let base_slot = &mut self.base_step_ms_by_lanes[num_lanes - 1];
            if max_kv <= 4_096 {
                let inferred_base = wall_ms / rel_step;
                if inferred_base < *base_slot * 0.75 {
                    *base_slot = inferred_base;
                } else {
                    *base_slot =
                        KV_PASS_DECAY * (*base_slot) + (1.0 - KV_PASS_DECAY) * inferred_base;
                }
            } else if wall_ms / rel_step < *base_slot * 0.75 {
                *base_slot = wall_ms / rel_step;
            }
        }

        let base_anchor_ms = self.base_step_ms_by_lanes[num_lanes - 1];
        if base_anchor_ms > 0.0 {
            let base_table_ms = base_anchor_ms * rel_step;
            self.kv_pass_tracker
                .observe(lane_rows, lane_kv_tokens, base_table_ms, wall_ms);
        }
    }

    /// Record an observed verification cycle against an explicit short-context
    /// baseline table latency (`base_table_ms`), directly updating [`KvPassCostTracker`].
    pub fn observe_step_with_baseline(
        &mut self,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
        base_table_ms: f64,
        verify_us: f64,
    ) {
        let num_lanes = lane_rows.len();
        if !(1..=MAX_VERIFY_LANES).contains(&num_lanes)
            || lane_kv_tokens.len() != num_lanes
            || !base_table_ms.is_finite()
            || base_table_ms <= 0.0
            || !verify_us.is_finite()
            || verify_us <= 0.0
        {
            return;
        }
        let total_rows: usize = lane_rows.iter().map(|&r| r.max(1)).sum();
        self.observe_step(num_lanes, total_rows, verify_us);
        let prior_base = f64::from(self.anchored_verify_cost(num_lanes, num_lanes)).max(1.0e-3);
        let prior_step = f64::from(self.anchored_verify_cost(num_lanes, total_rows)).max(1.0e-3);
        let rel_step = (prior_step / prior_base).max(1.0);
        let inferred_anchor = base_table_ms / rel_step;
        let base_slot = &mut self.base_step_ms_by_lanes[num_lanes - 1];
        if *base_slot <= 0.0 {
            *base_slot = inferred_anchor;
        } else {
            *base_slot = KV_PASS_DECAY * (*base_slot) + (1.0 - KV_PASS_DECAY) * inferred_anchor;
        }
        self.kv_pass_tracker.observe(
            lane_rows,
            lane_kv_tokens,
            base_table_ms,
            verify_us / 1_000.0,
        );
    }

    fn prior_verify_cost_interpolated(&self, num_lanes: usize, mean_rows: f64) -> f32 {
        let lo = (mean_rows.floor() as usize).max(num_lanes);
        let hi = (mean_rows.ceil() as usize).max(lo);
        let c_lo = self.anchored_verify_cost(num_lanes, lo);
        if hi == lo {
            return c_lo;
        }
        let c_hi = self.anchored_verify_cost(num_lanes, hi);
        let frac = (mean_rows - lo as f64).clamp(0.0, 1.0) as f32;
        c_lo + frac * (c_hi - c_lo)
    }

    fn total_round_cost(&self, num_lanes: usize, total_rows: usize) -> f32 {
        let prior_verify = self.anchored_verify_cost(num_lanes, total_rows);
        let prior_base = self.anchored_verify_cost(num_lanes, num_lanes);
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
        self.allocate_with_contexts(lanes, lanes.len(), &[])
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
        self.allocate_with_contexts(lanes, distinct_lanes, &[])
    }

    /// Allocate optimal per-lane proposal counts across `lanes`, pricing both
    /// compute/expert step cost and online measured KV attention pass cost
    /// `per_pass_ms_per_1k_kv * sum_l ceil((1 + proposals_l) / 8) * (kv_l / 1000)`
    /// under one unified `expected_accepted / (step_cost + per_pass_ms * kv_passes)` objective.
    pub fn allocate_with_contexts(
        &mut self,
        lanes: &[LaneVerifyInput<'_>],
        distinct_lanes: usize,
        lane_kv_tokens: &[usize],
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

        let has_kv_slope = self.kv_pass_tracker.per_pass_ms_per_1k_kv() > 0.0
            && lane_kv_tokens.len() == num_lanes
            && lane_kv_tokens.iter().any(|&kv| kv > 0);
        let base_anchor_ms = if num_lanes <= MAX_VERIFY_LANES {
            let per_lane_base = self.base_step_ms_by_lanes[num_lanes - 1];
            if per_lane_base > 0.0 {
                per_lane_base
            } else {
                self.kv_pass_tracker.base_step_ms()
            }
        } else {
            self.kv_pass_tracker.base_step_ms()
        };
        let base_verify_rel =
            f64::from(self.anchored_verify_cost(num_lanes, num_lanes)).max(1.0e-3);
        let base_round_rel =
            f64::from(self.total_round_cost_for_distinct(num_lanes, distinct, num_lanes))
                .max(1.0e-3);
        let use_measured_kv_ms = has_kv_slope && base_anchor_ms > 0.0;
        let has_measured_curve =
            num_lanes <= MAX_VERIFY_LANES && self.measured_curves[num_lanes - 1].is_some();
        let kv_geom = self.kv_pass_tracker.geometry();
        let per_pass_ms = self.kv_pass_tracker.per_pass_ms_per_1k_kv();

        let mut cur_props = vec![0usize; num_lanes];
        let mut cur_rows = num_lanes;
        let mut cur_expected: f32 = lane_weights.iter().sum();
        let mut cur_unweighted_expected = num_lanes as f32;
        let mut cur_passes_1k: f64 = if use_measured_kv_ms {
            lane_kv_tokens
                .iter()
                .map(|&kv| kv_geom.effective_passes(1) * (kv as f64 / 1_000.0))
                .sum()
        } else {
            0.0
        };

        let eval_cost = |total_rows: usize, passes_1k: f64| -> f64 {
            let rel =
                f64::from(self.total_round_cost_for_distinct(num_lanes, distinct, total_rows))
                    .max(1.0e-3);
            if use_measured_kv_ms {
                let denom = if has_measured_curve {
                    base_verify_rel
                } else {
                    base_round_rel
                };
                let step_ms = base_anchor_ms * (rel / denom);
                (step_ms + per_pass_ms * passes_1k).max(1.0e-6)
            } else {
                rel
            }
        };

        let mut best_props = cur_props.clone();
        let mut best_rows = cur_rows;
        let mut best_unweighted_expected = cur_unweighted_expected;
        let mut best_eff = f64::from(cur_expected) / eval_cost(cur_rows, cur_passes_1k);

        // Evaluate the full greedy marginal frontier up to `max_total` so non-convex
        // lookup runs or quantized activation cutoffs are never missed by early stopping.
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
            let prev_lane_rows = 1 + cur_props[win_lane];
            cur_props[win_lane] += 1;
            let next_lane_rows = 1 + cur_props[win_lane];
            if use_measured_kv_ms {
                let delta_passes = kv_geom.effective_passes(next_lane_rows)
                    - kv_geom.effective_passes(prev_lane_rows);
                if delta_passes > 0.0 {
                    cur_passes_1k += delta_passes * (lane_kv_tokens[win_lane] as f64 / 1_000.0);
                }
            }
            cur_rows += 1;
            cur_expected += best_gain;
            cur_unweighted_expected += best_raw_p;

            let eff = f64::from(cur_expected) / eval_cost(cur_rows, cur_passes_1k);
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

    #[test]
    fn kv_pass_cost_tracker_learns_slope_resists_stalls_and_prices_second_pass() {
        assert_eq!(kv_passes_for_rows(0), 1);
        assert_eq!(kv_passes_for_rows(1), 1);
        assert_eq!(kv_passes_for_rows(8), 1);
        assert_eq!(kv_passes_for_rows(9), 2);
        assert_eq!(kv_passes_for_rows(16), 2);
        assert_eq!(kv_passes_for_rows(17), 3);

        // True hardware KV pass cost: 0.12 ms per pass per 1K KV tokens
        // (15.36 ms per 128K pass) on top of a 24.0 ms base table step.
        let true_slope = 0.12f64;
        let base_ms = 24.0f64;
        let mut tracker = KvPassCostTracker::new();
        for step in 0..80 {
            let rows = if step % 3 == 0 { 16 } else { 8 };
            let kv = if step % 2 == 0 { 64_000 } else { 128_000 };
            let passes = KvPassCostTracker::total_passes_1k(&[rows], &[kv]);
            let wall = base_ms + true_slope * passes;
            tracker.observe(&[rows], &[kv], base_ms, wall);
        }
        assert!(
            (tracker.per_pass_ms_per_1k_kv() - true_slope).abs() < 1.0e-4,
            "tracker must converge to true KV slope {true_slope}, got {}",
            tracker.per_pass_ms_per_1k_kv()
        );

        // A single 5x OS/GPU stall must be clamped at 2x predicted cost and barely perturb slope.
        let before_stall = tracker.per_pass_ms_per_1k_kv();
        tracker.observe(
            &[8],
            &[64_000],
            base_ms,
            5.0 * (base_ms + true_slope * 64.0),
        );
        let after_stall = tracker.per_pass_ms_per_1k_kv();
        assert!(
            (after_stall - before_stall).abs() < 0.015,
            "2x stall clamp must bound single-cycle hiccup: before={before_stall}, after={after_stall}"
        );

        // VerifyBudget unified objective: at 128K KV with measured 0.12 ms/1k pass cost,
        // crossing 8 -> 9 rows adds +15.36 ms (+39%), keeping moderate tails inside 1 pass
        // (<= 8 rows) while allowing high-confidence verbatim lookup chains to widen to 16 rows.
        let mut budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 4,
            max_lane_proposals: 15,
            max_total_rows: 32,
            draft_overhead_ratio: 0.08,
            min_node_probability: 0.05,
            regime: VerifyCostRegime::Dense {
                per_row_slope: 0.012,
            },
        });
        budget.set_base_step_ms(1, 24.0);
        for _ in 0..64 {
            // 1 pass at 128K => 24.0 * 1.084 + 15.36 = 41.376 ms
            let rel8 = budget.config().regime.relative_verify_cost_for_lanes(1, 8) as f64;
            let wall_us = (24.0 * rel8 + 0.12 * 128.0) * 1_000.0;
            budget.observe_step_with_contexts(&[8], &[128_000], wall_us);
        }
        assert!(
            budget.per_pass_ms_per_1k_kv() > 0.10,
            "VerifyBudget must learn positive KV-pass slope, got {}",
            budget.per_pass_ms_per_1k_kv()
        );

        let moderate_tail = [
            0.90f32, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07,
            0.06,
        ];
        let strong_lookup_chain = [
            0.98f32, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78,
            0.76,
        ];
        let plan_mod = budget.allocate_with_contexts(
            &[LaneVerifyInput {
                estimates: &moderate_tail,
                max_proposals: 15,
                remaining_tokens: Some(256),
            }],
            1,
            &[128_000],
        );
        assert!(
            plan_mod.total_rows <= 8,
            "moderate tail at 128K KV should stay inside 1 KV pass (<=8 rows), got {}",
            plan_mod.total_rows
        );
        let plan_lookup = budget.allocate_with_contexts(
            &[LaneVerifyInput {
                estimates: &strong_lookup_chain,
                max_proposals: 15,
                remaining_tokens: Some(256),
            }],
            1,
            &[128_000],
        );
        assert_eq!(
            plan_lookup.total_rows, 16,
            "high-confidence lookup chain must still widen to 16 rows under unified KV-pass objective"
        );
    }

    #[test]
    fn kv_pass_geometry_matches_split_kv_bq32_bq48_bq64_dispatch() {
        let bf16_hd256 = KvPassGeometry::TensorSplit {
            gqa: 6,
            head_dim: 256,
            is_bq32_quant: false,
        };
        // W = 1..=5 (6..=30 Q-rows): Bq32, 1 q_block -> 1.0 pass
        for w in 1..=5 {
            assert!(
                (bf16_hd256.effective_passes(w) - 1.0).abs() < 1.0e-9,
                "W={w} must be 1.0 pass, got {}",
                bf16_hd256.effective_passes(w)
            );
        }
        // W = 6..=10 (36..=60 Q-rows): Bq32, 2 co-scheduled q_blocks -> 4/3 passes
        for w in 6..=10 {
            assert!(
                (bf16_hd256.effective_passes(w) - (4.0 / 3.0)).abs() < 1.0e-9,
                "W={w} must be 4/3 passes, got {}",
                bf16_hd256.effective_passes(w)
            );
        }
        // W = 11..=16 (66..=96 Q-rows): Bq48, 2 q_blocks -> 2.0 passes
        for w in 11..=16 {
            assert!(
                (bf16_hd256.effective_passes(w) - 2.0).abs() < 1.0e-9,
                "W={w} must be 2.0 passes, got {}",
                bf16_hd256.effective_passes(w)
            );
        }
        // W > 16 (> 96 Q-rows): Bq64 -> ceil(W*6/64)
        assert!((bf16_hd256.effective_passes(22) - 3.0).abs() < 1.0e-9);

        // HD = 128 always uses Bq64.
        let hd128 = KvPassGeometry::TensorSplit {
            gqa: 6,
            head_dim: 128,
            is_bq32_quant: false,
        };
        assert!((hd128.effective_passes(10) - 1.0).abs() < 1.0e-9);
        assert!((hd128.effective_passes(11) - 2.0).abs() < 1.0e-9);
    }

    #[test]
    fn kv_pass_cost_tracker_recovers_from_cold_pso_compile_poisoning_at_75k_to_98k() {
        let geom = KvPassGeometry::TensorSplit {
            gqa: 6,
            head_dim: 256,
            is_bq32_quant: false,
        };
        let mut tracker = KvPassCostTracker::with_geometry(geom);
        // Synthetic cold PSO-compile spike on warmup round (`kv = 59`, `W = 3`, `153.76 ms`).
        tracker.observe(&[3], &[59], 153.76, 153.76);
        assert!((tracker.base_step_ms() - 153.76).abs() < 1.0e-6);

        // Subsequent real long-KV steps (`75K–98K`, `W = 16`, true `base = 38.0 ms`,
        // true `per_pass_ms_per_1k_kv = 0.16 ms/pass/1K`).
        let true_base = 38.0f64;
        let true_slope = 0.16f64;
        for step in 0..40 {
            let kv = if step % 2 == 0 { 75_700 } else { 98_800 };
            let passes = tracker.passes_1k(&[16], &[kv]);
            let wall = true_base + true_slope * passes;
            tracker.observe(&[16], &[kv], true_base, wall);
        }
        assert!(
            (tracker.base_step_ms() - true_base).abs() < 1.0,
            "base_step_ms must snap down from poisoned 153.76 ms to ~{true_base}, got {}",
            tracker.base_step_ms()
        );
        assert!(
            (tracker.per_pass_ms_per_1k_kv() - true_slope).abs() < 0.01,
            "per_pass_ms_per_1k_kv must calibrate to ~{true_slope}, got {}",
            tracker.per_pass_ms_per_1k_kv()
        );

        // Steady-state thermal DVFS tracking: an isolated cool step followed by
        // sustained warmer steps must NOT ratchet `base_step_ms` permanently low.
        tracker.observe(&[4], &[75_700], 34.0, 42.0);
        let warm_base = 44.0f64;
        let warm_slope = 0.08f64;
        for _ in 0..200 {
            let passes = tracker.passes_1k(&[16], &[75_700]);
            tracker.observe(&[16], &[75_700], warm_base, warm_base + warm_slope * passes);
        }
        assert!(
            (tracker.base_step_ms() - warm_base).abs() < 1.0,
            "base_step_ms must track upward thermal DVFS to ~{warm_base}, got {}",
            tracker.base_step_ms()
        );
        assert!(
            (tracker.per_pass_ms_per_1k_kv() - warm_slope).abs() < 0.015,
            "per_pass_ms_per_1k_kv must remain accurate under thermal DVFS (~{warm_slope}), got {}",
            tracker.per_pass_ms_per_1k_kv()
        );
    }

    #[test]
    fn moe_256_top8_tensor_cost_is_monotonic_and_steeper_than_128_expert() {
        let e256_bf16 = VerifyCostRegime::moe_256_top8_tensor(false);
        let e256_w4a8 = VerifyCostRegime::moe_256_top8_tensor(true);
        let e128_bf16 = VerifyCostRegime::looped_moe_128_top8_tensor(false);

        // Sanity-check coupon-collector unique active experts:
        // E_active(N) = 256 * (1 - (1 - 8/256)^N) -> ~57.4 at N=8, ~102.0 at N=16, ~136.5 at N=24.
        let active = |n: i32| 256.0f64 * (1.0 - (1.0 - 8.0 / 256.0f64).powi(n));
        assert!((active(8) - 57.43).abs() < 0.1);
        assert!((active(16) - 101.97).abs() < 0.1);
        assert!((active(24) - 136.53).abs() < 0.1);

        assert!(matches!(
            e256_w4a8,
            VerifyCostRegime::SparseMoe {
                w4a8_cutoff: Some(128),
                ..
            }
        ));
        assert!(matches!(
            e256_bf16,
            VerifyCostRegime::SparseMoe {
                w4a8_cutoff: None,
                ..
            }
        ));

        for regime in [e256_bf16, e256_w4a8] {
            assert!((regime.relative_verify_cost(1) - 1.0).abs() < 1e-5);
            let mut prev = regime.relative_verify_cost(1);
            for r in 2..=256 {
                let c = regime.relative_verify_cost(r);
                assert!(
                    c.is_finite() && c >= prev,
                    "moe_256_top8_tensor relative_verify_cost must be monotonic: r={r} ({c}) < prev ({prev})"
                );
                prev = c;
            }
            for lanes in [1usize, 2, 4, 8] {
                let mut prev_l = regime.relative_verify_cost_for_lanes(lanes, lanes);
                for r in (lanes + 1)..=(lanes * 8).max(160) {
                    let c = regime.relative_verify_cost_for_lanes(lanes, r);
                    assert!(
                        c.is_finite() && c >= prev_l,
                        "moe_256_top8_tensor relative_verify_cost_for_lanes(lanes={lanes}, r={r})={c} < prev={prev_l}"
                    );
                    prev_l = c;
                }
            }
        }

        // Steeper DRAM scaling than 128-expert MoE for multi-row verify batches.
        for r in [8usize, 12, 16, 24, 32] {
            assert!(
                e256_bf16.relative_verify_cost(r) > e128_bf16.relative_verify_cost(r),
                "256-expert cost at r={r} ({}) must exceed 128-expert ({})",
                e256_bf16.relative_verify_cost(r),
                e128_bf16.relative_verify_cost(r)
            );
        }
        // Below the real `total_rows >= 128` hardware W4A8 MoE dispatch boundary,
        // `e256_w4a8` must match `e256_bf16`; above `128`, W4A8 amortizes cleanly
        // without non-monotonic dips.
        for r in [8usize, 16, 32, 48, 64, 128] {
            assert!(
                (e256_w4a8.relative_verify_cost(r) - e256_bf16.relative_verify_cost(r)).abs()
                    < 1e-5,
                "W4A8 cost at r={r} ({}) must match BF16 ({}) below cutoff 128",
                e256_w4a8.relative_verify_cost(r),
                e256_bf16.relative_verify_cost(r)
            );
        }
        for r in [129usize, 160, 192, 256] {
            assert!(
                e256_w4a8.relative_verify_cost(r) < e256_bf16.relative_verify_cost(r),
                "W4A8 cost at r={r} ({}) must be below BF16 ({}) above cutoff 128",
                e256_w4a8.relative_verify_cost(r),
                e256_bf16.relative_verify_cost(r)
            );
        }
    }

    #[test]
    fn moe_256_top8_tensor_allocates_sensible_widths_at_c1_c2_c4_c8() {
        let mut bf16_budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 8,
            max_lane_proposals: 15,
            max_total_rows: 128,
            draft_overhead_ratio: 0.15,
            min_node_probability: 0.09,
            regime: VerifyCostRegime::moe_256_top8_tensor(false),
        });
        let mut w4a8_budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 8,
            max_lane_proposals: 15,
            max_total_rows: 128,
            draft_overhead_ratio: 0.15,
            min_node_probability: 0.09,
            regime: VerifyCostRegime::moe_256_top8_tensor(true),
        });

        let mod_probs = [
            0.90f32, 0.74, 0.58, 0.44, 0.33, 0.25, 0.19, 0.14, 0.11, 0.09, 0.07, 0.05,
        ];
        let low_probs = [0.65f32, 0.38, 0.20, 0.11, 0.06, 0.04, 0.02];
        let high_lookup = [
            0.97f32, 0.93, 0.88, 0.82, 0.75, 0.68, 0.61, 0.54, 0.46, 0.38, 0.30, 0.22,
        ];

        // c = 1: moderate stays in single b8 block (5..=8), high lookup expands past 8 (9..=15).
        let p1_mod = bf16_budget.allocate(&[LaneVerifyInput {
            estimates: &mod_probs,
            max_proposals: 12,
            remaining_tokens: Some(128),
        }]);
        assert!(
            (5..=8).contains(&p1_mod.total_rows),
            "c=1 moderate 256-expert should verify 5..=8 rows, got {}",
            p1_mod.total_rows
        );
        let p1_high = bf16_budget.allocate(&[LaneVerifyInput {
            estimates: &high_lookup,
            max_proposals: 12,
            remaining_tokens: Some(128),
        }]);
        assert!(
            (9..=13).contains(&p1_high.total_rows),
            "c=1 high-confidence lookup should expand to 9..=13 rows, got {}",
            p1_high.total_rows
        );

        // c = 2: moderate stays inside m16 tile (`8..=16` total rows, `W = 4..=8` per lane);
        // low-confidence contracts toward `W = 3..=5` (`6..=10` total rows).
        let p2_mod = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &mod_probs,
                max_proposals: 10,
                remaining_tokens: Some(128),
            }; 2],
        );
        assert!(
            (8..=16).contains(&p2_mod.total_rows),
            "c=2 moderate 256-expert must stay within m16 tile (8..=16 rows), got {}",
            p2_mod.total_rows
        );
        let p2_low = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &low_probs,
                max_proposals: 7,
                remaining_tokens: Some(128),
            }; 2],
        );
        assert!(
            p2_low.total_rows < p2_mod.total_rows && (4..=10).contains(&p2_low.total_rows),
            "c=2 low-confidence ({}) must contract below moderate ({})",
            p2_low.total_rows,
            p2_mod.total_rows
        );

        // c = 4: smooth allocation inside `16..=32` rows.
        let p4 = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &mod_probs,
                max_proposals: 7,
                remaining_tokens: Some(128),
            }; 4],
        );
        assert!(
            (16..=32).contains(&p4.total_rows),
            "c=4 256-expert should verify 16..=32 rows, got {}",
            p4.total_rows
        );

        // c = 8: sensible scaling (`24..=56` rows) with W4A8 >= BF16.
        let p8_bf16 = bf16_budget.allocate(
            &[LaneVerifyInput {
                estimates: &mod_probs,
                max_proposals: 7,
                remaining_tokens: Some(128),
            }; 8],
        );
        let p8_w4a8 = w4a8_budget.allocate(
            &[LaneVerifyInput {
                estimates: &mod_probs,
                max_proposals: 7,
                remaining_tokens: Some(128),
            }; 8],
        );
        assert!(
            (24..=56).contains(&p8_bf16.total_rows),
            "c=8 256-expert BF16 should verify 24..=56 rows, got {}",
            p8_bf16.total_rows
        );
        assert!(
            p8_w4a8.total_rows >= p8_bf16.total_rows,
            "c=8 W4A8 ({}) must allocate at least as many rows as BF16 ({})",
            p8_w4a8.total_rows,
            p8_bf16.total_rows
        );
    }

    #[test]
    fn hardware_seeded_c2_step_curve_prices_marginal_rows_and_long_kv_context() {
        let mut budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 4,
            max_lane_proposals: 15,
            max_total_rows: 63,
            draft_overhead_ratio: 0.12,
            min_node_probability: 0.03,
            regime: VerifyCostRegime::moe_256_top8_tensor(false),
        });

        // Seed real Apple M5 Max c=2 step costs: cost(16)/cost(4) = 1.358.
        budget.seed_hardware_step_costs(2, &[(4, 16.0), (8, 18.2), (16, 21.728)]);
        let curve = budget
            .measured_step_curve(2)
            .expect("seeded c=2 curve")
            .clone();
        let ratio_16_4 =
            curve.step_ms(16, budget.config().regime) / curve.step_ms(4, budget.config().regime);
        assert!(
            (ratio_16_4 - 1.358).abs() < 1e-3,
            "expected hardware ratio 1.358, got {ratio_16_4}"
        );

        // On uncertain rounds, hardware-measured c=2 cost must NOT blindly
        // over-allocate W = 8+8 = 16 rows.
        let uncertain = [0.68f32, 0.42, 0.24, 0.13, 0.07, 0.04, 0.02];
        let inputs = [
            LaneVerifyInput {
                estimates: &uncertain,
                max_proposals: 7,
                remaining_tokens: Some(256),
            },
            LaneVerifyInput {
                estimates: &uncertain,
                max_proposals: 7,
                remaining_tokens: Some(256),
            },
        ];
        let short_plan = budget.allocate_with_contexts(&inputs, 2, &[4_096, 4_096]);
        assert!(
            short_plan.total_rows < 16,
            "hardware-calibrated c=2 uncertain round should contract below 16 rows, got {}",
            short_plan.total_rows
        );

        // Because `seed_hardware_step_costs` anchors `base_step_ms`, long-KV
        // observations (e.g. 96K + 120K) immediately teach `KvPassCostTracker`
        // without requiring an earlier <= 4K decode turn.
        for _ in 0..16 {
            let base_8 = curve.step_ms(8, budget.config().regime);
            let wall_ms = base_8 + 0.18 * (96.0 + 120.0);
            budget.observe_step_with_contexts(&[4, 4], &[96_000, 120_000], wall_ms * 1_000.0);
        }
        assert!(
            budget.per_pass_ms_per_1k_kv() > 0.10,
            "seeded base_step_ms must learn KV-pass slope at 96K-120K, got {}",
            budget.per_pass_ms_per_1k_kv()
        );

        // High-confidence lookup lanes at 96K-120K KV should respect the extra
        // KV pass cliff past W=8 (rows > 8 incurs a second KV pass!).
        let strong = [
            0.95f32, 0.90, 0.85, 0.80, 0.72, 0.65, 0.58, 0.45, 0.30, 0.18,
        ];
        let wide_inputs = [
            LaneVerifyInput {
                estimates: &strong,
                max_proposals: 10,
                remaining_tokens: Some(256),
            },
            LaneVerifyInput {
                estimates: &strong,
                max_proposals: 10,
                remaining_tokens: Some(256),
            },
        ];
        let short_wide = budget.allocate_with_contexts(&wide_inputs, 2, &[1_024, 1_024]);
        let long_wide = budget.allocate_with_contexts(&wide_inputs, 2, &[96_000, 120_000]);
        assert!(
            long_wide.total_rows <= short_wide.total_rows,
            "long-KV context ({}) must not exceed short-KV allocation ({})",
            long_wide.total_rows,
            short_wide.total_rows
        );
    }

    #[test]
    fn startup_probes_seed_base_step_ms_and_track_kv_slope_immediately_at_64k() {
        let mut budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 4,
            max_lane_proposals: 15,
            max_total_rows: 63,
            draft_overhead_ratio: 0.12,
            min_node_probability: 0.03,
            regime: VerifyCostRegime::moe_256_top8_tensor(false),
        });

        // Seed from startup probes covering full M16 and M32 boundaries:
        // c=1: r in {2, 8, 16}; c=2: r in {4, 8, 16, 24, 32}.
        let c1_samples = [(2, 13.6), (8, 15.04), (16, 17.99)];
        let c2_samples = [(4, 15.2), (8, 16.5), (16, 17.99), (24, 22.8), (32, 27.6)];
        budget.seed_hardware_step_costs(1, &c1_samples);
        budget.seed_hardware_step_costs(2, &c2_samples);

        assert!(budget.base_step_ms(1) > 0.0);
        assert!(budget.base_step_ms(2) > 0.0);
        assert!(budget.kv_pass_tracker().base_step_ms() > 0.0);

        let table_c2 = budget.step_cost_ms_table(2, 32);
        assert_eq!(table_c2.len(), 33);
        for r in 3..=32 {
            assert!(
                table_c2[r] >= table_c2[r - 1] - 1e-4,
                "c=2 step_cost_ms_table must be monotonic at r={r}"
            );
        }

        // Request #1 arrives directly at 64K context (never saw <= 4K context!),
        // interleaving c=1 W=16 and c=2 W=(12, 4) and W=(14, 10) (total_rows=24).
        let true_slope = 0.085f64;
        let c1_curve = budget.measured_step_curve(1).unwrap().clone();
        let c2_curve = budget.measured_step_curve(2).unwrap().clone();
        for step in 0..32 {
            match step % 3 {
                0 => {
                    let rows = [16usize];
                    let kvs = [64_000usize];
                    let base = c1_curve.step_ms(16, budget.config().regime);
                    let passes = KvPassCostTracker::total_passes_1k(&rows, &kvs);
                    let wall_us = (base + true_slope * passes) * 1_000.0;
                    budget.observe_step_with_contexts(&rows, &kvs, wall_us);
                }
                1 => {
                    let rows = [12usize, 4usize];
                    let kvs = [64_000usize, 64_000usize];
                    let base = c2_curve.step_ms(16, budget.config().regime);
                    let passes = KvPassCostTracker::total_passes_1k(&rows, &kvs);
                    let wall_us = (base + true_slope * passes) * 1_000.0;
                    budget.observe_step_with_contexts(&rows, &kvs, wall_us);
                }
                _ => {
                    let rows = [14usize, 10usize];
                    let kvs = [64_000usize, 64_000usize];
                    let base = c2_curve.step_ms(24, budget.config().regime);
                    let passes = KvPassCostTracker::total_passes_1k(&rows, &kvs);
                    let wall_us = (base + true_slope * passes) * 1_000.0;
                    budget.observe_step_with_contexts(&rows, &kvs, wall_us);
                }
            }
        }
        let learned = budget.per_pass_ms_per_1k_kv();
        assert!(
            (learned - true_slope).abs() < 1e-3,
            "seeded VerifyBudget must immediately track true KV slope {true_slope} at 64K across c=1/c=2 W<=16, got {learned}"
        );

        // An unprobed lane count (c=3) arriving directly at 64K must extrapolate
        // its baseline from startup c=2 instead of staying stuck at 0.0.
        budget.observe_step_with_contexts(&[4, 4, 4], &[64_000, 64_000, 64_000], 45_000.0);
        assert!(
            budget.base_step_ms(3) > 0.0,
            "unprobed c=3 must extrapolate baseline from seeded c=2 even at 64K context"
        );
    }

    #[test]
    fn pooled_c2_budget_allocates_asymmetric_m16_tile_with_higher_yield_than_static_8_8() {
        let mut budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: 4,
            max_lane_proposals: 15,
            max_total_rows: 32,
            draft_overhead_ratio: 0.12,
            min_node_probability: 0.03,
            regime: VerifyCostRegime::moe_256_top8_tensor(false),
        });
        budget.seed_hardware_step_costs(
            2,
            &[(4, 15.2), (8, 16.5), (16, 17.99), (24, 22.8), (32, 27.6)],
        );

        // High-confidence Lane A (15-node branched tree) + low-confidence Lane B.
        let lane_a = [
            0.95f32, 0.90, 0.85, 0.80, 0.74, 0.68, 0.62, 0.56, 0.50, 0.44, 0.38, 0.32, 0.25, 0.18,
            0.12,
        ];
        let lane_b = [
            0.42f32, 0.18, 0.08, 0.04, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
            0.01,
        ];
        let plan = budget.allocate_with_contexts(
            &[
                LaneVerifyInput {
                    estimates: &lane_a,
                    max_proposals: 15,
                    remaining_tokens: Some(256),
                },
                LaneVerifyInput {
                    estimates: &lane_b,
                    max_proposals: 15,
                    remaining_tokens: Some(256),
                },
            ],
            2,
            &[4_096, 4_096],
        );

        let w0 = 1 + plan.proposals_per_lane[0];
        let w1 = 1 + plan.proposals_per_lane[1];
        assert!(
            w0 > 8 && w1 < 8 && plan.total_rows <= 16,
            "pooled c=2 must allocate asymmetric (w0={w0} > 8, w1={w1} < 8) inside M16 (total={})",
            plan.total_rows
        );

        let table = budget.step_cost_ms_table(2, 32);
        let pooled_yield = plan.expected_tokens / table[plan.total_rows];
        let static_8_8_expected: f32 =
            2.0 + lane_a[..7].iter().sum::<f32>() + lane_b[..7].iter().sum::<f32>();
        let static_8_8_yield = static_8_8_expected / table[16];
        assert!(
            pooled_yield > static_8_8_yield,
            "pooled ({w0},{w1}) yield {pooled_yield:.4} tok/ms must beat static (8,8) {static_8_8_yield:.4} tok/ms"
        );
    }
}
