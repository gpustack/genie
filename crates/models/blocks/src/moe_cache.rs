//! Model-agnostic UMA residency planner and scan-resistant, epoch-pinned MoE
//! expert slot cache.
//!
//! This module contains pure safe Rust (`#![forbid(unsafe_code)]`) scheduling
//! and residency policy logic decoupled from GPU buffers and model weights:
//! - [`plan_moe_residency`] computes usable UMA headroom, selects
//!   [`ExpertResidencyMode::FullResident`] vs [`ExpertResidencyMode::Streamed`],
//!   and distributes per-layer slot counts weighted by visit frequency (e.g. via
//!   [`visit_weights_from_schedule`]).
//! - [`MoeLayerCache`] manages a bounded `[slot_count]` expert residency pool
//!   with scan-resistant Probation/Protected eviction and monotonic GPU
//!   completion-epoch pinning so NVMe DMA never races in-flight GPU waves.

use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::looped::LoopSchedule;

/// Sentinel slot index indicating an expert is not resident (or excluded from
/// the current execution wave).
pub const SLOT_ABSENT: u32 = u32::MAX;

/// Current on-disk schema version for [`ExpertHotsetProfile`].
pub const EXPERT_HOTSET_VERSION: u32 = 2;

/// Oldest backward-compatible schema version accepted by
/// [`ExpertHotsetProfile::load_validated`].
const MIN_EXPERT_HOTSET_VERSION: u32 = 1;

/// Minimum explicit OS and desktop-application memory reserve (`2 GiB`).
pub const MIN_OS_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default runtime scratch reserve subtracted by [`safe_uma_budget_bytes`] (`512 MiB`).
pub const DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum per-expert probability tolerance when validating persisted `sorted_mass`.
const MAX_SORTED_MASS_PROB: f32 = 1.0 + 1.0e-4;

/// Maximum aggregate mass slack above `top_k` when validating persisted `sorted_mass`.
const MAX_SORTED_MASS_SUM_SLACK: f64 = 1.0e-2;

/// Filename for the per-checkpoint streamed MoE hot-expert profile inside the
/// scoped cold-tier cache directory.
pub const EXPERT_HOTSET_FILENAME: &str = "expert-hotset.json";

/// Minimum routed tokens required before exporting or saving a hotset profile.
pub const MIN_EXPERT_HOTSET_TOKENS: u64 = 4_096;

/// Minimum wall-clock interval between periodic hotset profile saves during
/// serving.
pub const EXPERT_HOTSET_SAVE_INTERVAL: Duration = Duration::from_secs(600);

/// Routed-token interval between `0.5x` exponential decay passes over
/// [`MoeLayerCache`] online expert hotness scores.
const HOTSET_DECAY_INTERVAL_TOKENS: u64 = 4_096;

/// Upper bound on hotset JSON file size accepted by [`ExpertHotsetProfile::load_validated`].
const MAX_HOTSET_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Process-unique counter for atomic hotset temporary filenames.
static HOTSET_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Maximum saturating frequency counter for S3-FIFO / frequency-weighted Clock.
const MAX_SLOT_FREQ: u8 = 3;

/// User/runtime policy controlling routed MoE expert residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertResidencyPolicy {
    /// Context-First Default-Lazy residency: prefer full user context first,
    /// allocate demand-paged streaming pools (with Identity-Slot in-place
    /// promotion when full capacity fits) rather than eagerly faulting cold
    /// experts at startup.
    #[default]
    Auto,
    /// Opt out of streaming and force full residency (`--no-expert-streaming`).
    ForceResident,
    /// Enforce a synthetic byte ceiling on routed expert pool + shared staging
    /// (`GENIE_EXPERT_CACHE_BYTES`), clamped to usable UMA headroom.
    CappedBytes(usize),
}

/// Resolved MoE expert residency strategy selected once from UMA headroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertResidencyMode {
    /// All routed experts stay permanently resident in GPU UMA (zero indirection).
    FullResident,
    /// Routed experts share bounded per-layer GPU slot pools streamed from NVMe.
    Streamed {
        /// Total GPU pool bytes allocated for resident expert slots across layers.
        resident_bytes: usize,
        /// Total bytes of all routed experts in the checkpoint across layers.
        total_expert_bytes: usize,
        /// Sum of resident expert slots across all MoE layers.
        slot_count: usize,
    },
}

/// Per-layer routed expert geometry and residency priority input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerExpertSpec {
    /// Total routed experts `E` in this layer (unbounded up to `u32::MAX`).
    pub num_experts: usize,
    /// Experts activated per token (`top_k <= num_experts`).
    pub top_k: usize,
    /// Resident GPU footprint of one expert in bytes.
    pub bytes_per_expert: usize,
    /// Relative visit frequency weight per forward pass (e.g. `num_passes` for
    /// looped core layers, `1` for prelude/coda or non-looped layers).
    pub visit_weight: usize,
}

/// Inputs to [`plan_moe_residency`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UmaResidencyInputs {
    /// Metal `recommendedMaxWorkingSetSize` reported by the device.
    pub recommended_max_working_set_bytes: u64,
    /// Physical unified memory size of the host in bytes.
    pub total_uma_bytes: u64,
    /// Fixed non-expert reservations (trunk weights, embeddings, attention,
    /// routers, shared experts, KV pool, workspace, drafter, OS reserve).
    pub fixed_non_expert_bytes: usize,
    /// Shared cross-layer split-interleave staging buffer bytes required when
    /// streamed (`0` for fused `w13` layouts).
    pub shared_staging_bytes: usize,
    /// Per-MoE-layer expert geometry and visit-frequency specs.
    pub layer_specs: Vec<LayerExpertSpec>,
    /// Residency policy (`Auto`, `ForceResident`, or `CappedBytes`).
    pub policy: ExpertResidencyPolicy,
}

/// Resolved startup residency plan returned by [`plan_moe_residency`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UmaResidencyPlan {
    /// Resolved mode (`FullResident` or `Streamed`).
    pub mode: ExpertResidencyMode,
    /// Allocated resident slots per MoE layer (`num_experts` each when full-resident).
    pub layer_slots: Vec<usize>,
    /// Total routed experts across all MoE layers (`sum(layer_specs[l].num_experts)`).
    pub total_experts: usize,
    /// Net byte budget available for expert slot pools (excluding shared staging).
    pub expert_budget_bytes: usize,
    /// Shared cross-layer split-interleave staging bytes (`0` when full-resident).
    pub shared_staging_bytes: usize,
    /// Total bytes across `layer_slots` (`sum(layer_slots[l] * bytes_per_expert[l])`).
    pub total_pool_bytes: usize,
}

impl UmaResidencyPlan {
    /// Whether this plan activates NVMe expert streaming.
    pub fn is_streamed(&self) -> bool {
        matches!(self.mode, ExpertResidencyMode::Streamed { .. })
    }

    /// Combined pool + shared staging footprint in bytes.
    pub fn total_streamed_bytes(&self) -> usize {
        self.total_pool_bytes
            .saturating_add(self.shared_staging_bytes)
    }

    /// Whether every MoE layer in a streamed plan has full identity capacity
    /// (`layer_slots[l] == num_experts` across all layers).
    pub fn is_identity_full_capacity(&self) -> bool {
        self.is_streamed()
            && self
                .layer_slots
                .iter()
                .try_fold(0usize, |acc, &s| acc.checked_add(s))
                == Some(self.total_experts)
    }
}

/// Workload kind determining the burst step width `W_step` for coupon-collector
/// `B_moe_sustain` estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeStepWorkload {
    /// Prefill-only decision model (e.g. `Clef-2`): `W_step = 1` (`S_l = k_l`).
    Decision,
    /// Speculative generative model: `W_step = max_spec_width.max(1)` (typically `16`).
    SpeculativeGeneration { max_spec_width: usize },
    /// Non-speculative generative model: `W_step = concurrency.max(1)`.
    Generation { concurrency: usize },
}

impl MoeStepWorkload {
    /// Effective step width `W_step >= 1` for coupon-collector burst working-set sizing.
    pub const fn step_width(self) -> usize {
        match self {
            Self::Decision => 1,
            Self::SpeculativeGeneration { max_spec_width } => {
                if max_spec_width == 0 {
                    1
                } else {
                    max_spec_width
                }
            }
            Self::Generation { concurrency } => {
                if concurrency == 0 {
                    1
                } else {
                    concurrency
                }
            }
        }
    }
}

/// Bandwidth and trunk-footprint parameters for empirical hotset mass-knee
/// working-set sizing (`S_{l,hotset}`).
#[derive(Debug, Clone, Copy)]
pub struct HotsetKneeInputs<'a> {
    /// Validated `ExpertHotsetProfile` v2 carrying per-layer `sorted_mass`.
    pub profile: &'a ExpertHotsetProfile,
    /// Non-expert resident trunk bytes read per step (`B_trunk`).
    pub trunk_bytes: usize,
    /// Measured or hardware-derived UMA memory bandwidth (`BW_UMA`, bytes/sec).
    pub uma_bandwidth_bytes_per_sec: f64,
    /// Measured or hardware-derived NVMe read bandwidth (`BW_NVMe`, bytes/sec).
    pub nvme_bandwidth_bytes_per_sec: f64,
}

/// Inputs to [`plan_moe_residency_context_first`] for Context-First Default-Lazy
/// MoE expert residency planning.
#[derive(Debug, Clone)]
pub struct ContextFirstResidencyInputs<'a> {
    /// Metal `recommendedMaxWorkingSetSize` reported by the device.
    pub recommended_max_working_set_bytes: u64,
    /// Physical unified memory size of the host in bytes.
    pub total_uma_bytes: u64,
    /// Fixed non-expert reservations (trunk weights, embeddings, attention,
    /// routers, shared experts, KV pool, workspace, drafter, PLE slab, etc.).
    pub fixed_non_expert_bytes: usize,
    /// Shared cross-layer split-interleave staging buffer bytes required when
    /// streamed (`0` for native split-`w13` or fused-interleaved layouts).
    pub shared_staging_bytes: usize,
    /// Per-MoE-layer expert geometry and visit-frequency specs.
    pub layer_specs: Vec<LayerExpertSpec>,
    /// Residency policy (`Auto`, `ForceResident`, or `CappedBytes`).
    pub policy: ExpertResidencyPolicy,
    /// Optional cap applied strictly to [`ExpertResidencyPolicy::Auto`] pools
    /// (e.g. from `genie plan` or `ModelManager` co-residency planning). Never
    /// alters `ForceResident` or `CappedBytes`. Clamped to at least `B_moe_min`
    /// when physical headroom permits so `Auto` stays runnable.
    pub auto_expert_pool_cap_bytes: Option<usize>,
    /// Optional explicit safe UMA budget (`B_safe`). When `None`, derived via
    /// [`safe_uma_budget_bytes`] with [`DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES`].
    pub safe_budget_bytes_override: Option<usize>,
    /// Effective number of co-resident models (`N_eff >= 1`). Values `>= 2`
    /// enforce the Phase-2 co-residency cap `min(B_safe, B_anon_ceil) / N_eff`
    /// under [`ExpertResidencyPolicy::Auto`].
    pub co_resident_models: usize,
    /// Step width `W_step` for coupon-collector `B_moe_sustain` (`1` for
    /// Decision, `16` for speculative generation, `concurrency` for plain).
    pub burst_step_width: usize,
    /// Optional validated `ExpertHotsetProfile` (v2) used for concave
    /// marginal-miss-bytes slot distribution.
    pub hotset_profile: Option<&'a ExpertHotsetProfile>,
    /// Optional empirical mass-knee inputs overriding coupon-collector
    /// `B_moe_sustain` when a validated v2 hotset profile is present.
    pub hotset_knee: Option<HotsetKneeInputs<'a>>,
    /// Optional live host wireable UMA ceiling (`B_total - B_wired_other -
    /// B_compressor - os_reserve_bytes`) sensed via Darwin `host_statistics64`.
    /// Clamps both `Auto` and oversized `CappedBytes` pools to prevent IOGPU
    /// wired-memory thrashing while leaving `ForceResident` explicit.
    pub live_genie_ceiling_bytes: Option<usize>,
}

impl<'a> ContextFirstResidencyInputs<'a> {
    /// Construct Context-First Default-Lazy inputs with single-model defaults
    /// (`co_resident_models = 1`, `burst_step_width = 1`, no overrides).
    pub fn new(
        recommended_max_working_set_bytes: u64,
        total_uma_bytes: u64,
        fixed_non_expert_bytes: usize,
        shared_staging_bytes: usize,
        layer_specs: Vec<LayerExpertSpec>,
        policy: ExpertResidencyPolicy,
    ) -> Self {
        Self {
            recommended_max_working_set_bytes,
            total_uma_bytes,
            fixed_non_expert_bytes,
            shared_staging_bytes,
            layer_specs,
            policy,
            auto_expert_pool_cap_bytes: None,
            safe_budget_bytes_override: None,
            co_resident_models: 1,
            burst_step_width: 1,
            hotset_profile: None,
            hotset_knee: None,
            live_genie_ceiling_bytes: None,
        }
    }

    /// Set an optional [`ExpertResidencyPolicy::Auto`]-only pool byte cap.
    pub fn with_auto_expert_pool_cap_bytes(mut self, cap_bytes: Option<usize>) -> Self {
        self.auto_expert_pool_cap_bytes = cap_bytes;
        self
    }

    /// Override the derived `B_safe` budget (for callers that already computed
    /// `HostProfile::safe_budget_bytes` or synthetic test hosts).
    pub fn with_safe_budget_bytes_override(mut self, safe_bytes: Option<usize>) -> Self {
        self.safe_budget_bytes_override = safe_bytes;
        self
    }

    /// Set the effective co-resident model count `N_eff`.
    pub fn with_co_resident_models(mut self, co_resident_models: usize) -> Self {
        self.co_resident_models = co_resident_models.max(1);
        self
    }

    /// Set the burst step width `W_step` for coupon-collector `B_moe_sustain`.
    pub fn with_burst_step_width(mut self, burst_step_width: usize) -> Self {
        self.burst_step_width = burst_step_width.max(1);
        self
    }

    /// Attach a validated `ExpertHotsetProfile` for concave water-filling.
    pub fn with_hotset_profile(mut self, hotset_profile: Option<&'a ExpertHotsetProfile>) -> Self {
        self.hotset_profile = hotset_profile;
        self
    }

    /// Attach empirical hotset mass-knee bandwidth inputs.
    pub fn with_hotset_knee(mut self, hotset_knee: Option<HotsetKneeInputs<'a>>) -> Self {
        self.hotset_knee = hotset_knee;
        self
    }

    /// Set the live host wireable UMA ceiling (`B_live_genie_ceil`) sensed
    /// from Darwin `host_statistics64`.
    pub fn with_live_genie_ceiling_bytes(mut self, bytes: Option<usize>) -> Self {
        self.live_genie_ceiling_bytes = bytes;
        self
    }
}

/// Execution phase supplied to [`MoeLayerCache::plan_step_waves_with_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPhase {
    /// Decode or speculative verify step: promotes hits into `Protected` tier.
    DecodeOrVerify,
    /// Non-final prefill chunk (or prefill-only `ModelKind::Decision`): scan-resistant,
    /// never promotes out of `Probation`.
    IntermediatePrefillScan,
    /// Final prefill chunk before generation: scan-resistant against `Protected`,
    /// orders misses so prompt-tail experts execute last and remain resident for Token 1.
    FinalPrefillChunk,
}

/// Result of [`MoeLayerCache::claim_lookahead_probation`], carrying the exact
/// `(expert_id, dst_slot)` pairs claimed for speculative NVMe prefetch.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LookaheadClaim {
    /// `(expert_id, dst_slot)` pairs claimed in free or unpinned `Probation` (`freq = 0`) slots.
    pub loads: Vec<(u32, u32)>,
}

impl LookaheadClaim {
    /// Whether zero experts were claimed.
    pub fn is_empty(&self) -> bool {
        self.loads.is_empty()
    }

    /// Number of claimed `(expert_id, dst_slot)` pairs.
    pub fn len(&self) -> usize {
        self.loads.len()
    }

    /// Borrow the claimed `(expert_id, dst_slot)` pairs.
    pub fn loads(&self) -> &[(u32, u32)] {
        &self.loads
    }

    /// Extract the claimed `expert_id`s in claim order.
    pub fn expert_ids(&self) -> Vec<u32> {
        self.loads.iter().map(|&(eid, _)| eid).collect()
    }
}

/// Errors produced by UMA residency planning or [`MoeLayerCache`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoeCacheError {
    /// Fixed reservations plus minimum active `top_k` staging exceed available UMA/cap.
    InsufficientUma {
        required_bytes: usize,
        available_bytes: usize,
    },
    /// Invalid configuration, shape, expert ID, slot ID, or epoch argument.
    InvalidConfig(String),
}

impl fmt::Display for MoeCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientUma {
                required_bytes,
                available_bytes,
            } => write!(
                formatter,
                "insufficient UMA for MoE expert residency: required {required_bytes} bytes, available {available_bytes} bytes"
            ),
            Self::InvalidConfig(reason) => write!(formatter, "invalid MoE cache config: {reason}"),
        }
    }
}

impl std::error::Error for MoeCacheError {}

/// Count forward-pass visits per physical layer from a [`LoopSchedule`].
///
/// Core looped layers receive `num_passes` weight while prelude and coda layers
/// receive `1`. Falls back to uniform `1` weights if `schedule` is invalid.
pub fn visit_weights_from_schedule(schedule: &LoopSchedule) -> Vec<usize> {
    if schedule.validate().is_err() {
        return vec![1; schedule.num_physical_layers];
    }
    let mut weights = vec![0usize; schedule.num_physical_layers];
    let total_visits = schedule.total_virtual_layers().unwrap_or(0);
    for visit in 0..total_visits {
        if let Ok(layer) = schedule.physical_layer(visit) {
            weights[layer] += 1;
        }
    }
    weights
}

/// Compute usable UMA working set `B_usable = min(recommendedMaxWorkingSetSize, 3/4 * B_UMA)`.
pub fn usable_uma_bytes(recommended_max_working_set_bytes: u64, total_uma_bytes: u64) -> usize {
    let three_quarter_uma = ((u128::from(total_uma_bytes) * 3) / 4) as u64;
    let usable_u64 = if total_uma_bytes == 0 {
        recommended_max_working_set_bytes
    } else if recommended_max_working_set_bytes == 0 {
        three_quarter_uma
    } else {
        recommended_max_working_set_bytes.min(three_quarter_uma)
    };
    usize::try_from(usable_u64).unwrap_or(usize::MAX)
}

/// Compute macOS XNU anonymous VM compressor ceiling `B_anon_ceil = min(B_usable, 3/5 * B_UMA)`.
pub fn anon_vm_ceiling_bytes(
    recommended_max_working_set_bytes: u64,
    total_uma_bytes: u64,
) -> usize {
    let usable = usable_uma_bytes(recommended_max_working_set_bytes, total_uma_bytes);
    if total_uma_bytes == 0 {
        return usable;
    }
    let sixty_pct_u64 = ((u128::from(total_uma_bytes) * 3) / 5) as u64;
    let sixty_pct = usize::try_from(sixty_pct_u64).unwrap_or(usize::MAX);
    usable.min(sixty_pct)
}

/// Compute OS and desktop-application memory reserve `max(1/10 * B_UMA, 2 GiB)`.
pub fn os_reserve_bytes(total_uma_bytes: u64) -> u64 {
    (total_uma_bytes / 10).max(MIN_OS_RESERVE_BYTES)
}

/// Compute safe planner UMA budget `B_safe = B_usable - max(1/10 * B_UMA, 2 GiB) - scratch_reserve_bytes`.
pub fn safe_uma_budget_bytes(
    recommended_max_working_set_bytes: u64,
    total_uma_bytes: u64,
    scratch_reserve_bytes: u64,
) -> usize {
    let usable = usable_uma_bytes(recommended_max_working_set_bytes, total_uma_bytes) as u64;
    let safe_u64 = usable
        .saturating_sub(os_reserve_bytes(total_uma_bytes))
        .saturating_sub(scratch_reserve_bytes);
    usize::try_from(safe_u64).unwrap_or(usize::MAX)
}

/// Check whether a streamable MoE checkpoint fits 100% `FullResident` (all routed
/// experts resident without streaming) alongside an extra GPU payload (such as an
/// auto-discovered external drafter) under the host's static physical UMA ceiling.
///
/// Uses only static physical UMA (`safe_uma_budget_bytes` and `anon_vm_ceiling_bytes`)
/// and NEVER volatile `vm_stat` desktop headroom so auto speculator selection and
/// SSD cold-cache namespaces stay deterministic across restarts.
pub fn static_full_resident_moe_fits(
    recommended_max_working_set_bytes: u64,
    total_uma_bytes: u64,
    policy: ExpertResidencyPolicy,
    fixed_non_expert_bytes: u64,
    routed_expert_bytes: u64,
    extra_payload_bytes: u64,
) -> bool {
    if total_uma_bytes == 0 || recommended_max_working_set_bytes == 0 {
        return false;
    }
    if let ExpertResidencyPolicy::CappedBytes(cap) = policy {
        if (cap as u64) < routed_expert_bytes {
            return false;
        }
    }
    let safe_budget = safe_uma_budget_bytes(
        recommended_max_working_set_bytes,
        total_uma_bytes,
        DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
    ) as u64;
    let static_ceiling = match policy {
        ExpertResidencyPolicy::ForceResident => safe_budget,
        ExpertResidencyPolicy::Auto | ExpertResidencyPolicy::CappedBytes(_) => {
            let anon_ceil =
                anon_vm_ceiling_bytes(recommended_max_working_set_bytes, total_uma_bytes) as u64;
            safe_budget.min(anon_ceil)
        }
    };
    let required = fixed_non_expert_bytes
        .saturating_add(routed_expert_bytes)
        .saturating_add(extra_payload_bytes);
    required <= static_ceiling
}

struct ValidatedLayerTotals {
    total_experts: usize,
    total_expert_bytes: usize,
    min_expert_bytes: usize,
}

fn validate_layer_specs(
    layer_specs: &[LayerExpertSpec],
) -> Result<ValidatedLayerTotals, MoeCacheError> {
    if layer_specs.is_empty() {
        return Err(MoeCacheError::InvalidConfig(
            "layer_specs must be non-empty".to_string(),
        ));
    }

    let mut total_expert_bytes = 0usize;
    let mut min_expert_bytes = 0usize;
    let mut total_experts = 0usize;
    for (idx, spec) in layer_specs.iter().enumerate() {
        if spec.num_experts == 0 {
            return Err(MoeCacheError::InvalidConfig(format!(
                "layer {idx}: num_experts must be non-zero"
            )));
        }
        if spec.num_experts > u32::MAX as usize {
            return Err(MoeCacheError::InvalidConfig(format!(
                "layer {idx}: num_experts ({}) exceeds u32::MAX sentinel limit",
                spec.num_experts
            )));
        }
        if spec.top_k == 0 {
            return Err(MoeCacheError::InvalidConfig(format!(
                "layer {idx}: top_k must be non-zero"
            )));
        }
        if spec.top_k > spec.num_experts {
            return Err(MoeCacheError::InvalidConfig(format!(
                "layer {idx}: top_k ({}) exceeds num_experts ({})",
                spec.top_k, spec.num_experts
            )));
        }
        if spec.bytes_per_expert == 0 {
            return Err(MoeCacheError::InvalidConfig(format!(
                "layer {idx}: bytes_per_expert must be non-zero"
            )));
        }
        if spec.visit_weight == 0 {
            return Err(MoeCacheError::InvalidConfig(format!(
                "layer {idx}: visit_weight must be non-zero"
            )));
        }

        total_experts = total_experts.checked_add(spec.num_experts).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total routed experts overflow usize".to_string())
        })?;
        let layer_total = spec
            .num_experts
            .checked_mul(spec.bytes_per_expert)
            .ok_or_else(|| {
                MoeCacheError::InvalidConfig(format!("layer {idx}: expert bytes overflow usize"))
            })?;
        total_expert_bytes = total_expert_bytes.checked_add(layer_total).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total expert bytes overflow usize".to_string())
        })?;

        let layer_min = spec
            .top_k
            .checked_mul(spec.bytes_per_expert)
            .ok_or_else(|| {
                MoeCacheError::InvalidConfig(format!(
                    "layer {idx}: minimum staging bytes overflow usize"
                ))
            })?;
        min_expert_bytes = min_expert_bytes.checked_add(layer_min).ok_or_else(|| {
            MoeCacheError::InvalidConfig("minimum staging bytes overflow usize".to_string())
        })?;
    }

    Ok(ValidatedLayerTotals {
        total_experts,
        total_expert_bytes,
        min_expert_bytes,
    })
}

/// Compute the physical single-wave execution floor `B_moe_min = B_stage + sum_l(k_l * b_l)`.
pub fn moe_min_working_set_bytes(
    layer_specs: &[LayerExpertSpec],
    shared_staging_bytes: usize,
) -> Result<usize, MoeCacheError> {
    let totals = validate_layer_specs(layer_specs)?;
    totals
        .min_expert_bytes
        .checked_add(shared_staging_bytes)
        .ok_or_else(|| {
            MoeCacheError::InvalidConfig("minimum staging + shared staging overflow".to_string())
        })
}

/// Compute the coupon-collector burst working set for one MoE layer:
/// `S_{l,burst}(W_step) = clamp(ceil(E_l * (1 - (1 - k_l / E_l)^W_step)), k_l, E_l)`.
pub fn coupon_collector_burst_slots(num_experts: usize, top_k: usize, step_width: usize) -> usize {
    if num_experts == 0 {
        return 0;
    }
    let clamped_k = top_k.min(num_experts);
    if clamped_k == 0 || clamped_k == num_experts || step_width <= 1 {
        return clamped_k;
    }
    let e_f = num_experts as f64;
    let p_miss = 1.0 - (clamped_k as f64) / e_f;
    let expected = e_f * (1.0 - p_miss.powf(step_width as f64));
    if !expected.is_finite() {
        return num_experts;
    }
    (expected.ceil() as usize).clamp(clamped_k, num_experts)
}

/// Compute the coupon-collector burst-sustainable working set
/// `B_moe_sustain = B_stage + sum_l(S_{l,burst}(W_step) * b_l)`.
pub fn moe_burst_working_set_bytes(
    layer_specs: &[LayerExpertSpec],
    shared_staging_bytes: usize,
    step_width: usize,
) -> Result<usize, MoeCacheError> {
    let _ = validate_layer_specs(layer_specs)?;
    let mut sum = shared_staging_bytes;
    for (idx, spec) in layer_specs.iter().enumerate() {
        let slots = coupon_collector_burst_slots(spec.num_experts, spec.top_k, step_width);
        let layer_bytes = slots.checked_mul(spec.bytes_per_expert).ok_or_else(|| {
            MoeCacheError::InvalidConfig(format!("layer {idx}: burst working set overflow usize"))
        })?;
        sum = sum.checked_add(layer_bytes).ok_or_else(|| {
            MoeCacheError::InvalidConfig("burst working set overflow usize".to_string())
        })?;
    }
    Ok(sum)
}

/// Compute the empirical hotset mass-knee per-layer slot counts `S_{l,hotset}`
/// satisfying:
/// `sum_l(v_l * b_l * M_l(S_l) / BW_NVMe) <= (B_trunk + sum_l(v_l * k_l * b_l)) / BW_UMA`
/// where `M_l(S_l) = sum_{r = S_l + 1}^{E_l} pi_{l,(r)}`.
///
/// Allocates slots greedily in descending order of marginal NVMe time reduction
/// per UMA byte (`g_l(S_l) = v_l * pi_{l,(S_l + 1)}`). Returns `None` when
/// bandwidth inputs are non-positive/non-finite or when `profile` lacks a valid
/// full-length v2 `sorted_mass` vector for every layer in `layer_specs`.
pub fn hotset_mass_knee_slots(
    layer_specs: &[LayerExpertSpec],
    knee: HotsetKneeInputs<'_>,
) -> Option<Vec<usize>> {
    validate_layer_specs(layer_specs).ok()?;
    if !knee.uma_bandwidth_bytes_per_sec.is_finite()
        || knee.uma_bandwidth_bytes_per_sec <= 0.0
        || !knee.nvme_bandwidth_bytes_per_sec.is_finite()
        || knee.nvme_bandwidth_bytes_per_sec <= 0.0
    {
        return None;
    }

    let num_layers = layer_specs.len();
    let mut layer_masses: Vec<Option<&[f32]>> = vec![None; num_layers];
    for lh in &knee.profile.layers {
        if lh.layer >= num_layers || layer_masses[lh.layer].is_some() {
            continue;
        }
        let spec = &layer_specs[lh.layer];
        if !lh.sorted_mass.is_empty()
            && is_valid_sorted_mass(&lh.sorted_mass, spec.num_experts, Some(spec.top_k))
        {
            layer_masses[lh.layer] = Some(lh.sorted_mass.as_slice());
        }
    }

    // Require valid empirical mass distributions on all MoE layers before
    // overriding the coupon-collector prior.
    let masses: Vec<&[f32]> = layer_masses.into_iter().collect::<Option<Vec<_>>>()?;

    let mut suffix_masses: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
    for mass in &masses {
        let mut suffix = vec![0.0f64; mass.len() + 1];
        for i in (0..mass.len()).rev() {
            suffix[i] = suffix[i + 1] + f64::from(mass[i]);
        }
        suffix_masses.push(suffix);
    }

    let mut slots: Vec<usize> = layer_specs.iter().map(|s| s.top_k).collect();
    let mut active_routed_bytes = 0.0f64;
    let mut nvme_miss_bytes = 0.0f64;
    let mut heap = BinaryHeap::with_capacity(num_layers);

    for (l, spec) in layer_specs.iter().enumerate() {
        let visit_f = spec.visit_weight as f64;
        let b_f = spec.bytes_per_expert as f64;
        active_routed_bytes += visit_f * (spec.top_k as f64) * b_f;
        nvme_miss_bytes += visit_f * b_f * suffix_masses[l][slots[l]];
        if slots[l] < spec.num_experts {
            let gain = visit_f * f64::from(masses[l][slots[l]]);
            if gain > 0.0 {
                heap.push(MarginalGainEntry {
                    gain,
                    visit_weight: spec.visit_weight,
                    layer: l,
                });
            }
        }
    }

    let uma_compute_time =
        (knee.trunk_bytes as f64 + active_routed_bytes) / knee.uma_bandwidth_bytes_per_sec;
    let nvme_miss_time_budget_bytes = uma_compute_time * knee.nvme_bandwidth_bytes_per_sec;

    while nvme_miss_bytes > nvme_miss_time_budget_bytes {
        let Some(entry) = heap.pop() else {
            break;
        };
        let l = entry.layer;
        let spec = &layer_specs[l];
        let old_tail = suffix_masses[l][slots[l]];
        slots[l] += 1;
        let new_tail = suffix_masses[l][slots[l]];
        let delta_mass = (old_tail - new_tail).max(0.0);
        nvme_miss_bytes = (nvme_miss_bytes
            - (spec.visit_weight as f64) * (spec.bytes_per_expert as f64) * delta_mass)
            .max(0.0);

        if slots[l] < spec.num_experts {
            let next_gain = (spec.visit_weight as f64) * f64::from(masses[l][slots[l]]);
            if next_gain > 0.0 {
                heap.push(MarginalGainEntry {
                    gain: next_gain,
                    visit_weight: spec.visit_weight,
                    layer: l,
                });
            }
        }
    }

    Some(slots)
}

/// Compute `B_moe_sustain`, preferring the empirical hotset mass knee when
/// `hotset_knee` supplies a valid v2 [`ExpertHotsetProfile`] and falling back
/// to the coupon-collector working set [`moe_burst_working_set_bytes`].
pub fn moe_sustain_working_set_bytes(
    layer_specs: &[LayerExpertSpec],
    shared_staging_bytes: usize,
    step_width: usize,
    hotset_knee: Option<HotsetKneeInputs<'_>>,
) -> Result<usize, MoeCacheError> {
    let _ = validate_layer_specs(layer_specs)?;
    if let Some(knee) = hotset_knee {
        if let Some(slots) = hotset_mass_knee_slots(layer_specs, knee) {
            let mut sum = shared_staging_bytes;
            for (idx, (&s, spec)) in slots.iter().zip(layer_specs.iter()).enumerate() {
                let layer_bytes = s.checked_mul(spec.bytes_per_expert).ok_or_else(|| {
                    MoeCacheError::InvalidConfig(format!(
                        "layer {idx}: hotset knee working set overflow usize"
                    ))
                })?;
                sum = sum.checked_add(layer_bytes).ok_or_else(|| {
                    MoeCacheError::InvalidConfig(
                        "hotset knee working set overflow usize".to_string(),
                    )
                })?;
            }
            return Ok(sum);
        }
    }
    moe_burst_working_set_bytes(layer_specs, shared_staging_bytes, step_width)
}

/// Compute Phase-2 post-context elastic `Auto` expert pool + staging target bytes.
///
/// Respects both `B_anon_ceil` (60% UMA compressor ceiling) and `B_safe`, and
/// applies the multi-model co-residency cap when `co_resident_models >= 2`:
/// - `N_eff <= 1`: `min(B_headroom, B_routed + B_stage)`
/// - `N_eff >= 2`: `min(B_routed + B_stage, max(B_moe_min, min(B_safe, B_anon_ceil) / N_eff - B_non_moe_total)).min(B_headroom)`
///
/// Returns `None` when `B_headroom < B_moe_min`.
pub fn post_context_auto_pool_budget_bytes(
    safe_budget_bytes: usize,
    anon_ceil_bytes: usize,
    non_moe_total_bytes: usize,
    moe_min_bytes: usize,
    _moe_sustain_bytes: usize,
    routed_plus_staging_bytes: usize,
    co_resident_models: usize,
) -> Option<usize> {
    let ceiling = safe_budget_bytes.min(anon_ceil_bytes);
    if non_moe_total_bytes > ceiling {
        return None;
    }
    let headroom = ceiling - non_moe_total_bytes;
    if headroom < moe_min_bytes {
        return None;
    }
    let n_eff = co_resident_models.max(1);
    let target = if n_eff >= 2 {
        let per_model_share = (ceiling / n_eff).saturating_sub(non_moe_total_bytes);
        routed_plus_staging_bytes
            .min(per_model_share.max(moe_min_bytes))
            .min(headroom)
    } else {
        headroom.min(routed_plus_staging_bytes)
    };
    Some(target.max(moe_min_bytes))
}

/// Plan MoE expert residency under Context-First Default-Lazy policy.
///
/// - [`ExpertResidencyPolicy::ForceResident`] (`--no-expert-streaming`) always
///   returns [`ExpertResidencyMode::FullResident`], ignoring `auto_expert_pool_cap_bytes`
///   and `co_resident_models`.
/// - [`ExpertResidencyPolicy::CappedBytes`] plans [`ExpertResidencyMode::Streamed`]
///   capped to `min(cap, B_usable - fixed_non_expert_bytes)`, ignoring
///   `auto_expert_pool_cap_bytes` and `co_resident_models`.
/// - [`ExpertResidencyPolicy::Auto`] ALWAYS selects demand-paged
///   [`ExpertResidencyMode::Streamed`] (never eager `FullResident`), sizing the
///   pool elastically from post-context headroom under `min(B_safe, B_anon_ceil)`,
///   enforcing multi-model co-residency caps for `co_resident_models >= 2`, and
///   applying `auto_expert_pool_cap_bytes` when set. When headroom covers all
///   routed experts, every layer receives `slot_count == num_experts`
///   (Identity-Slot Mode for zero-copy in-place `FullResident` promotion).
pub fn plan_moe_residency_context_first(
    inputs: &ContextFirstResidencyInputs<'_>,
) -> Result<UmaResidencyPlan, MoeCacheError> {
    let totals = validate_layer_specs(&inputs.layer_specs)?;
    let usable_bytes = usable_uma_bytes(
        inputs.recommended_max_working_set_bytes,
        inputs.total_uma_bytes,
    );

    if matches!(inputs.policy, ExpertResidencyPolicy::ForceResident) {
        let full_expert_budget = usable_bytes.saturating_sub(inputs.fixed_non_expert_bytes);
        return Ok(UmaResidencyPlan {
            mode: ExpertResidencyMode::FullResident,
            layer_slots: inputs.layer_specs.iter().map(|s| s.num_experts).collect(),
            total_experts: totals.total_experts,
            expert_budget_bytes: full_expert_budget,
            shared_staging_bytes: 0,
            total_pool_bytes: totals.total_expert_bytes,
        });
    }

    let min_required = totals
        .min_expert_bytes
        .checked_add(inputs.shared_staging_bytes)
        .ok_or_else(|| {
            MoeCacheError::InvalidConfig("minimum staging + shared staging overflow".to_string())
        })?;
    let routed_plus_staging = totals
        .total_expert_bytes
        .saturating_add(inputs.shared_staging_bytes);

    let streamed_budget = match inputs.policy {
        ExpertResidencyPolicy::Auto => {
            let anon_ceil = anon_vm_ceiling_bytes(
                inputs.recommended_max_working_set_bytes,
                inputs.total_uma_bytes,
            );
            let safe_budget = inputs.safe_budget_bytes_override.unwrap_or_else(|| {
                safe_uma_budget_bytes(
                    inputs.recommended_max_working_set_bytes,
                    inputs.total_uma_bytes,
                    DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
                )
            });
            let mut ceiling = safe_budget.min(anon_ceil);
            if let Some(live) = inputs.live_genie_ceiling_bytes {
                ceiling = ceiling.min(live);
            }
            if inputs.fixed_non_expert_bytes > ceiling {
                return Err(MoeCacheError::InsufficientUma {
                    required_bytes: inputs.fixed_non_expert_bytes.saturating_add(min_required),
                    available_bytes: ceiling,
                });
            }
            let headroom = ceiling - inputs.fixed_non_expert_bytes;
            if min_required > headroom {
                return Err(MoeCacheError::InsufficientUma {
                    required_bytes: min_required,
                    available_bytes: headroom,
                });
            }
            let moe_sustain = if inputs.co_resident_models >= 2 {
                moe_sustain_working_set_bytes(
                    &inputs.layer_specs,
                    inputs.shared_staging_bytes,
                    inputs.burst_step_width.max(1),
                    inputs.hotset_knee,
                )?
            } else {
                min_required
            };
            let mut target = post_context_auto_pool_budget_bytes(
                safe_budget.min(ceiling),
                anon_ceil.min(ceiling),
                inputs.fixed_non_expert_bytes,
                min_required,
                moe_sustain,
                routed_plus_staging,
                inputs.co_resident_models,
            )
            .ok_or(MoeCacheError::InsufficientUma {
                required_bytes: min_required,
                available_bytes: headroom,
            })?;
            if let Some(cap) = inputs.auto_expert_pool_cap_bytes {
                target = target.min(cap).max(min_required);
            }
            target
        }
        ExpertResidencyPolicy::CappedBytes(cap) => {
            let mut max_wireable = usable_bytes;
            if let Some(live) = inputs.live_genie_ceiling_bytes {
                max_wireable = max_wireable.min(live);
            }
            if inputs.fixed_non_expert_bytes > max_wireable {
                return Err(MoeCacheError::InsufficientUma {
                    required_bytes: inputs.fixed_non_expert_bytes.saturating_add(min_required),
                    available_bytes: max_wireable,
                });
            }
            let wireable_headroom = max_wireable - inputs.fixed_non_expert_bytes;
            let budget = cap.min(wireable_headroom);
            if min_required > budget {
                return Err(MoeCacheError::InsufficientUma {
                    required_bytes: min_required,
                    available_bytes: budget,
                });
            }
            let static_headroom = usable_bytes.saturating_sub(inputs.fixed_non_expert_bytes);
            if inputs.live_genie_ceiling_bytes.is_some() && budget < cap.min(static_headroom) {
                const MIB: usize = 1024 * 1024;
                eprintln!(
                    "genie: warning: clamping expert cache pool from {} MiB to {} MiB to fit live wireable UMA headroom (live ceiling {} MiB, fixed non-expert {} MiB)",
                    cap.min(static_headroom) / MIB,
                    budget / MIB,
                    max_wireable / MIB,
                    inputs.fixed_non_expert_bytes / MIB,
                );
            }
            budget
        }
        ExpertResidencyPolicy::ForceResident => unreachable!("handled above"),
    };

    let pool_budget_bytes = streamed_budget - inputs.shared_staging_bytes;
    let layer_slots = distribute_layer_slots_with_hotset(
        &inputs.layer_specs,
        pool_budget_bytes,
        inputs.hotset_profile,
    );

    let mut total_pool_bytes = 0usize;
    let mut slot_count = 0usize;
    for (&slots, spec) in layer_slots.iter().zip(inputs.layer_specs.iter()) {
        let layer_pool = slots.checked_mul(spec.bytes_per_expert).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total pool bytes overflow usize".to_string())
        })?;
        total_pool_bytes = total_pool_bytes.checked_add(layer_pool).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total pool bytes overflow usize".to_string())
        })?;
        slot_count = slot_count.checked_add(slots).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total slot count overflow usize".to_string())
        })?;
    }

    Ok(UmaResidencyPlan {
        mode: ExpertResidencyMode::Streamed {
            resident_bytes: total_pool_bytes,
            total_expert_bytes: totals.total_expert_bytes,
            slot_count,
        },
        layer_slots,
        total_experts: totals.total_experts,
        expert_budget_bytes: pool_budget_bytes,
        shared_staging_bytes: inputs.shared_staging_bytes,
        total_pool_bytes,
    })
}

/// Plan MoE expert residency and per-layer slot budgets from UMA headroom.
///
/// Legacy backward-compatible entry point; new Context-First Default-Lazy
/// callers should prefer [`plan_moe_residency_context_first`].
///
/// Computes `usable_uma_bytes = min(recommended_max_working_set_bytes, 3/4 * total_uma_bytes)`.
/// - [`ExpertResidencyPolicy::ForceResident`] always returns [`ExpertResidencyMode::FullResident`].
/// - [`ExpertResidencyPolicy::Auto`] returns [`ExpertResidencyMode::FullResident`] when all
///   routed experts fit inside `usable_uma_bytes - fixed_non_expert_bytes`; otherwise switches
///   to [`ExpertResidencyMode::Streamed`] under a conservative `3/5` (60%) host-RAM ceiling.
/// - [`ExpertResidencyPolicy::CappedBytes`] plans [`ExpertResidencyMode::Streamed`] with
///   `total_pool_bytes + shared_staging_bytes <= min(cap, usable_uma_bytes - fixed_non_expert_bytes)`.
pub fn plan_moe_residency(inputs: &UmaResidencyInputs) -> Result<UmaResidencyPlan, MoeCacheError> {
    let totals = validate_layer_specs(&inputs.layer_specs)?;
    let total_experts = totals.total_experts;
    let total_expert_bytes = totals.total_expert_bytes;
    let min_expert_bytes = totals.min_expert_bytes;

    let three_quarter_uma = ((u128::from(inputs.total_uma_bytes) * 3) / 4) as u64;
    let usable_uma_u64 = inputs
        .recommended_max_working_set_bytes
        .min(three_quarter_uma);
    let usable_uma_bytes = usize::try_from(usable_uma_u64).unwrap_or(usize::MAX);

    let sixty_pct_uma_u64 = ((u128::from(inputs.total_uma_bytes) * 3) / 5) as u64;
    let sixty_pct_uma_bytes = usize::try_from(sixty_pct_uma_u64).unwrap_or(usize::MAX);

    let full_expert_budget = usable_uma_bytes.saturating_sub(inputs.fixed_non_expert_bytes);
    let select_full = match inputs.policy {
        ExpertResidencyPolicy::ForceResident => true,
        ExpertResidencyPolicy::Auto => {
            inputs.fixed_non_expert_bytes <= usable_uma_bytes
                && total_expert_bytes <= full_expert_budget
        }
        ExpertResidencyPolicy::CappedBytes(_) => false,
    };

    if select_full {
        return Ok(UmaResidencyPlan {
            mode: ExpertResidencyMode::FullResident,
            layer_slots: inputs.layer_specs.iter().map(|s| s.num_experts).collect(),
            total_experts,
            expert_budget_bytes: full_expert_budget,
            shared_staging_bytes: 0,
            total_pool_bytes: total_expert_bytes,
        });
    }

    let min_required = min_expert_bytes
        .checked_add(inputs.shared_staging_bytes)
        .ok_or_else(|| {
            MoeCacheError::InvalidConfig("minimum staging + shared staging overflow".to_string())
        })?;

    let streamed_budget = match inputs.policy {
        ExpertResidencyPolicy::Auto => {
            let ceiling = usable_uma_bytes.min(sixty_pct_uma_bytes);
            if inputs.fixed_non_expert_bytes > ceiling {
                return Err(MoeCacheError::InsufficientUma {
                    required_bytes: inputs.fixed_non_expert_bytes.saturating_add(min_required),
                    available_bytes: ceiling,
                });
            }
            ceiling - inputs.fixed_non_expert_bytes
        }
        ExpertResidencyPolicy::CappedBytes(cap) => {
            if inputs.fixed_non_expert_bytes > usable_uma_bytes {
                return Err(MoeCacheError::InsufficientUma {
                    required_bytes: inputs.fixed_non_expert_bytes.saturating_add(min_required),
                    available_bytes: usable_uma_bytes,
                });
            }
            let usable_headroom = usable_uma_bytes - inputs.fixed_non_expert_bytes;
            cap.min(usable_headroom)
        }
        ExpertResidencyPolicy::ForceResident => unreachable!("handled above"),
    };

    if min_required > streamed_budget {
        return Err(MoeCacheError::InsufficientUma {
            required_bytes: min_required,
            available_bytes: streamed_budget,
        });
    }

    let pool_budget_bytes = streamed_budget - inputs.shared_staging_bytes;
    let layer_slots = distribute_layer_slots(&inputs.layer_specs, pool_budget_bytes);

    let mut total_pool_bytes = 0usize;
    let mut slot_count = 0usize;
    for (&slots, spec) in layer_slots.iter().zip(inputs.layer_specs.iter()) {
        let layer_pool = slots.checked_mul(spec.bytes_per_expert).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total pool bytes overflow usize".to_string())
        })?;
        total_pool_bytes = total_pool_bytes.checked_add(layer_pool).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total pool bytes overflow usize".to_string())
        })?;
        slot_count = slot_count.checked_add(slots).ok_or_else(|| {
            MoeCacheError::InvalidConfig("total slot count overflow usize".to_string())
        })?;
    }

    Ok(UmaResidencyPlan {
        mode: ExpertResidencyMode::Streamed {
            resident_bytes: total_pool_bytes,
            total_expert_bytes,
            slot_count,
        },
        layer_slots,
        total_experts,
        expert_budget_bytes: pool_budget_bytes,
        shared_staging_bytes: inputs.shared_staging_bytes,
        total_pool_bytes,
    })
}

/// Max-heap entry ranking layers by marginal NVMe miss-byte savings per UMA byte
/// `g_l(S_l) = v_l * pi_{l,(S_l + 1)}`, tie-breaking in residency priority order
/// (descending `visit_weight`, ascending `layer`).
#[derive(Debug, Clone, Copy)]
struct MarginalGainEntry {
    gain: f64,
    visit_weight: usize,
    layer: usize,
}

impl PartialEq for MarginalGainEntry {
    fn eq(&self, other: &Self) -> bool {
        self.gain.to_bits() == other.gain.to_bits()
            && self.visit_weight == other.visit_weight
            && self.layer == other.layer
    }
}

impl Eq for MarginalGainEntry {}

impl PartialOrd for MarginalGainEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for MarginalGainEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| self.visit_weight.cmp(&other.visit_weight))
            .then_with(|| other.layer.cmp(&self.layer))
    }
}

/// Distribute per-layer slots via concave marginal-miss-bytes water-filling
/// using a `BinaryHeap` max-heap over `g_l(S_l) = v_l * pi_{l,(S_l + 1)}`
/// (`O(L + S_total log L)`).
///
/// Degrades identically to [`distribute_layer_slots`] when `hotset` is `None`
/// or contains no valid non-empty `sorted_mass` distributions (including all v1
/// hotset profiles). Any remaining budget after all positive-mass experts are
/// covered is distributed via visit-weighted proportional water-filling so
/// full-capacity budgets still reach `num_experts` (Identity-Slot Mode).
pub fn distribute_layer_slots_with_hotset(
    specs: &[LayerExpertSpec],
    pool_budget_bytes: usize,
    hotset: Option<&ExpertHotsetProfile>,
) -> Vec<usize> {
    let Some(profile) = hotset else {
        return distribute_layer_slots(specs, pool_budget_bytes);
    };
    let num_layers = specs.len();
    if num_layers == 0 {
        return Vec::new();
    }

    let mut layer_masses: Vec<Option<&[f32]>> = vec![None; num_layers];
    let mut any_valid_mass = false;
    for lh in &profile.layers {
        if lh.layer >= num_layers || layer_masses[lh.layer].is_some() {
            continue;
        }
        let spec = &specs[lh.layer];
        if !lh.sorted_mass.is_empty()
            && is_valid_sorted_mass(&lh.sorted_mass, spec.num_experts, Some(spec.top_k))
        {
            layer_masses[lh.layer] = Some(lh.sorted_mass.as_slice());
            any_valid_mass = true;
        }
    }

    if !any_valid_mass {
        return distribute_layer_slots(specs, pool_budget_bytes);
    }

    let mut slots: Vec<usize> = specs.iter().map(|s| s.top_k.min(s.num_experts)).collect();
    let min_bytes: usize = specs
        .iter()
        .zip(slots.iter())
        .map(|(s, &base)| base.saturating_mul(s.bytes_per_expert))
        .fold(0usize, usize::saturating_add);
    let mut remaining_bytes = pool_budget_bytes.saturating_sub(min_bytes);

    let marginal_prob = |layer: usize, next_slot_idx: usize| -> f64 {
        if let Some(mass) = layer_masses[layer] {
            f64::from(mass[next_slot_idx])
        } else {
            let spec = &specs[layer];
            (spec.top_k.min(spec.num_experts) as f64) / (spec.num_experts.max(1) as f64)
        }
    };

    let mut heap = BinaryHeap::with_capacity(num_layers);
    for (idx, spec) in specs.iter().enumerate() {
        if slots[idx] < spec.num_experts
            && spec.bytes_per_expert > 0
            && spec.visit_weight > 0
            && spec.bytes_per_expert <= remaining_bytes
        {
            let gain = (spec.visit_weight as f64) * marginal_prob(idx, slots[idx]);
            if gain > 0.0 {
                heap.push(MarginalGainEntry {
                    gain,
                    visit_weight: spec.visit_weight,
                    layer: idx,
                });
            }
        }
    }

    while let Some(entry) = heap.pop() {
        if entry.gain <= 0.0 {
            break;
        }
        let idx = entry.layer;
        let spec = &specs[idx];
        if slots[idx] >= spec.num_experts
            || spec.bytes_per_expert == 0
            || spec.bytes_per_expert > remaining_bytes
        {
            continue;
        }
        slots[idx] += 1;
        remaining_bytes -= spec.bytes_per_expert;
        if slots[idx] < spec.num_experts && spec.bytes_per_expert <= remaining_bytes {
            let next_gain = (spec.visit_weight as f64) * marginal_prob(idx, slots[idx]);
            if next_gain > 0.0 {
                heap.push(MarginalGainEntry {
                    gain: next_gain,
                    visit_weight: spec.visit_weight,
                    layer: idx,
                });
            }
        }
    }

    // Spend any leftover budget (e.g. when positive-mass experts are exhausted on
    // ample UMA) proportionally by visit weight so full-capacity pools saturate cleanly.
    distribute_remaining_slots_proportional(specs, &mut slots, remaining_bytes);
    slots
}

/// Water-filling visit-weighted slot distribution honoring
/// `top_k <= slots[l] <= num_experts` and tie-breaking in
/// [`LoopSchedule::expert_residency_order`] (descending `visit_weight`,
/// ascending layer index).
pub fn distribute_layer_slots(specs: &[LayerExpertSpec], pool_budget_bytes: usize) -> Vec<usize> {
    let mut slots: Vec<usize> = specs.iter().map(|s| s.top_k.min(s.num_experts)).collect();
    let min_bytes: usize = specs
        .iter()
        .zip(slots.iter())
        .map(|(s, &base)| base.saturating_mul(s.bytes_per_expert))
        .fold(0usize, usize::saturating_add);
    let remaining_bytes = pool_budget_bytes.saturating_sub(min_bytes);
    distribute_remaining_slots_proportional(specs, &mut slots, remaining_bytes);
    slots
}

fn distribute_remaining_slots_proportional(
    specs: &[LayerExpertSpec],
    slots: &mut [usize],
    mut remaining_bytes: usize,
) {
    let num_layers = specs.len();
    if num_layers == 0 || remaining_bytes == 0 {
        return;
    }

    // Priority order matches LoopSchedule::expert_residency_order():
    // descending visit_weight, then ascending physical layer index.
    let mut priority_order: Vec<usize> = (0..num_layers).collect();
    priority_order.sort_by(|&a, &b| {
        specs[b]
            .visit_weight
            .cmp(&specs[a].visit_weight)
            .then_with(|| a.cmp(&b))
    });

    // Proportional water-filling rounds so saturated layers spill surplus
    // cleanly to unsaturated layers.
    loop {
        let mut total_weight = 0u128;
        for (idx, spec) in specs.iter().enumerate() {
            let cap = spec.num_experts.saturating_sub(slots[idx]);
            if cap > 0
                && spec.bytes_per_expert > 0
                && spec.visit_weight > 0
                && spec.bytes_per_expert <= remaining_bytes
            {
                let w = (spec.visit_weight as u128)
                    .saturating_mul(cap as u128)
                    .saturating_mul(spec.bytes_per_expert as u128);
                total_weight = total_weight.saturating_add(w);
            }
        }
        if total_weight == 0 {
            break;
        }

        let round_budget = remaining_bytes as u128;
        let mut added_any = false;
        for &idx in &priority_order {
            let spec = &specs[idx];
            let cap = spec.num_experts.saturating_sub(slots[idx]);
            if cap == 0
                || spec.bytes_per_expert == 0
                || spec.visit_weight == 0
                || spec.bytes_per_expert > remaining_bytes
            {
                continue;
            }
            let layer_weight = (spec.visit_weight as u128)
                .saturating_mul(cap as u128)
                .saturating_mul(spec.bytes_per_expert as u128);
            let share_bytes = round_budget.saturating_mul(layer_weight) / total_weight;
            let max_affordable = remaining_bytes / spec.bytes_per_expert;
            let add = usize::try_from(share_bytes / (spec.bytes_per_expert as u128))
                .unwrap_or(usize::MAX)
                .min(cap)
                .min(max_affordable);
            if add > 0 {
                slots[idx] = slots[idx].saturating_add(add).min(spec.num_experts);
                remaining_bytes =
                    remaining_bytes.saturating_sub(add.saturating_mul(spec.bytes_per_expert));
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
    }

    // Deterministic remainder sweep in residency priority order.
    loop {
        let mut added_any = false;
        for &idx in &priority_order {
            let spec = &specs[idx];
            if slots[idx] < spec.num_experts
                && spec.bytes_per_expert > 0
                && spec.visit_weight > 0
                && spec.bytes_per_expert <= remaining_bytes
            {
                slots[idx] += 1;
                remaining_bytes -= spec.bytes_per_expert;
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
    }
}

/// One execution wave emitted by [`MoeLayerCache::plan_step_waves`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamedWavePlan {
    /// `(expert_id, dst_slot)` pairs to stream into GPU slots before running this wave.
    pub loads: Vec<(u32, u32)>,
    /// `(expert_id, slot_id)` pairs active during this wave, sorted by `expert_id`.
    pub active_pairs: Vec<(u32, u32)>,
    /// Monotonic GPU completion epoch pinned to every slot in `active_pairs`.
    pub wave_epoch: u64,
    /// `true` iff at least one load overwrites a slot pinned above `completed_epoch`.
    pub requires_fence_before_load: bool,
    /// Maximum victim `pin_epoch` the caller must fence before writing `loads` (`0` if none).
    pub wait_epoch: u64,
}

impl StreamedWavePlan {
    /// Remap logical `topk_ids` into slot indices for this wave (`SLOT_ABSENT`
    /// for out-of-wave experts), returning `(wave_slot_ids, wave_assign)`.
    pub fn remap_topk_ids(&self, topk_ids: &[u32], num_experts: usize) -> (Vec<u32>, usize) {
        let mut expert_to_slot = vec![SLOT_ABSENT; num_experts];
        for &(eid, slot) in &self.active_pairs {
            if let Some(entry) = expert_to_slot.get_mut(eid as usize) {
                *entry = slot;
            }
        }

        let mut wave_slot_ids = Vec::with_capacity(topk_ids.len());
        let mut wave_assign = 0usize;
        for &eid in topk_ids {
            let slot = expert_to_slot
                .get(eid as usize)
                .copied()
                .unwrap_or(SLOT_ABSENT);
            if slot != SLOT_ABSENT {
                wave_assign += 1;
            }
            wave_slot_ids.push(slot);
        }
        (wave_slot_ids, wave_assign)
    }
}

/// Scan-resistant residency tier for one slot (S3-FIFO / SLRU probation + protected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotTier {
    Probation,
    Protected,
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    tier: SlotTier,
    freq: u8,
    last_touch: u64,
}

impl Default for SlotMeta {
    fn default() -> Self {
        Self {
            tier: SlotTier::Probation,
            freq: 0,
            last_touch: 0,
        }
    }
}

/// Scan-resistant, epoch-pinned per-layer MoE expert slot cache.
///
/// Maintains a `slot_table` mapping logical `expert_id -> slot_id | SLOT_ABSENT`,
/// reverse `slot_to_expert`, per-slot GPU `pin_epoch`, and two-tier
/// Probation/Protected metadata so one-shot prefill scans never evict hot
/// decode experts.
#[derive(Debug, Clone)]
pub struct MoeLayerCache {
    num_experts: usize,
    slot_count: usize,
    identity_mode: bool,
    slot_table: Vec<u32>,
    slot_to_expert: Vec<Option<u32>>,
    pin_epoch: Vec<u64>,
    meta: Vec<SlotMeta>,
    resident_count: usize,
    protected_count: usize,
    protected_limit: usize,
    completed_epoch: u64,
    access_clock: u64,
    expert_scores: Vec<f32>,
    routed_tokens: u64,
    tokens_since_decay: u64,
    last_observed_top_k: usize,
}

impl MoeLayerCache {
    /// Construct an empty cache managing `slot_count` slots for `num_experts` experts.
    pub fn new(num_experts: usize, slot_count: usize) -> Result<Self, MoeCacheError> {
        if num_experts == 0 {
            return Err(MoeCacheError::InvalidConfig(
                "num_experts must be non-zero".to_string(),
            ));
        }
        if num_experts > u32::MAX as usize {
            return Err(MoeCacheError::InvalidConfig(format!(
                "num_experts ({num_experts}) exceeds u32::MAX sentinel limit"
            )));
        }
        if slot_count == 0 {
            return Err(MoeCacheError::InvalidConfig(
                "slot_count must be non-zero".to_string(),
            ));
        }
        if slot_count > num_experts {
            return Err(MoeCacheError::InvalidConfig(format!(
                "slot_count ({slot_count}) cannot exceed num_experts ({num_experts})"
            )));
        }

        // Reserve at least 25% (>= 1 slot when slot_count >= 2) for Probation so
        // prefill scans always have dedicated turnover space without evicting Protected.
        let protected_limit = if slot_count <= 1 {
            0
        } else {
            ((slot_count * 3) / 4).min(slot_count - 1)
        };
        let identity_mode = slot_count == num_experts;

        Ok(Self {
            num_experts,
            slot_count,
            identity_mode,
            slot_table: vec![SLOT_ABSENT; num_experts],
            slot_to_expert: vec![None; slot_count],
            pin_epoch: vec![0; slot_count],
            meta: vec![SlotMeta::default(); slot_count],
            resident_count: 0,
            protected_count: 0,
            protected_limit,
            completed_epoch: 0,
            access_clock: 0,
            expert_scores: vec![0.0; num_experts],
            routed_tokens: 0,
            tokens_since_decay: 0,
            last_observed_top_k: 0,
        })
    }

    /// Whether this layer cache operates in Identity-Slot Mode (`slot_count == num_experts`),
    /// enforcing `dst_slot == expert_id` and disabling eviction for zero-copy in-place
    /// `FullResident` promotion.
    pub fn is_identity_mode(&self) -> bool {
        self.identity_mode
    }

    /// Whether every logical expert in this layer is currently resident
    /// (`resident_count == num_experts`).
    pub fn is_fully_resident(&self) -> bool {
        self.resident_count == self.num_experts
    }

    /// Look up the resident slot of `expert_id`, if currently cached.
    pub fn slot_of(&self, expert_id: u32) -> Option<u32> {
        let slot = *self.slot_table.get(expert_id as usize)?;
        (slot != SLOT_ABSENT).then_some(slot)
    }

    /// Borrow the full `[num_experts]` logical-to-slot mapping (`SLOT_ABSENT` when absent).
    pub fn slot_table(&self) -> &[u32] {
        &self.slot_table
    }

    /// Total GPU slots managed by this layer cache.
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    /// Total logical routed experts in this layer.
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Number of currently occupied slots.
    pub fn resident_count(&self) -> usize {
        self.resident_count
    }

    /// Latest GPU completion epoch acknowledged via [`advance_completed_epoch`].
    pub fn completed_epoch(&self) -> u64 {
        self.completed_epoch
    }

    /// Whether `expert_id` is currently resident in the protected hot tier.
    pub fn is_protected(&self, expert_id: u32) -> bool {
        let Some(slot) = self.slot_of(expert_id) else {
            return false;
        };
        self.meta[slot as usize].tier == SlotTier::Protected
    }

    /// Pin `slot` to at least `epoch`.
    pub fn pin_slot(&mut self, slot: u32, epoch: u64) -> Result<(), MoeCacheError> {
        let idx = slot as usize;
        if idx >= self.slot_count {
            return Err(MoeCacheError::InvalidConfig(format!(
                "slot {slot} out of bounds for slot_count {}",
                self.slot_count
            )));
        }
        self.pin_epoch[idx] = self.pin_epoch[idx].max(epoch);
        Ok(())
    }

    /// Monotonically advance the GPU completion epoch, unpinning slots `<= completed_epoch`.
    pub fn advance_completed_epoch(&mut self, completed_epoch: u64) {
        self.completed_epoch = self.completed_epoch.max(completed_epoch);
    }

    /// Release all slot pins (used after GPU drain on error exit).
    pub fn release_all_pins(&mut self) {
        self.pin_epoch.fill(0);
    }

    /// Number of slots currently pinned above `completed_epoch`.
    pub fn pinned_slot_count(&self) -> usize {
        self.pin_epoch
            .iter()
            .filter(|&&ep| ep > self.completed_epoch)
            .count()
    }

    /// Total tokens routed through this layer cache.
    pub fn routed_tokens(&self) -> u64 {
        self.routed_tokens
    }

    /// Return up to `limit` expert IDs with strictly positive exponentially-decayed
    /// routing score, sorted descending by score then ascending by expert ID.
    pub fn ranked_hot_experts(&self, limit: usize) -> Vec<u32> {
        if limit == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<(u32, f32)> = self
            .expert_scores
            .iter()
            .enumerate()
            .filter_map(|(eid, &score)| {
                (score.is_finite() && score > 0.0).then_some((eid as u32, score))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(eid, _)| eid).collect()
    }

    /// Export a [`LayerHotset`] snapshot including full `num_experts`-length
    /// descending normalized per-token activation mass
    /// `pi_{l,(r)} = min(1.0, top_k * score / sum_scores)`.
    pub fn export_layer_hotset(&self, layer: usize, top_k: usize) -> LayerHotset {
        let hot_experts = self.ranked_hot_experts(self.slot_count);
        let sum_scores: f64 = self
            .expert_scores
            .iter()
            .filter(|s| s.is_finite() && **s > 0.0)
            .map(|&s| f64::from(s))
            .sum();

        let sorted_mass = if sum_scores > 0.0 && top_k > 0 {
            let k_f = top_k as f64;
            let mut mass: Vec<f32> = self
                .expert_scores
                .iter()
                .map(|&score| {
                    let s = if score.is_finite() && score > 0.0 {
                        f64::from(score)
                    } else {
                        0.0
                    };
                    ((k_f * s) / sum_scores).min(1.0) as f32
                })
                .collect();
            mass.sort_by(|a, b| b.total_cmp(a));
            mass
        } else {
            Vec::new()
        };

        LayerHotset {
            layer,
            hot_experts,
            sorted_mass,
        }
    }

    /// Seed `expert_id` into a free GPU slot strictly inside the `Probation` zone
    /// (`freq = 0`, unpinned) so prewarmed experts promote on their first real hit
    /// yet evict cleanly under domain shift without sticking in `Protected`.
    ///
    /// In Identity-Slot Mode (`slot_count == num_experts`), always binds
    /// `dst_slot = expert_id`.
    ///
    /// Returns `Ok(Some(slot))` when a free slot was claimed, `Ok(None)` when
    /// `expert_id` is already resident or no free slots remain, and
    /// `Err(MoeCacheError::InvalidConfig)` when `expert_id >= num_experts`.
    pub fn seed_probation(&mut self, expert_id: u32) -> Result<Option<u32>, MoeCacheError> {
        let eid = expert_id as usize;
        if eid >= self.num_experts {
            return Err(MoeCacheError::InvalidConfig(format!(
                "expert_id {expert_id} out of bounds for num_experts {}",
                self.num_experts
            )));
        }
        if self.slot_table[eid] != SLOT_ABSENT {
            return Ok(None);
        }
        let free_slot = if self.identity_mode {
            if self.slot_to_expert[eid].is_some() {
                return Ok(None);
            }
            eid
        } else {
            let Some(slot) = self.slot_to_expert.iter().position(Option::is_none) else {
                return Ok(None);
            };
            slot
        };

        self.slot_table[eid] = free_slot as u32;
        self.slot_to_expert[free_slot] = Some(expert_id);
        self.resident_count += 1;
        self.access_clock = self.access_clock.wrapping_add(1).max(1);
        self.meta[free_slot] = SlotMeta {
            tier: SlotTier::Probation,
            freq: 0,
            last_touch: self.access_clock,
        };
        self.pin_epoch[free_slot] = 0;
        Ok(Some(free_slot as u32))
    }

    /// Claim up to `limit` free or unpinned `Probation` (`freq == 0`,
    /// `pin_epoch <= completed_epoch`) slots for speculative `L -> L+1` NVMe
    /// lookahead prefetch.
    ///
    /// Never evicts `Protected` slots, `freq > 0` slots, or slots pinned above
    /// `completed_epoch`. Installs claimed experts with `tier = Probation`,
    /// `freq = 0`, `last_touch = 0`, `pin_epoch = 0` so unused false-positive
    /// predictions are reclaimed first while true hits refresh `last_touch` in
    /// `touch_hit`. Enforces `dst_slot = expert_id` in Identity-Slot Mode.
    pub fn claim_lookahead_probation(
        &mut self,
        expert_ids: &[u32],
        limit: usize,
    ) -> LookaheadClaim {
        if limit == 0 || expert_ids.is_empty() || self.is_fully_resident() {
            return LookaheadClaim::default();
        }

        let mut loads = Vec::with_capacity(limit.min(expert_ids.len()));
        let mut claimed_slots = vec![false; self.slot_count];
        let mut seen_eids = Vec::with_capacity(limit.min(expert_ids.len()));

        for &eid in expert_ids {
            if loads.len() >= limit {
                break;
            }
            let eid_usize = eid as usize;
            if eid_usize >= self.num_experts || self.slot_table[eid_usize] != SLOT_ABSENT {
                continue;
            }
            if seen_eids.contains(&eid) {
                continue;
            }

            let target_slot = if self.identity_mode {
                if self.slot_to_expert[eid_usize].is_some()
                    || self.pin_epoch[eid_usize] > self.completed_epoch
                    || claimed_slots[eid_usize]
                {
                    continue;
                }
                Some(eid_usize)
            } else {
                let mut best: Option<(u8, u64, usize)> = None;
                for (s, &already_claimed) in claimed_slots.iter().enumerate() {
                    if already_claimed || self.pin_epoch[s] > self.completed_epoch {
                        continue;
                    }
                    let key = if self.slot_to_expert[s].is_none() {
                        (0u8, 0u64, s)
                    } else if self.meta[s].tier == SlotTier::Probation && self.meta[s].freq == 0 {
                        (1u8, self.meta[s].last_touch, s)
                    } else {
                        continue;
                    };
                    if best.is_none_or(|cur| key < cur) {
                        best = Some(key);
                    }
                }
                best.map(|(_, _, s)| s)
            };

            let Some(slot) = target_slot else {
                if !self.identity_mode {
                    break;
                }
                continue;
            };

            if let Some(old_eid) = self.slot_to_expert[slot] {
                self.slot_table[old_eid as usize] = SLOT_ABSENT;
                self.resident_count -= 1;
            }

            claimed_slots[slot] = true;
            seen_eids.push(eid);
            self.slot_table[eid_usize] = slot as u32;
            self.slot_to_expert[slot] = Some(eid);
            self.resident_count += 1;
            self.meta[slot] = SlotMeta {
                tier: SlotTier::Probation,
                freq: 0,
                last_touch: 0,
            };
            self.pin_epoch[slot] = 0;
            loads.push((eid, slot as u32));
        }

        LookaheadClaim { loads }
    }

    /// Roll back unverified loads (e.g. after an `MTLIOCommandQueue` or `Pread`
    /// `IoError`) by marking every listed `expert_id` absent and vacating its
    /// slot cleanly so unverified weights are never treated as resident.
    ///
    /// Returns the number of resident slots vacated.
    pub fn rollback_unverified_loads(&mut self, expert_ids: &[u32]) -> usize {
        let mut rolled_back = 0usize;
        for &eid in expert_ids {
            let Some(&slot) = self.slot_table.get(eid as usize) else {
                continue;
            };
            if slot == SLOT_ABSENT {
                continue;
            }
            let slot_idx = slot as usize;
            if self.slot_to_expert.get(slot_idx).copied().flatten() == Some(eid) {
                self.vacate_slot(slot_idx);
                rolled_back += 1;
            }
        }
        rolled_back
    }

    /// Roll back unverified `(expert_id, dst_slot)` pairs (such as
    /// `StreamedWavePlan::loads` or `LookaheadClaim::loads`) when a DMA batch
    /// fails, vacating only slots still bound to those exact unverified experts.
    ///
    /// Returns the number of resident slots vacated.
    pub fn rollback_unverified_pairs(&mut self, loads: &[(u32, u32)]) -> usize {
        let mut rolled_back = 0usize;
        for &(eid, slot) in loads {
            let slot_idx = slot as usize;
            if self.slot_to_expert.get(slot_idx).copied().flatten() == Some(eid) {
                self.vacate_slot(slot_idx);
                rolled_back += 1;
            }
        }
        rolled_back
    }

    fn vacate_slot(&mut self, slot: usize) {
        if let Some(old_eid) = self.slot_to_expert[slot].take() {
            self.slot_table[old_eid as usize] = SLOT_ABSENT;
            self.resident_count -= 1;
            if self.meta[slot].tier == SlotTier::Protected {
                self.protected_count -= 1;
            }
        }
        self.meta[slot] = SlotMeta::default();
        self.pin_epoch[slot] = 0;
    }

    /// Plan execution waves for `topk_ids` starting at `next_epoch`.
    pub fn plan_step_waves(
        &mut self,
        topk_ids: &[u32],
        next_epoch: u64,
    ) -> Result<Vec<StreamedWavePlan>, MoeCacheError> {
        self.plan_step_waves_with_tokens(topk_ids, 1, next_epoch, false)
    }

    /// Plan execution waves for `topk_ids` starting at `next_epoch`, with an
    /// explicit prefill-scan hint (`is_prefill_scan = true` keeps hits in
    /// probation so scans never pollute the protected decode tier).
    pub fn plan_step_waves_with_scan(
        &mut self,
        topk_ids: &[u32],
        next_epoch: u64,
        is_prefill_scan: bool,
    ) -> Result<Vec<StreamedWavePlan>, MoeCacheError> {
        self.plan_step_waves_with_tokens(topk_ids, 1, next_epoch, is_prefill_scan)
    }

    /// Plan execution waves for `topk_ids` covering `num_tokens` active rows
    /// starting at `next_epoch`, accumulating exponentially-decayed online
    /// routing scores for every selected expert occurrence.
    pub fn plan_step_waves_with_tokens(
        &mut self,
        topk_ids: &[u32],
        num_tokens: usize,
        next_epoch: u64,
        is_prefill_scan: bool,
    ) -> Result<Vec<StreamedWavePlan>, MoeCacheError> {
        let phase = if is_prefill_scan {
            StepPhase::IntermediatePrefillScan
        } else {
            StepPhase::DecodeOrVerify
        };
        if num_tokens > 0 && !topk_ids.len().is_multiple_of(num_tokens) {
            return Err(MoeCacheError::InvalidConfig(format!(
                "topk_ids length ({}) must be a multiple of num_tokens ({num_tokens})",
                topk_ids.len()
            )));
        }
        let inferred_top_k = if num_tokens > 0 && topk_ids.len() >= num_tokens {
            (topk_ids.len() / num_tokens).clamp(1, self.num_experts)
        } else {
            topk_ids.len().clamp(1, self.num_experts)
        };
        self.plan_step_waves_with_phase(topk_ids, num_tokens, inferred_top_k, next_epoch, phase)
    }

    /// Plan execution waves for `topk_ids` covering `num_tokens` rows with
    /// explicit `top_k` and [`StepPhase`].
    ///
    /// - [`StepPhase::DecodeOrVerify`]: promotes hits into `Protected` when
    ///   unique experts fit in `slot_count`.
    /// - [`StepPhase::IntermediatePrefillScan`]: scan-resistant (`is_scan = true`),
    ///   never evicts `Protected` decode slots.
    /// - [`StepPhase::FinalPrefillChunk`]: scan-resistant (`is_scan = true`),
    ///   computes `W_tail = min(num_tokens, max(1, floor(U_prob / top_k)))`,
    ///   protects and refreshes `last_touch` on Wave-0 hits used inside `W_tail`,
    ///   and sorts misses ascending by `(used_in_last_W_tail_rows, chunk_occurrence_count, last_token_pos)`
    ///   so prompt-tail + highest-frequency experts land in the final sub-wave
    ///   and remain resident in `Probation` for Decode Token 1.
    /// - In Identity-Slot Mode (`slot_count == num_experts`), enforces
    ///   `dst_slot = expert_id`, forbids eviction, and triggers single-wave tail
    ///   completion appending all remaining unpopulated experts into `loads`
    ///   once `num_experts - (resident_count + wave_misses) <= top_k`.
    pub fn plan_step_waves_with_phase(
        &mut self,
        topk_ids: &[u32],
        num_tokens: usize,
        top_k: usize,
        next_epoch: u64,
        phase: StepPhase,
    ) -> Result<Vec<StreamedWavePlan>, MoeCacheError> {
        if next_epoch == 0 {
            return Err(MoeCacheError::InvalidConfig(
                "next_epoch must be greater than zero".to_string(),
            ));
        }
        if next_epoch <= self.completed_epoch {
            return Err(MoeCacheError::InvalidConfig(format!(
                "next_epoch ({next_epoch}) must exceed completed_epoch ({})",
                self.completed_epoch
            )));
        }
        if top_k == 0 || top_k > self.num_experts {
            return Err(MoeCacheError::InvalidConfig(format!(
                "top_k ({top_k}) must be in 1..={}",
                self.num_experts
            )));
        }

        // Validate every expert ID up front so errors never partially mutate state.
        let mut unique_experts = Vec::with_capacity(topk_ids.len());
        for &eid in topk_ids {
            if (eid as usize) >= self.num_experts {
                return Err(MoeCacheError::InvalidConfig(format!(
                    "expert_id {eid} out of bounds for num_experts {}",
                    self.num_experts
                )));
            }
            unique_experts.push(eid);
        }
        if unique_experts.is_empty() {
            return Ok(Vec::new());
        }
        self.record_routing_observation(topk_ids, num_tokens, top_k);
        unique_experts.sort_unstable();
        unique_experts.dedup();

        let is_prefill_scan = matches!(
            phase,
            StepPhase::IntermediatePrefillScan | StepPhase::FinalPrefillChunk
        );
        let is_scan = is_prefill_scan || unique_experts.len() > self.slot_count;

        let mut hits: Vec<(u32, u32)> = Vec::new();
        let mut misses: Vec<u32> = Vec::new();
        for &eid in &unique_experts {
            if let Some(slot) = self.slot_of(eid) {
                hits.push((eid, slot));
            } else {
                misses.push(eid);
            }
        }

        // Compute FinalPrefillChunk per-expert tail/frequency ordering metadata
        // without copying `topk_ids`.
        let mut final_chunk_tail_hit_mask: Option<Vec<bool>> = None;
        let mut final_chunk_tail_hit_slots: Vec<(usize, usize, usize)> = Vec::new();
        if matches!(phase, StepPhase::FinalPrefillChunk) {
            let effective_tokens = if num_tokens > 0 {
                num_tokens
            } else {
                (topk_ids.len() / top_k).max(1)
            };
            let u_prob = self.slot_count.saturating_sub(self.protected_count);
            let w_tail = effective_tokens.min((u_prob / top_k).max(1));
            let tail_start_row = effective_tokens.saturating_sub(w_tail);

            let mut used_in_tail = vec![false; self.num_experts];
            let mut occurrence_count = vec![0usize; self.num_experts];
            let mut last_token_pos = vec![0usize; self.num_experts];
            let max_row = effective_tokens.saturating_sub(1);

            for (pos, &eid) in topk_ids.iter().enumerate() {
                let idx = eid as usize;
                let row = (pos / top_k).min(max_row);
                if row >= tail_start_row {
                    used_in_tail[idx] = true;
                }
                occurrence_count[idx] += 1;
                if row > last_token_pos[idx] {
                    last_token_pos[idx] = row;
                }
            }

            // Sort misses ascending by (used_in_last_W_tail_rows, chunk_occurrence_count, last_token_pos, eid)
            // so prompt-tail and highest-frequency experts land in the final sub-wave.
            misses.sort_unstable_by_key(|&eid| {
                let idx = eid as usize;
                (
                    used_in_tail[idx],
                    occurrence_count[idx],
                    last_token_pos[idx],
                    eid,
                )
            });

            if !hits.is_empty() {
                let mut mask = vec![false; self.slot_count];
                for &(eid, slot) in &hits {
                    let idx = eid as usize;
                    if used_in_tail[idx] {
                        mask[slot as usize] = true;
                        final_chunk_tail_hit_slots.push((
                            occurrence_count[idx],
                            last_token_pos[idx],
                            slot as usize,
                        ));
                    }
                }
                // Order tail hits ascending by (occurrence_count, last_token_pos)
                // so refreshing them leaves the hottest/latest tail hits with the
                // newest `last_touch` timestamps.
                final_chunk_tail_hit_slots.sort_unstable();
                final_chunk_tail_hit_mask = Some(mask);
            }
        }

        // Mark all Wave 0 hit slots so promotions within the same step never
        // demote a sibling hit from the same step.
        let mut hit_slot_mask = vec![false; self.slot_count];
        for &(_, slot) in &hits {
            hit_slot_mask[slot as usize] = true;
        }

        // Update hotness and pin all Wave-0 hits at `next_epoch` once before
        // branching on `misses.is_empty()`.
        if !hits.is_empty() {
            if let Some(ref tail_mask) = final_chunk_tail_hit_mask {
                for &(_, slot) in &hits {
                    if !tail_mask[slot as usize] {
                        self.touch_hit(slot as usize, is_scan, &hit_slot_mask);
                    }
                    self.pin_epoch[slot as usize] = self.pin_epoch[slot as usize].max(next_epoch);
                }
                for &(_, _, slot) in &final_chunk_tail_hit_slots {
                    self.touch_hit(slot, is_scan, &hit_slot_mask);
                }
            } else {
                for &(_, slot) in &hits {
                    self.touch_hit(slot as usize, is_scan, &hit_slot_mask);
                    self.pin_epoch[slot as usize] = self.pin_epoch[slot as usize].max(next_epoch);
                }
            }
        }

        // Fast 100%-hit path: pin hits at next_epoch, update hotness, return 1 wave.
        // In Identity-Slot Mode (`slot_count == num_experts`), once a layer has faulted
        // at least half its experts (or has `<= top_k` absent experts remaining), drain
        // up to `top_k` absent experts per 100%-hit step asynchronously alongside Wave 0.
        // This preserves demand-paged lazy memory savings on narrow 1-turn prompts
        // (`< 50%` touched) while guaranteeing finite `O(E / top_k)` convergence to
        // in-place `FullResident` promotion instead of stalling on the Zipf rare-expert
        // tail (`remaining > top_k`).
        if misses.is_empty() {
            let mut loads = Vec::new();
            let mut requires_fence_before_load = false;
            let mut wait_epoch = 0u64;
            let remaining = self.num_experts.saturating_sub(self.resident_count);
            if self.identity_mode
                && remaining > 0
                && (remaining <= top_k || self.resident_count.saturating_mul(2) >= self.num_experts)
            {
                let take = remaining.min(top_k);
                loads.reserve(take);
                for tail_eid in 0..self.num_experts {
                    if self.slot_table[tail_eid] == SLOT_ABSENT {
                        let old_pin = self.pin_epoch[tail_eid];
                        if old_pin > self.completed_epoch {
                            requires_fence_before_load = true;
                            wait_epoch = wait_epoch.max(old_pin);
                        }
                        self.install_expert(tail_eid, tail_eid as u32, 0);
                        loads.push((tail_eid as u32, tail_eid as u32));
                        if loads.len() >= take {
                            break;
                        }
                    }
                }
            }
            return Ok(vec![StreamedWavePlan {
                loads,
                active_pairs: hits,
                wave_epoch: next_epoch,
                requires_fence_before_load,
                wait_epoch,
            }]);
        }

        let mut waves = Vec::new();
        let mut wave_epoch = next_epoch;
        let step_base_epoch = next_epoch;
        let mut effective_completed_epoch = self.completed_epoch;

        // Wave 0: execute all resident hits first so NVMe miss loads can overlap.
        if !hits.is_empty() {
            waves.push(StreamedWavePlan {
                loads: Vec::new(),
                active_pairs: hits,
                wave_epoch,
                requires_fence_before_load: false,
                wait_epoch: 0,
            });
            wave_epoch = wave_epoch.checked_add(1).ok_or_else(|| {
                MoeCacheError::InvalidConfig("wave_epoch overflowed u64".to_string())
            })?;
        }

        if self.identity_mode {
            // Identity-Slot Mode: every miss binds `dst_slot = expert_id`,
            // eviction is disabled, and all misses execute in one single wave.
            let remaining_after_misses = self
                .num_experts
                .saturating_sub(self.resident_count.saturating_add(misses.len()));
            let trigger_tail_completion =
                remaining_after_misses > 0 && remaining_after_misses <= top_k;

            let mut loads = Vec::with_capacity(
                misses.len()
                    + if trigger_tail_completion {
                        remaining_after_misses
                    } else {
                        0
                    },
            );
            let mut active_pairs = Vec::with_capacity(misses.len());
            let mut requires_fence_before_load = false;
            let mut wait_epoch = 0u64;

            for &eid in &misses {
                let slot = eid as usize;
                let old_pin = self.pin_epoch[slot];
                if old_pin > effective_completed_epoch {
                    requires_fence_before_load = true;
                    wait_epoch = wait_epoch.max(old_pin);
                }
                self.install_expert(slot, eid, wave_epoch);
                let pair = (eid, eid);
                loads.push(pair);
                active_pairs.push(pair);
            }

            if trigger_tail_completion {
                for tail_eid in 0..self.num_experts {
                    if self.slot_table[tail_eid] == SLOT_ABSENT {
                        let old_pin = self.pin_epoch[tail_eid];
                        if old_pin > effective_completed_epoch {
                            requires_fence_before_load = true;
                            wait_epoch = wait_epoch.max(old_pin);
                        }
                        self.install_expert(tail_eid, tail_eid as u32, 0);
                        loads.push((tail_eid as u32, tail_eid as u32));
                    }
                }
            }

            active_pairs.sort_unstable_by_key(|&(eid, _)| eid);
            waves.push(StreamedWavePlan {
                loads,
                active_pairs,
                wave_epoch,
                requires_fence_before_load,
                wait_epoch,
            });
            return Ok(waves);
        }

        let mut remaining_misses = misses.as_slice();
        while !remaining_misses.is_empty() {
            let wave_capacity = self.choose_miss_wave_capacity(
                is_scan,
                effective_completed_epoch,
                step_base_epoch,
                final_chunk_tail_hit_mask.as_deref(),
            );
            let take = remaining_misses.len().min(wave_capacity).max(1);
            let chunk = &remaining_misses[..take];

            let mut locked = vec![false; self.slot_count];
            let mut loads = Vec::with_capacity(take);
            let mut active_pairs = Vec::with_capacity(take);
            let mut requires_fence_before_load = false;
            let mut wait_epoch = 0u64;

            for &eid in chunk {
                let victim = self.select_victim_slot(
                    &locked,
                    effective_completed_epoch,
                    step_base_epoch,
                    is_scan,
                    final_chunk_tail_hit_mask.as_deref(),
                );
                locked[victim] = true;
                if let Some(ref mut tail_mask) = final_chunk_tail_hit_mask {
                    tail_mask[victim] = false;
                }

                let old_pin = self.pin_epoch[victim];
                if old_pin > effective_completed_epoch {
                    requires_fence_before_load = true;
                    wait_epoch = wait_epoch.max(old_pin);
                }

                self.install_expert(victim, eid, wave_epoch);
                let pair = (eid, victim as u32);
                loads.push(pair);
                active_pairs.push(pair);
            }

            if requires_fence_before_load {
                effective_completed_epoch = effective_completed_epoch.max(wait_epoch);
            }

            active_pairs.sort_unstable_by_key(|&(eid, _)| eid);
            waves.push(StreamedWavePlan {
                loads,
                active_pairs,
                wave_epoch,
                requires_fence_before_load,
                wait_epoch,
            });

            remaining_misses = &remaining_misses[take..];
            if !remaining_misses.is_empty() {
                wave_epoch = wave_epoch.checked_add(1).ok_or_else(|| {
                    MoeCacheError::InvalidConfig("wave_epoch overflowed u64".to_string())
                })?;
            }
        }

        // Refresh `last_touch` on surviving Wave-0 hits used inside `W_tail` so
        // they stay fresh alongside the final tail miss sub-wave for Token 1.
        if let Some(ref tail_mask) = final_chunk_tail_hit_mask {
            for &(_, _, slot) in &final_chunk_tail_hit_slots {
                if tail_mask[slot] && self.slot_to_expert[slot].is_some() {
                    self.access_clock = self.access_clock.wrapping_add(1).max(1);
                    self.meta[slot].last_touch = self.access_clock;
                }
            }
        }

        Ok(waves)
    }

    fn touch_hit(&mut self, slot: usize, is_scan: bool, current_hit_mask: &[bool]) {
        self.access_clock = self.access_clock.wrapping_add(1).max(1);
        self.meta[slot].last_touch = self.access_clock;

        if is_scan {
            // Prefill scans never promote Probation entries into Protected,
            // preserving hot decode experts without degrading Protected freq.
            return;
        }

        self.meta[slot].freq = self.meta[slot].freq.saturating_add(1).min(MAX_SLOT_FREQ);
        if self.meta[slot].tier == SlotTier::Probation && self.protected_limit > 0 {
            if self.protected_count < self.protected_limit {
                self.meta[slot].tier = SlotTier::Protected;
                self.protected_count += 1;
            } else if let Some(demote_slot) = self.find_protected_demote_victim(current_hit_mask) {
                self.meta[demote_slot].tier = SlotTier::Probation;
                self.meta[demote_slot].freq = 0;
                self.meta[slot].tier = SlotTier::Protected;
            }
        }
    }

    fn find_protected_demote_victim(&self, exclude_mask: &[bool]) -> Option<usize> {
        let mut best: Option<(u8, u64, usize)> = None;
        for (s, &excluded) in exclude_mask.iter().enumerate().take(self.slot_count) {
            if excluded
                || self.slot_to_expert[s].is_none()
                || self.meta[s].tier != SlotTier::Protected
            {
                continue;
            }
            let key = (self.meta[s].freq, self.meta[s].last_touch, s);
            if best.is_none_or(|cur| key < cur) {
                best = Some(key);
            }
        }
        best.map(|(_, _, s)| s)
    }

    fn is_non_protected(&self, slot: usize) -> bool {
        self.slot_to_expert[slot].is_none() || self.meta[slot].tier == SlotTier::Probation
    }

    fn choose_miss_wave_capacity(
        &self,
        is_scan: bool,
        effective_completed_epoch: u64,
        step_base_epoch: u64,
        tail_hit_mask: Option<&[bool]>,
    ) -> usize {
        let mut unpinned_total = 0usize;
        let mut unpinned_non_protected = 0usize;
        let mut unpinned_non_tail_non_protected = 0usize;
        let mut total_non_protected = 0usize;
        let mut total_non_tail_non_protected = 0usize;
        let mut older_pinned = 0usize;

        for s in 0..self.slot_count {
            let unpinned = self.pin_epoch[s] <= effective_completed_epoch;
            let non_prot = self.is_non_protected(s);
            let is_tail_hit = tail_hit_mask.is_some_and(|m| m[s]);
            if unpinned {
                unpinned_total += 1;
                if non_prot {
                    unpinned_non_protected += 1;
                    if !is_tail_hit {
                        unpinned_non_tail_non_protected += 1;
                    }
                }
            } else if self.pin_epoch[s] < step_base_epoch {
                older_pinned += 1;
            }
            if non_prot {
                total_non_protected += 1;
                if !is_tail_hit {
                    total_non_tail_non_protected += 1;
                }
            }
        }

        if is_scan {
            if unpinned_non_tail_non_protected > 0 {
                unpinned_non_tail_non_protected
            } else if total_non_tail_non_protected > 0 {
                total_non_tail_non_protected
            } else if unpinned_non_protected > 0 {
                unpinned_non_protected
            } else if total_non_protected > 0 {
                total_non_protected
            } else if unpinned_total > 0 {
                unpinned_total
            } else {
                self.slot_count
            }
        } else if unpinned_total > 0 {
            unpinned_total
        } else if older_pinned > 0 {
            older_pinned
        } else {
            self.slot_count
        }
    }

    /// Select the lowest-priority unlocked slot for eviction.
    ///
    /// Priority classes (ascending preference to evict):
    /// - In scan mode (`is_scan == true`):
    ///   0. Empty unpinned slot.
    ///   1. Unpinned Probation slot (lowest `freq`, oldest `last_touch`).
    ///   2. Pinned Probation slot (lowest `pin_epoch`, `freq`, `last_touch`) —
    ///      fencing the previous scan wave rather than evicting hot Protected experts.
    ///   3. Unpinned Protected slot (only if no Probation slots remain).
    ///   4. Pinned Protected slot (only if all slots are Protected and pinned).
    /// - In normal decode (`is_scan == false`):
    ///   0. Empty unpinned slot.
    ///   1. Unpinned Probation slot (lowest `freq`, oldest `last_touch`).
    ///   2. Unpinned Protected slot (lowest `freq`, oldest `last_touch`).
    ///   3. Pinned slot (requires GPU fence before load): earlier-step pins
    ///      (`< step_base_epoch`) strictly before current-step Wave 0 hits,
    ///      and Probation before Protected within each pin group.
    fn select_victim_slot(
        &self,
        locked: &[bool],
        effective_completed_epoch: u64,
        step_base_epoch: u64,
        is_scan: bool,
        tail_hit_mask: Option<&[bool]>,
    ) -> usize {
        let mut best_slot = 0usize;
        let mut best_key: Option<(u8, u8, u64, u8, u64, usize)> = None;

        for (s, &is_locked) in locked.iter().enumerate() {
            if is_locked {
                continue;
            }
            let is_empty = self.slot_to_expert[s].is_none();
            let pin = self.pin_epoch[s];
            let unpinned = pin <= effective_completed_epoch;
            let meta = self.meta[s];
            let is_protected_rank: u8 = u8::from(!is_empty && meta.tier == SlotTier::Protected);
            let is_tail_hit_rank: u8 = u8::from(!is_empty && tail_hit_mask.is_some_and(|m| m[s]));

            let key = if is_empty && unpinned {
                (0u8, 0u8, 0u64, 0u8, 0u64, s)
            } else if unpinned && is_protected_rank == 0 && is_tail_hit_rank == 0 {
                (1u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
            } else if is_scan {
                if is_protected_rank == 0 {
                    if is_tail_hit_rank == 0 {
                        // Pinned non-tail Probation beats any tail hit or Protected
                        // slot during a scan so hot decode experts and FinalPrefillChunk
                        // tail hits are not evicted by earlier scan waves.
                        (2u8, 0u8, pin, meta.freq, meta.last_touch, s)
                    } else if unpinned {
                        (3u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
                    } else {
                        (4u8, 0u8, pin, meta.freq, meta.last_touch, s)
                    }
                } else if unpinned {
                    (5u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
                } else {
                    (6u8, 0u8, pin, meta.freq, meta.last_touch, s)
                }
            } else if unpinned && is_protected_rank == 0 {
                (1u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
            } else if unpinned {
                (2u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
            } else {
                // Decode/looped mode prefers older-step pins before Wave 0 hits,
                // and Probation before Protected within the same pin group.
                let same_step_rank: u8 = u8::from(pin >= step_base_epoch);
                let sub_rank = (same_step_rank << 1) | is_protected_rank;
                (3u8, sub_rank, pin, meta.freq, meta.last_touch, s)
            };

            if best_key.is_none_or(|cur| key < cur) {
                best_key = Some(key);
                best_slot = s;
            }
        }

        best_slot
    }

    fn record_routing_observation(&mut self, topk_ids: &[u32], num_tokens: usize, top_k: usize) {
        if top_k > 0 {
            self.last_observed_top_k = top_k;
        }
        for &eid in topk_ids {
            self.expert_scores[eid as usize] += 1.0;
        }
        let tokens = num_tokens.max(1) as u64;
        self.routed_tokens = self.routed_tokens.saturating_add(tokens);
        self.tokens_since_decay = self.tokens_since_decay.saturating_add(tokens);
        while self.tokens_since_decay >= HOTSET_DECAY_INTERVAL_TOKENS {
            self.tokens_since_decay -= HOTSET_DECAY_INTERVAL_TOKENS;
            for score in &mut self.expert_scores {
                *score *= 0.5;
                if *score < 1.0e-6 {
                    *score = 0.0;
                }
            }
        }
    }

    fn install_expert(&mut self, slot: usize, expert_id: u32, wave_epoch: u64) {
        if let Some(old_eid) = self.slot_to_expert[slot] {
            self.slot_table[old_eid as usize] = SLOT_ABSENT;
            self.resident_count -= 1;
            if self.meta[slot].tier == SlotTier::Protected {
                self.protected_count -= 1;
            }
        }

        self.slot_table[expert_id as usize] = slot as u32;
        self.slot_to_expert[slot] = Some(expert_id);
        self.resident_count += 1;
        self.access_clock = self.access_clock.wrapping_add(1).max(1);
        self.meta[slot] = SlotMeta {
            tier: SlotTier::Probation,
            freq: 0,
            last_touch: self.access_clock,
        };
        self.pin_epoch[slot] = wave_epoch;
    }
}

/// Validate a non-empty per-layer descending `sorted_mass` vector against
/// `expected_num_experts` and an optional `expected_top_k`.
fn is_valid_sorted_mass(
    sorted_mass: &[f32],
    expected_num_experts: usize,
    expected_top_k: Option<usize>,
) -> bool {
    if sorted_mass.len() != expected_num_experts || expected_num_experts == 0 {
        return false;
    }
    if let Some(0) = expected_top_k {
        return false;
    }
    let mut prev = f32::INFINITY;
    let mut sum = 0.0f64;
    for &val in sorted_mass {
        if !val.is_finite() || val < 0.0 || val > MAX_SORTED_MASS_PROB || val > prev {
            return false;
        }
        prev = val;
        sum += f64::from(val);
    }
    let max_sum = match expected_top_k {
        Some(k) => (k as f64) + MAX_SORTED_MASS_SUM_SLACK,
        None => (expected_num_experts as f64) + MAX_SORTED_MASS_SUM_SLACK,
    };
    sum <= max_sum
}

/// Ranked hot routed-expert IDs and optional normalized activation mass for one
/// streamed MoE layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerHotset {
    /// Zero-based streamed MoE layer index.
    pub layer: usize,
    /// Expert IDs ordered from hottest to coldest.
    pub hot_experts: Vec<u32>,
    /// Full `num_experts`-length descending normalized per-token activation
    /// probabilities `pi_{l,(r)} = min(1.0, top_k * score / sum_scores)`.
    /// Empty for v1 JSON profiles or layers with zero observed routing mass.
    #[serde(default)]
    pub sorted_mass: Vec<f32>,
}

/// Persisted streamed-MoE hot-expert profile used to prewarm probation slots at
/// startup and drive concave marginal-miss-bytes slot distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertHotsetProfile {
    /// Schema version ([`EXPERT_HOTSET_VERSION`]).
    pub version: u32,
    /// Checkpoint weight digest binding this profile to one exact weights set.
    pub weights_digest: String,
    /// Number of streamed MoE layers expected by the model.
    pub num_layers: usize,
    /// Number of routed experts per MoE layer.
    pub num_experts: usize,
    /// Per-layer ranked hot expert lists and optional `sorted_mass`.
    pub layers: Vec<LayerHotset>,
}

impl ExpertHotsetProfile {
    /// Snapshot ranked hot experts and `sorted_mass` from every streamed layer
    /// cache (capped at each layer's resident slot count for `hot_experts`),
    /// using each cache's most recently observed `top_k`.
    pub fn from_caches(weights_digest: impl Into<String>, caches: &[MoeLayerCache]) -> Self {
        let num_layers = caches.len();
        let num_experts = caches.first().map_or(0, MoeLayerCache::num_experts);
        let layers = caches
            .iter()
            .enumerate()
            .map(|(layer, cache)| cache.export_layer_hotset(layer, cache.last_observed_top_k))
            .collect();
        Self {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: weights_digest.into(),
            num_layers,
            num_experts,
            layers,
        }
    }

    /// Snapshot ranked hot experts and normalized `sorted_mass` from every
    /// streamed layer cache using explicit per-layer `top_k` values.
    pub fn from_caches_with_top_k(
        weights_digest: impl Into<String>,
        caches: &[MoeLayerCache],
        top_k_per_layer: &[usize],
    ) -> Self {
        let num_layers = caches.len();
        let num_experts = caches.first().map_or(0, MoeLayerCache::num_experts);
        let layers = caches
            .iter()
            .enumerate()
            .map(|(layer, cache)| {
                let k = top_k_per_layer
                    .get(layer)
                    .copied()
                    .unwrap_or(cache.last_observed_top_k);
                cache.export_layer_hotset(layer, k)
            })
            .collect();
        Self {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: weights_digest.into(),
            num_layers,
            num_experts,
            layers,
        }
    }

    /// Atomically serialize this profile to `path` via a sibling temporary file
    /// and `rename`, creating parent directories if needed and cleaning up the
    /// temporary file on error.
    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let encoded = serde_json::to_vec_pretty(self)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;

        let seq = HOTSET_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(EXPERT_HOTSET_FILENAME);
        let tmp_name = format!("{file_name}.tmp.{}.{seq}", std::process::id());
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };

        let write_result = (|| -> std::io::Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp_path, path)?;
            Ok(())
        })();

        if write_result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        write_result
    }

    /// Load and validate a persisted hotset profile fail-open (accepting v1 and
    /// v2 schema versions).
    ///
    /// Returns `None` on missing/unreadable files, oversized (`> 64 MiB`) or
    /// malformed JSON, unsupported schema version, digest/geometry mismatch,
    /// duplicate layer indices, out-of-range expert IDs, or invalid/unsorted
    /// `sorted_mass`. Deduplicates `hot_experts` per layer while preserving rank order.
    pub fn load_validated(
        path: &Path,
        expected_weights_digest: &str,
        expected_num_layers: usize,
        expected_num_experts: usize,
    ) -> Option<Self> {
        Self::load_validated_inner(
            path,
            expected_weights_digest,
            expected_num_layers,
            expected_num_experts,
            None,
        )
    }

    /// Load and validate a persisted hotset profile fail-open, additionally
    /// enforcing `sum(sorted_mass) <= expected_top_k + 1e-2` when `sorted_mass`
    /// is non-empty.
    pub fn load_validated_with_top_k(
        path: &Path,
        expected_weights_digest: &str,
        expected_num_layers: usize,
        expected_num_experts: usize,
        expected_top_k: usize,
    ) -> Option<Self> {
        Self::load_validated_inner(
            path,
            expected_weights_digest,
            expected_num_layers,
            expected_num_experts,
            Some(expected_top_k),
        )
    }

    fn load_validated_inner(
        path: &Path,
        expected_weights_digest: &str,
        expected_num_layers: usize,
        expected_num_experts: usize,
        expected_top_k: Option<usize>,
    ) -> Option<Self> {
        if expected_num_layers == 0 || expected_num_experts == 0 {
            return None;
        }
        if let Some(0) = expected_top_k {
            return None;
        }
        let file = std::fs::File::open(path).ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.len() > MAX_HOTSET_FILE_BYTES {
            return None;
        }
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(
            &mut std::io::Read::take(file, MAX_HOTSET_FILE_BYTES + 1),
            &mut bytes,
        )
        .ok()?;
        if bytes.len() as u64 > MAX_HOTSET_FILE_BYTES {
            return None;
        }
        let mut profile: Self = serde_json::from_slice(&bytes).ok()?;
        if !(MIN_EXPERT_HOTSET_VERSION..=EXPERT_HOTSET_VERSION).contains(&profile.version)
            || profile.weights_digest != expected_weights_digest
            || profile.num_layers != expected_num_layers
            || profile.num_experts != expected_num_experts
            || profile.layers.len() > expected_num_layers
        {
            return None;
        }

        let mut seen_layers = vec![false; expected_num_layers];
        let mut seen_experts = vec![false; expected_num_experts];
        for layer_hotset in &mut profile.layers {
            if layer_hotset.layer >= expected_num_layers || seen_layers[layer_hotset.layer] {
                return None;
            }
            seen_layers[layer_hotset.layer] = true;

            if !layer_hotset.sorted_mass.is_empty()
                && !is_valid_sorted_mass(
                    &layer_hotset.sorted_mass,
                    expected_num_experts,
                    expected_top_k,
                )
            {
                return None;
            }

            let mut deduped = Vec::with_capacity(layer_hotset.hot_experts.len());
            for &eid in &layer_hotset.hot_experts {
                let idx = eid as usize;
                if idx >= expected_num_experts {
                    return None;
                }
                if !seen_experts[idx] {
                    seen_experts[idx] = true;
                    deduped.push(eid);
                }
            }
            for &eid in &deduped {
                seen_experts[eid as usize] = false;
            }
            layer_hotset.hot_experts = deduped;
        }

        Some(profile)
    }
}

/// Periodic and shutdown persistence tracker for streamed MoE `expert-hotset.json`.
///
/// Enforces [`MIN_EXPERT_HOTSET_TOKENS`] and [`EXPERT_HOTSET_SAVE_INTERVAL`] so
/// serving backends avoid redundant disk writes while still flushing updated
/// hot-expert rankings cleanly on shutdown.
#[derive(Debug)]
pub struct ExpertHotsetTracker {
    path: PathBuf,
    weights_digest: String,
    last_saved_tokens: u64,
    last_saved_at: Option<Instant>,
}

impl ExpertHotsetTracker {
    /// Create a tracker writing atomic snapshots to `path` bound to `weights_digest`.
    pub fn new(path: impl Into<PathBuf>, weights_digest: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            weights_digest: weights_digest.into(),
            last_saved_tokens: 0,
            last_saved_at: None,
        }
    }

    /// Destination path for `expert-hotset.json`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Weight digest bound to persisted profiles.
    pub fn weights_digest(&self) -> &str {
        &self.weights_digest
    }

    /// Routed token count recorded at the most recent successful save.
    pub fn last_saved_tokens(&self) -> u64 {
        self.last_saved_tokens
    }

    /// Persist a new hotset snapshot when the token threshold and save interval
    /// (or `force_shutdown`) allow it.
    ///
    /// Returns `Ok(true)` when a profile was written, `Ok(false)` when skipped,
    /// or `Err` if atomic persistence failed (advancing `last_saved_at` to avoid
    /// tight retry loops on persistent I/O errors).
    pub fn maybe_save<F>(
        &mut self,
        routed_tokens: u64,
        force_shutdown: bool,
        export_fn: F,
    ) -> std::io::Result<bool>
    where
        F: FnOnce(&str, u64) -> Option<ExpertHotsetProfile>,
    {
        let should_save = if force_shutdown {
            routed_tokens >= MIN_EXPERT_HOTSET_TOKENS && routed_tokens > self.last_saved_tokens
        } else {
            routed_tokens.saturating_sub(self.last_saved_tokens) >= MIN_EXPERT_HOTSET_TOKENS
                && self
                    .last_saved_at
                    .is_none_or(|t| t.elapsed() >= EXPERT_HOTSET_SAVE_INTERVAL)
        };
        if !should_save {
            return Ok(false);
        }
        let Some(profile) = export_fn(&self.weights_digest, MIN_EXPERT_HOTSET_TOKENS) else {
            return Ok(false);
        };
        match profile.save_atomic(&self.path) {
            Ok(()) => {
                self.last_saved_tokens = routed_tokens;
                self.last_saved_at = Some(Instant::now());
                Ok(true)
            }
            Err(err) => {
                self.last_saved_at = Some(Instant::now());
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;
    const GIB_U64: u64 = 1024 * 1024 * 1024;

    fn uniform_specs(
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        bytes_per_expert: usize,
    ) -> Vec<LayerExpertSpec> {
        vec![
            LayerExpertSpec {
                num_experts,
                top_k,
                bytes_per_expert,
                visit_weight: 1,
            };
            num_layers
        ]
    }

    fn assert_cache_invariants(cache: &MoeLayerCache) {
        let mut occupied = 0usize;
        let mut protected = 0usize;
        for (slot, maybe_eid) in cache.slot_to_expert.iter().enumerate() {
            if let Some(eid) = *maybe_eid {
                occupied += 1;
                if cache.identity_mode {
                    assert_eq!(
                        eid as usize, slot,
                        "identity_mode must enforce dst_slot == expert_id"
                    );
                }
                assert_eq!(cache.slot_table[eid as usize], slot as u32);
                if cache.meta[slot].tier == SlotTier::Protected {
                    protected += 1;
                }
            }
        }
        assert_eq!(occupied, cache.resident_count);
        assert_eq!(protected, cache.protected_count);
        assert!(protected <= cache.protected_limit);

        let mut table_entries = 0usize;
        for (eid, &slot) in cache.slot_table.iter().enumerate() {
            if slot != SLOT_ABSENT {
                table_entries += 1;
                assert_eq!(cache.slot_to_expert[slot as usize], Some(eid as u32));
            }
        }
        assert_eq!(table_entries, occupied);
    }

    #[test]
    fn residency_full_resident_and_force_resident() {
        // 64 GiB Mac, 48 GiB working set, 12 GiB experts + 4 GiB non-expert -> FullResident.
        let inputs = UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: 24 * MIB,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB),
            policy: ExpertResidencyPolicy::Auto,
        };
        let plan = plan_moe_residency(&inputs).expect("fits in UMA");
        assert_eq!(plan.mode, ExpertResidencyMode::FullResident);
        assert!(!plan.is_streamed());
        assert_eq!(plan.layer_slots, vec![128; 24]);
        assert_eq!(plan.shared_staging_bytes, 0);
        assert_eq!(plan.total_pool_bytes, 24 * 128 * 4 * MIB);
        assert_eq!(plan.expert_budget_bytes, 44 * GIB);

        // ForceResident keeps FullResident even when experts exceed UMA.
        let forced = UmaResidencyInputs {
            recommended_max_working_set_bytes: 12 * GIB_U64,
            total_uma_bytes: 16 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: 24 * MIB,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB), // 12 GiB > 8 GiB headroom
            policy: ExpertResidencyPolicy::ForceResident,
        };
        let forced_plan = plan_moe_residency(&forced).expect("ForceResident bypasses cap");
        assert_eq!(forced_plan.mode, ExpertResidencyMode::FullResident);
        assert_eq!(forced_plan.layer_slots, vec![128; 24]);
        assert_eq!(forced_plan.shared_staging_bytes, 0);

        // usable_uma_bytes = min(recommended, 3/4 * total_uma) boundary check:
        // total=64 GiB -> 3/4=48 GiB, recommended=20 GiB -> usable=20 GiB.
        // fixed=10 GiB -> full budget=10 GiB < 12 GiB experts -> must switch to Streamed.
        let rec_bound = UmaResidencyInputs {
            recommended_max_working_set_bytes: 20 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 10 * GIB,
            shared_staging_bytes: 24 * MIB,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB),
            policy: ExpertResidencyPolicy::Auto,
        };
        let rec_plan = plan_moe_residency(&rec_bound).expect("streams cleanly");
        assert!(rec_plan.is_streamed());
        assert!(rec_plan.total_streamed_bytes() <= 10 * GIB);
    }

    #[test]
    fn residency_streamed_respects_60pct_ceiling_and_shared_staging() {
        // 16 GiB Mac -> usable = 12 GiB, 60% ceiling = 9.6 GiB.
        // fixed = 3 GiB, shared_staging = 32 MiB, experts = 12 GiB -> Streamed.
        let total_uma_u64 = 16 * GIB_U64;
        let sixty_pct = ((u128::from(total_uma_u64) * 3) / 5) as usize;
        let inputs = UmaResidencyInputs {
            recommended_max_working_set_bytes: 12 * GIB_U64,
            total_uma_bytes: total_uma_u64,
            fixed_non_expert_bytes: 3 * GIB,
            shared_staging_bytes: 32 * MIB,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB),
            policy: ExpertResidencyPolicy::Auto,
        };
        let plan = plan_moe_residency(&inputs).expect("16 GiB streams 12 GiB model");
        let total_expected_slots: usize = plan.layer_slots.iter().sum();
        assert_eq!(plan.shared_staging_bytes, 32 * MIB);
        assert_eq!(plan.expert_budget_bytes, sixty_pct - 3 * GIB - 32 * MIB);
        assert!(plan.total_pool_bytes <= plan.expert_budget_bytes);
        assert!(inputs.fixed_non_expert_bytes + plan.total_streamed_bytes() <= sixty_pct);
        assert_eq!(
            plan.mode,
            ExpertResidencyMode::Streamed {
                resident_bytes: plan.total_pool_bytes,
                total_expert_bytes: 24 * 128 * 4 * MIB,
                slot_count: total_expected_slots,
            }
        );
        for &slots in &plan.layer_slots {
            assert!((8..=128).contains(&slots));
        }
    }

    #[test]
    fn residency_capped_bytes_and_uma_clamping() {
        let cap = 2 * GIB;
        let staging = 24 * MIB;
        let inputs = UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: staging,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB),
            policy: ExpertResidencyPolicy::CappedBytes(cap),
        };
        let plan = plan_moe_residency(&inputs).expect("2 GiB cap fits min staging");
        assert!(plan.is_streamed());
        assert_eq!(plan.shared_staging_bytes, staging);
        assert!(
            plan.total_pool_bytes + plan.shared_staging_bytes <= cap,
            "pool ({}) + staging ({}) must stay <= cap ({})",
            plan.total_pool_bytes,
            plan.shared_staging_bytes,
            cap
        );
        // Should utilize budget tightly (within 1 expert of cap - staging).
        assert!(cap - staging - plan.total_pool_bytes < 4 * MIB);

        // Huge synthetic cap must still clamp to usable_uma_bytes - fixed_non_expert_bytes.
        let clamped_inputs = UmaResidencyInputs {
            recommended_max_working_set_bytes: 12 * GIB_U64,
            total_uma_bytes: 16 * GIB_U64,
            fixed_non_expert_bytes: 6 * GIB,
            shared_staging_bytes: staging,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB), // 12 GiB > 6 GiB usable headroom
            policy: ExpertResidencyPolicy::CappedBytes(100 * GIB),
        };
        let clamped = plan_moe_residency(&clamped_inputs).expect("clamps to usable UMA");
        assert!(clamped.is_streamed());
        assert!(clamped.total_pool_bytes + clamped.shared_staging_bytes <= 6 * GIB);
    }

    #[test]
    fn residency_insufficient_uma_fails_fast_and_invalid_config_rejected() {
        // Min expert staging = 24 * 8 * 4 MiB = 768 MiB; + 32 MiB staging = 800 MiB.
        // Cap = 700 MiB -> InsufficientUma.
        let too_small_cap = UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: 32 * MIB,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB),
            policy: ExpertResidencyPolicy::CappedBytes(700 * MIB),
        };
        match plan_moe_residency(&too_small_cap) {
            Err(MoeCacheError::InsufficientUma {
                required_bytes,
                available_bytes,
            }) => {
                assert_eq!(required_bytes, 768 * MIB + 32 * MIB);
                assert_eq!(available_bytes, 700 * MIB);
            }
            other => panic!("expected InsufficientUma, got {other:?}"),
        }

        // Fixed non-expert reservations alone exceed 60% UMA ceiling.
        let huge_fixed = UmaResidencyInputs {
            recommended_max_working_set_bytes: 12 * GIB_U64,
            total_uma_bytes: 16 * GIB_U64,
            fixed_non_expert_bytes: 11 * GIB,
            shared_staging_bytes: 24 * MIB,
            layer_specs: uniform_specs(24, 128, 8, 4 * MIB),
            policy: ExpertResidencyPolicy::Auto,
        };
        assert!(matches!(
            plan_moe_residency(&huge_fixed),
            Err(MoeCacheError::InsufficientUma {
                required_bytes,
                available_bytes,
            }) if required_bytes > available_bytes
        ));

        // Invalid configs rejected cleanly.
        let empty = UmaResidencyInputs {
            layer_specs: Vec::new(),
            ..too_small_cap.clone()
        };
        assert!(matches!(
            plan_moe_residency(&empty),
            Err(MoeCacheError::InvalidConfig(_))
        ));

        let bad_topk = UmaResidencyInputs {
            layer_specs: vec![LayerExpertSpec {
                num_experts: 8,
                top_k: 9,
                bytes_per_expert: MIB,
                visit_weight: 1,
            }],
            ..too_small_cap.clone()
        };
        assert!(matches!(
            plan_moe_residency(&bad_topk),
            Err(MoeCacheError::InvalidConfig(_))
        ));

        let zero_weight = UmaResidencyInputs {
            layer_specs: vec![LayerExpertSpec {
                num_experts: 8,
                top_k: 2,
                bytes_per_expert: MIB,
                visit_weight: 0,
            }],
            ..too_small_cap
        };
        assert!(matches!(
            plan_moe_residency(&zero_weight),
            Err(MoeCacheError::InvalidConfig(_))
        ));
    }

    #[test]
    fn residency_visit_weighted_matches_loop_schedule_and_supports_512_experts() {
        let sched = LoopSchedule::new(24, 6, 18, 3).expect("24->48 schedule");
        let weights = visit_weights_from_schedule(&sched);
        assert_eq!(weights.len(), 24);
        for (layer, &w) in weights.iter().enumerate() {
            assert_eq!(w, sched.layer_visit_count(layer).unwrap());
        }

        let specs: Vec<LayerExpertSpec> = weights
            .iter()
            .map(|&visit_weight| LayerExpertSpec {
                num_experts: 128,
                top_k: 8,
                bytes_per_expert: 4 * MIB,
                visit_weight,
            })
            .collect();

        // Moderate cap (6 GiB): core layers must get strictly higher slot ratio than prelude/coda.
        let plan = plan_moe_residency(&UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: 0,
            layer_specs: specs.clone(),
            policy: ExpertResidencyPolicy::CappedBytes(6 * GIB),
        })
        .expect("6 GiB visit-weighted plan");
        assert_eq!(plan.total_pool_bytes, 6 * GIB);
        let core_slots = plan.layer_slots[6];
        let prelude_slots = plan.layer_slots[0];
        let coda_slots = plan.layer_slots[23];
        assert!(
            core_slots > prelude_slots && core_slots > coda_slots,
            "core ({core_slots}) must exceed prelude ({prelude_slots}) and coda ({coda_slots})"
        );
        // Exact 3:1 extra slot ratio above top_k=8 -> core=92, non-core=36.
        assert_eq!(core_slots, 92);
        assert_eq!(prelude_slots, 36);
        assert_eq!(coda_slots, 36);

        // Tiny extra budget (min 768 MiB + 6 extra experts = 792 MiB): remainder slots follow
        // LoopSchedule::expert_residency_order() (first 6 core layers 6..12 get +1).
        let order = sched.expert_residency_order().unwrap();
        let tiny = plan_moe_residency(&UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: 0,
            layer_specs: specs.clone(),
            policy: ExpertResidencyPolicy::CappedBytes(768 * MIB + 6 * 4 * MIB),
        })
        .expect("tiny remainder plan");
        for &layer in &order[..6] {
            assert_eq!(tiny.layer_slots[layer], 9);
        }
        for &layer in &order[6..] {
            assert_eq!(tiny.layer_slots[layer], 8);
        }

        // High cap (10 GiB): core layers saturate at 128 and overflow flows to prelude/coda.
        let high = plan_moe_residency(&UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 4 * GIB,
            shared_staging_bytes: 0,
            layer_specs: specs,
            policy: ExpertResidencyPolicy::CappedBytes(10 * GIB),
        })
        .expect("10 GiB saturated-core plan");
        assert_eq!(high.total_pool_bytes, 10 * GIB);
        for &slots in &high.layer_slots[6..18] {
            assert_eq!(slots, 128);
        }
        for l in (0..6).chain(18..24) {
            assert!(high.layer_slots[l] >= 85 && high.layer_slots[l] <= 86);
        }

        // Large-E shape (Hy4-flash: 41 layers x 512 experts x 3.8 MiB on 64 GiB UMA, no 256 cap).
        let hy4_specs = uniform_specs(41, 512, 8, 3_984_588); // ~3.80 MiB/expert -> ~78 GiB total
        let hy4_plan = plan_moe_residency(&UmaResidencyInputs {
            recommended_max_working_set_bytes: 48 * GIB_U64,
            total_uma_bytes: 64 * GIB_U64,
            fixed_non_expert_bytes: 10 * GIB,
            shared_staging_bytes: 0,
            layer_specs: hy4_specs,
            policy: ExpertResidencyPolicy::Auto,
        })
        .expect("E=512 model plans cleanly without 256 cap");
        assert!(hy4_plan.is_streamed());
        assert_eq!(hy4_plan.layer_slots.len(), 41);
        for &s in &hy4_plan.layer_slots {
            assert!(s > 100 && s < 512);
        }
        let sixty_pct = ((u128::from(64 * GIB_U64) * 3) / 5) as usize;
        assert!(10 * GIB + hy4_plan.total_streamed_bytes() <= sixty_pct);
    }

    #[test]
    fn cache_cold_warm_hit_miss_overlap_and_remap_512() {
        // Test E=512 with 16 slots to confirm zero 256-expert cap in MoeLayerCache.
        let mut cache = MoeLayerCache::new(512, 16).expect("valid E=512 cache");
        assert_eq!(cache.num_experts(), 512);
        assert_eq!(cache.slot_count(), 16);
        assert_eq!(cache.resident_count(), 0);
        assert_eq!(cache.slot_table().len(), 512);
        assert!(cache.slot_table().iter().all(|&s| s == SLOT_ABSENT));

        // 0-hit cold step with duplicates and expert IDs > 256.
        let cold_ids = [511u32, 300, 10, 300, 511, 42, 400, 10];
        let waves = cache.plan_step_waves(&cold_ids, 1).expect("cold step");
        assert_eq!(waves.len(), 1);
        assert!(!waves[0].requires_fence_before_load);
        assert_eq!(waves[0].wait_epoch, 0);
        assert_eq!(waves[0].wave_epoch, 1);
        // Sorted unique experts: [10, 42, 300, 400, 511].
        let loaded_ids: Vec<u32> = waves[0].loads.iter().map(|&(e, _)| e).collect();
        assert_eq!(loaded_ids, vec![10, 42, 300, 400, 511]);
        assert_eq!(waves[0].active_pairs, waves[0].loads);
        assert_eq!(cache.resident_count(), 5);
        assert_eq!(cache.pinned_slot_count(), 5);
        assert_cache_invariants(&cache);

        let (remapped, assign_count) = waves[0].remap_topk_ids(&cold_ids, 512);
        assert_eq!(assign_count, cold_ids.len());
        assert_eq!(remapped.len(), cold_ids.len());
        for (&eid, &slot) in cold_ids.iter().zip(remapped.iter()) {
            assert_eq!(Some(slot), cache.slot_of(eid));
        }

        // 100%-hit warm step: fast path with 0 loads and 0 fences.
        cache.advance_completed_epoch(1);
        assert_eq!(cache.pinned_slot_count(), 0);
        let warm_waves = cache.plan_step_waves(&[511, 10, 42], 2).expect("warm step");
        assert_eq!(warm_waves.len(), 1);
        assert!(warm_waves[0].loads.is_empty());
        assert!(!warm_waves[0].requires_fence_before_load);
        assert_eq!(warm_waves[0].wave_epoch, 2);
        assert_eq!(warm_waves[0].active_pairs.len(), 3);
        assert_cache_invariants(&cache);

        // Hit + Miss overlap step (3 hits + 4 misses while Wave 0 is still pinned at epoch 3):
        // Wave 0 runs 3 hits; Wave 1 loads 4 misses into free slots with ZERO fence!
        cache.advance_completed_epoch(2);
        let mixed_ids = [10u32, 42, 200, 201, 202, 203, 511];
        let mixed_waves = cache.plan_step_waves(&mixed_ids, 3).expect("mixed step");
        assert_eq!(mixed_waves.len(), 2);
        assert!(mixed_waves[0].loads.is_empty());
        assert!(!mixed_waves[0].requires_fence_before_load);
        assert_eq!(mixed_waves[0].wave_epoch, 3);
        assert_eq!(
            mixed_waves[0]
                .active_pairs
                .iter()
                .map(|&(e, _)| e)
                .collect::<Vec<_>>(),
            vec![10, 42, 511]
        );
        assert!(!mixed_waves[1].requires_fence_before_load);
        assert_eq!(mixed_waves[1].wait_epoch, 0);
        assert_eq!(mixed_waves[1].wave_epoch, 4);
        assert_eq!(
            mixed_waves[1]
                .loads
                .iter()
                .map(|&(e, _)| e)
                .collect::<Vec<_>>(),
            vec![200, 201, 202, 203]
        );
        assert_cache_invariants(&cache);

        // Disjoint coverage across waves in remap_topk_ids.
        let (r0, c0) = mixed_waves[0].remap_topk_ids(&mixed_ids, 512);
        let (r1, c1) = mixed_waves[1].remap_topk_ids(&mixed_ids, 512);
        assert_eq!(c0 + c1, mixed_ids.len());
        for i in 0..mixed_ids.len() {
            assert_ne!(
                r0[i] == SLOT_ABSENT,
                r1[i] == SLOT_ABSENT,
                "assignment {i} must belong to exactly one wave"
            );
        }

        // Invalid expert ID fails without mutating cache state.
        let before_table = cache.slot_table().to_vec();
        assert!(matches!(
            cache.plan_step_waves(&[10, 512], 5),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        assert!(matches!(
            cache.plan_step_waves(&[SLOT_ABSENT], 5),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        assert_eq!(cache.slot_table(), before_table.as_slice());
    }

    #[test]
    fn cache_scan_resistance_protects_hot_decode_experts_from_prefill_flood() {
        let mut cache = MoeLayerCache::new(128, 32).expect("128 experts, 32 slots");
        let hot_decode: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut epoch = 1u64;

        // Warm hot decode experts across 3 decode steps -> promoted to Protected.
        for _ in 0..3 {
            let waves = cache.plan_step_waves(&hot_decode, epoch).unwrap();
            epoch = waves.last().unwrap().wave_epoch + 1;
            cache.advance_completed_epoch(epoch - 1);
        }
        for &eid in &hot_decode {
            assert!(cache.slot_of(eid).is_some());
            assert!(
                cache.is_protected(eid),
                "hot expert {eid} must be protected"
            );
        }
        assert_cache_invariants(&cache);

        // Flood A: 15 consecutive cold prefill chunks touching experts 8..128 (all 128 total).
        for chunk_start in (8u32..128).step_by(8) {
            let chunk: Vec<u32> = (chunk_start..chunk_start + 8).collect();
            let waves = cache
                .plan_step_waves_with_scan(&chunk, epoch, true)
                .unwrap();
            epoch = waves.last().unwrap().wave_epoch + 1;
            cache.advance_completed_epoch(epoch - 1);
        }
        for &eid in &hot_decode {
            assert!(
                cache.slot_of(eid).is_some(),
                "hot decode expert {eid} was evicted by sequential prefill flood"
            );
        }
        assert_cache_invariants(&cache);

        // Flood B: single giant prefill chunk touching ALL 128 experts in one step
        // (even through default plan_step_waves without explicit is_prefill_scan).
        let all_128: Vec<u32> = (0u32..128).collect();
        let flood_waves = cache.plan_step_waves(&all_128, epoch).unwrap();
        // Every expert 0..128 appears in active_pairs exactly once, and each miss loads at most once.
        let mut seen_active = [false; 128];
        let mut load_counts = [0usize; 128];
        for w in &flood_waves {
            assert!(w.active_pairs.len() <= cache.slot_count());
            for &(eid, _) in &w.active_pairs {
                assert!(!seen_active[eid as usize], "expert {eid} executed twice");
                seen_active[eid as usize] = true;
            }
            for &(eid, _) in &w.loads {
                load_counts[eid as usize] += 1;
                assert!(
                    load_counts[eid as usize] <= 1,
                    "expert {eid} loaded more than once in single prefill chunk"
                );
            }
        }
        assert!(seen_active.iter().all(|&v| v));
        // All 8 hot decode experts must STILL be resident after the 128-expert flood!
        for &eid in &hot_decode {
            assert!(
                cache.slot_of(eid).is_some(),
                "hot decode expert {eid} was evicted by single-chunk 128-expert prefill flood"
            );
            assert_eq!(
                load_counts[eid as usize], 0,
                "hot decode expert {eid} should have been a Wave 0 hit"
            );
        }
        assert_cache_invariants(&cache);
    }

    #[test]
    fn cache_multi_wave_prefill_and_slot_count_eq_topk_thrash() {
        // Multi-wave prefill: unique_experts=64 > slot_count=16.
        let mut cache = MoeLayerCache::new(128, 16).unwrap();
        // Pre-warm 4 hits.
        let init_waves = cache.plan_step_waves(&[0, 1, 2, 3], 1).unwrap();
        cache.advance_completed_epoch(init_waves.last().unwrap().wave_epoch);

        let batch: Vec<u32> = (0u32..64).collect();
        let waves = cache.plan_step_waves(&batch, 10).unwrap();
        assert!(waves.len() >= 5, "expected Wave 0 hits + >=4 miss waves");
        assert!(waves[0].loads.is_empty());
        assert_eq!(waves[0].active_pairs.len(), 4);
        assert!(!waves[0].requires_fence_before_load);
        // Wave 1 fills the 12 free slots with zero fence (overlaps Wave 0!).
        assert!(!waves[1].requires_fence_before_load);
        assert_eq!(waves[1].loads.len(), 12);
        // Subsequent waves must fence before recycling pinned slots, with strictly increasing epochs.
        for pair in waves.windows(2) {
            assert!(pair[1].wave_epoch > pair[0].wave_epoch);
        }
        for w in &waves[2..] {
            assert!(w.requires_fence_before_load);
            assert!(w.wait_epoch > 0 && w.wait_epoch < w.wave_epoch);
        }
        assert_cache_invariants(&cache);

        // Verify remap_topk_ids covers all 64 assignments exactly once.
        let mut covered = [0usize; 64];
        let mut total_assign = 0usize;
        for w in &waves {
            let (slots, count) = w.remap_topk_ids(&batch, 128);
            total_assign += count;
            for (idx, &s) in slots.iter().enumerate() {
                if s != SLOT_ABSENT {
                    covered[idx] += 1;
                }
            }
        }
        assert_eq!(total_assign, 64);
        assert!(covered.iter().all(|&c| c == 1));

        // Extreme slot_count == top_k == 8 thrash across 10 steps without advancing completed_epoch.
        let mut thrash = MoeLayerCache::new(64, 8).unwrap();
        let mut next_ep = 1u64;
        for step in 0u32..10 {
            let ids: Vec<u32> = (0u32..8).map(|k| (step * 5 + k) % 64).collect();
            let step_waves = thrash.plan_step_waves(&ids, next_ep).unwrap();
            if step == 0 {
                assert_eq!(step_waves.len(), 1);
                assert!(!step_waves[0].requires_fence_before_load);
            } else {
                // Every step with misses must fence because all 8 slots were pinned!
                let miss_wave = step_waves.iter().find(|w| !w.loads.is_empty()).unwrap();
                assert!(miss_wave.requires_fence_before_load);
                assert!(miss_wave.wait_epoch >= 1 && miss_wave.wait_epoch < miss_wave.wave_epoch);
            }
            next_ep = step_waves.last().unwrap().wave_epoch + 1;
            assert_cache_invariants(&thrash);
        }
    }

    #[test]
    fn cache_looped_core_three_pass_reentry_fencing_and_release_all_pins() {
        // Simulates a single looped core physical layer visited 3 times in one forward pass
        // with slot_count == top_k == 8 and completed_epoch remaining 0 across all 3 passes.
        let mut cache = MoeLayerCache::new(128, 8).unwrap();

        // Pass 0 (epoch 1): 8 cold misses [0..8].
        let p0 = cache.plan_step_waves(&[0, 1, 2, 3, 4, 5, 6, 7], 1).unwrap();
        assert_eq!(p0.len(), 1);
        assert!(!p0[0].requires_fence_before_load);
        assert_eq!(p0[0].wave_epoch, 1);
        assert_eq!(cache.pinned_slot_count(), 8);

        // Pass 1 (epoch 2): 4 hits [0..4] + 4 misses [8..12].
        // Wave 0 pins [0..4] at epoch 2. Wave 1 MUST evict Pass 0's remaining 4 slots (pinned at 1),
        // fencing wait_epoch = 1 (NOT Wave 0's epoch 2!), and pin [8..12] at epoch 3.
        let p1 = cache
            .plan_step_waves(&[0, 1, 2, 3, 8, 9, 10, 11], 2)
            .unwrap();
        assert_eq!(p1.len(), 2);
        assert!(p1[0].loads.is_empty());
        assert!(!p1[0].requires_fence_before_load);
        assert_eq!(p1[0].wave_epoch, 2);
        assert_eq!(p1[1].loads.len(), 4);
        assert!(p1[1].requires_fence_before_load);
        assert_eq!(p1[1].wait_epoch, 1);
        assert_eq!(p1[1].wave_epoch, 3);
        // Wave 0 hits must still be resident after Wave 1!
        for eid in 0..4 {
            assert!(cache.slot_of(eid).is_some());
        }

        // Pass 2 (epoch 4): 8 completely new misses [16..24].
        // Must fence wait_epoch = 3 (max of epochs 2 and 3) before overwriting all 8 slots.
        let p2 = cache
            .plan_step_waves(&[16, 17, 18, 19, 20, 21, 22, 23], 4)
            .unwrap();
        assert_eq!(p2.len(), 1);
        assert!(p2[0].requires_fence_before_load);
        assert_eq!(p2[0].wait_epoch, 3);
        assert_eq!(p2[0].wave_epoch, 4);
        assert_eq!(cache.pinned_slot_count(), 8);
        assert_cache_invariants(&cache);

        // Explicit pin_slot updates pin epoch monotonically.
        cache.pin_slot(0, 10).unwrap();
        assert!(matches!(
            cache.pin_slot(8, 10),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        cache.advance_completed_epoch(4);
        assert_eq!(cache.completed_epoch(), 4);
        assert_eq!(cache.pinned_slot_count(), 1); // Only slot 0 (pinned at 10) remains pinned.

        // Error-exit GPU drain releases all pins immediately.
        cache.release_all_pins();
        assert_eq!(cache.pinned_slot_count(), 0);
        // Subsequent cold load proceeds without fencing.
        let recovery = cache
            .plan_step_waves(&[32, 33, 34, 35, 36, 37, 38, 39], 11)
            .unwrap();
        assert_eq!(recovery.len(), 1);
        assert!(!recovery[0].requires_fence_before_load);
        assert_eq!(recovery[0].wait_epoch, 0);
        assert_cache_invariants(&cache);
    }

    #[test]
    fn cache_working_set_shift_and_boundary_validation() {
        // Boundary validation on constructor and epochs.
        assert!(matches!(
            MoeLayerCache::new(0, 1),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        assert!(matches!(
            MoeLayerCache::new(8, 0),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        assert!(matches!(
            MoeLayerCache::new(8, 9),
            Err(MoeCacheError::InvalidConfig(_))
        ));

        // slot_count == 1 edge case: multi-wave with 1 slot per wave, no div-by-zero/underflow.
        let mut single = MoeLayerCache::new(4, 1).unwrap();
        assert!(single.plan_step_waves(&[], 1).unwrap().is_empty());
        assert!(matches!(
            single.plan_step_waves(&[0], 0),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        let w = single.plan_step_waves(&[0, 1, 2], 1).unwrap();
        assert_eq!(w.len(), 3);
        assert!(!w[0].requires_fence_before_load);
        assert!(w[1].requires_fence_before_load && w[1].wait_epoch == 1);
        assert!(w[2].requires_fence_before_load && w[2].wait_epoch == 2);
        single.advance_completed_epoch(3);
        assert!(matches!(
            single.plan_step_waves(&[0], 3),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        assert_cache_invariants(&single);

        // Decode working set shift: old Protected experts smoothly demote for new hot experts.
        let mut shift = MoeLayerCache::new(32, 8).unwrap();
        let mut ep = 1u64;
        // Warm 6 old experts (fills protected_limit = 6).
        for _ in 0..2 {
            let w = shift.plan_step_waves(&[0, 1, 2, 3, 4, 5], ep).unwrap();
            ep = w.last().unwrap().wave_epoch + 1;
            shift.advance_completed_epoch(ep - 1);
        }
        for e in 0..6 {
            assert!(shift.is_protected(e));
        }
        // Shift decode workload to [20, 21]: first step loads into Probation, second promotes!
        for _ in 0..2 {
            let w = shift.plan_step_waves(&[20, 21], ep).unwrap();
            ep = w.last().unwrap().wave_epoch + 1;
            shift.advance_completed_epoch(ep - 1);
        }
        assert!(shift.is_protected(20));
        assert!(shift.is_protected(21));
        assert_cache_invariants(&shift);
    }

    #[test]
    fn residency_and_cache_support_512_experts_topk16_full_and_streamed() {
        // 41 routed MoE layers x 512 experts x top_k=16 (typical Q4G64 square-1536 latent MoE geometry).
        const GIB: usize = 1024 * 1024 * 1024;
        let bytes_per_expert = 3_981_312usize; // ~3.8 MiB/expert -> 41 * 512 * 3.8 MiB ~= 77.8 GiB
        let layer_specs: Vec<LayerExpertSpec> = (0..41)
            .map(|_| LayerExpertSpec {
                num_experts: 512,
                top_k: 16,
                bytes_per_expert,
                visit_weight: 1,
            })
            .collect();

        // 192 GiB UMA host -> FullResident with 512 slots/layer.
        let full = plan_moe_residency(&UmaResidencyInputs {
            recommended_max_working_set_bytes: (144 * GIB) as u64,
            total_uma_bytes: (192 * GIB) as u64,
            fixed_non_expert_bytes: 12 * GIB,
            shared_staging_bytes: 128 * 1024 * 1024,
            layer_specs: layer_specs.clone(),
            policy: ExpertResidencyPolicy::Auto,
        })
        .unwrap();
        assert!(!full.is_streamed());
        assert_eq!(full.mode, ExpertResidencyMode::FullResident);
        assert_eq!(full.layer_slots, vec![512; 41]);
        assert_eq!(full.total_experts, 41 * 512);

        // 64 GiB UMA host -> Auto switches to Streamed within 60% host-RAM ceiling with >= top_k=16 slots/layer.
        let streamed = plan_moe_residency(&UmaResidencyInputs {
            recommended_max_working_set_bytes: (48 * GIB) as u64,
            total_uma_bytes: (64 * GIB) as u64,
            fixed_non_expert_bytes: 12 * GIB,
            shared_staging_bytes: 64 * 1024 * 1024,
            layer_specs,
            policy: ExpertResidencyPolicy::Auto,
        })
        .unwrap();
        assert!(streamed.is_streamed());
        let sixty_pct = ((64u128 * (GIB as u128) * 3) / 5) as usize;
        assert!(streamed.total_streamed_bytes() + 12 * GIB <= sixty_pct);
        assert!(streamed.layer_slots.iter().all(|&s| (16..512).contains(&s)));

        // Exercise MoeLayerCache with E=512 and >256 resident slots (slot_count=300) AND minimal slot_count=top_k=16.
        for slot_count in [300usize, 16usize] {
            let mut cache = MoeLayerCache::new(512, slot_count).unwrap();
            let topk_step1: Vec<u32> = (0..16).map(|i| 496 + i).collect(); // high expert IDs > 256
            let w1 = cache.plan_step_waves(&topk_step1, 1).unwrap();
            assert_eq!(w1.len(), 1);
            assert_eq!(w1[0].active_pairs.len(), 16);
            let (remapped, wave_assign) = w1[0].remap_topk_ids(&topk_step1, 512);
            assert_eq!(wave_assign, 16);
            assert!(remapped.iter().all(|&s| (s as usize) < slot_count));
            assert_cache_invariants(&cache);

            // Prefill-scale unique expert burst spanning experts 0..512 covers every assignment across waves.
            let burst: Vec<u32> = (0..512).step_by(3).collect();
            let next_ep = w1.last().unwrap().wave_epoch + 1;
            let waves = cache
                .plan_step_waves_with_scan(&burst, next_ep, true)
                .unwrap();
            let mut covered = vec![false; burst.len()];
            for wave in &waves {
                let (slots, _) = wave.remap_topk_ids(&burst, 512);
                for (i, &s) in slots.iter().enumerate() {
                    if s != SLOT_ABSENT {
                        assert!(!covered[i], "expert covered twice across waves");
                        covered[i] = true;
                    }
                }
            }
            assert!(covered.into_iter().all(|c| c));
            assert_cache_invariants(&cache);
        }
    }

    #[test]
    fn hotset_tracker_exponential_decay_ranking_and_determinism() {
        let mut cache = MoeLayerCache::new(64, 8).unwrap();
        assert_eq!(cache.routed_tokens(), 0);
        assert!(cache.ranked_hot_experts(8).is_empty());

        // Tie-breaking must sort descending by score, then ascending by expert ID.
        let mut ep = 1u64;
        let w = cache
            .plan_step_waves_with_tokens(&[10, 3, 10, 7, 3, 2], 3, ep, false)
            .unwrap();
        ep = w.last().unwrap().wave_epoch + 1;
        cache.advance_completed_epoch(ep - 1);
        assert_eq!(cache.routed_tokens(), 3);
        // Scores: expert 3 -> 2.0, expert 10 -> 2.0, expert 2 -> 1.0, expert 7 -> 1.0.
        assert_eq!(cache.ranked_hot_experts(10), vec![3, 10, 2, 7]);
        assert_eq!(cache.ranked_hot_experts(2), vec![3, 10]);
        assert!(cache.ranked_hot_experts(0).is_empty());

        // Phase A: heavily hit expert 5 (100 occurrences) before decay.
        for _ in 0..100 {
            let w = cache
                .plan_step_waves_with_tokens(&[5], 1, ep, false)
                .unwrap();
            ep = w.last().unwrap().wave_epoch + 1;
            cache.advance_completed_epoch(ep - 1);
        }
        assert_eq!(cache.ranked_hot_experts(1), vec![5]);

        // Phase B: advance across 3 full decay intervals (3 * 4096 tokens) hitting expert 42.
        // Old expert 5 decays by 0.5^3 = 12.5, while expert 42 accumulates fresh weight and wins.
        for _ in 0..3 {
            let w = cache
                .plan_step_waves_with_phase(
                    &[42; 32],
                    HOTSET_DECAY_INTERVAL_TOKENS as usize,
                    1,
                    ep,
                    StepPhase::DecodeOrVerify,
                )
                .unwrap();
            ep = w.last().unwrap().wave_epoch + 1;
            cache.advance_completed_epoch(ep - 1);
        }
        assert_eq!(
            cache.routed_tokens(),
            3 + 100 + 3 * HOTSET_DECAY_INTERVAL_TOKENS
        );
        let ranked = cache.ranked_hot_experts(2);
        assert_eq!(ranked, vec![42, 5]);
        // Scores must remain strictly finite and bounded after repeated decay.
        assert!(cache
            .expert_scores
            .iter()
            .all(|&s| s.is_finite() && s >= 0.0));
        assert!(cache.expert_scores[42] < 64.0);
        assert_cache_invariants(&cache);
    }

    #[test]
    fn seed_probation_invariants_first_hit_promotion_and_domain_shift_eviction() {
        let mut cache = MoeLayerCache::new(64, 8).unwrap();

        // Reject out-of-range expert IDs without mutating cache state.
        assert!(matches!(
            cache.seed_probation(64),
            Err(MoeCacheError::InvalidConfig(_))
        ));
        assert_eq!(cache.resident_count(), 0);

        // Seed all 8 slots into Probation (freq=0, unpinned, NOT Protected).
        let seeded: [u32; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
        for (expected_slot, &eid) in seeded.iter().enumerate() {
            assert_eq!(
                cache.seed_probation(eid).unwrap(),
                Some(expected_slot as u32)
            );
            assert_eq!(cache.slot_of(eid), Some(expected_slot as u32));
            assert!(
                !cache.is_protected(eid),
                "seeded expert {eid} must stay in Probation, not Protected"
            );
            assert_eq!(cache.meta[expected_slot].freq, 0);
        }
        assert_eq!(cache.resident_count(), 8);
        assert_eq!(cache.pinned_slot_count(), 0);
        assert_cache_invariants(&cache);

        // Seeding an already-resident expert or when full returns Ok(None).
        assert_eq!(cache.seed_probation(10).unwrap(), None);
        assert_eq!(cache.seed_probation(20).unwrap(), None);
        assert_cache_invariants(&cache);

        // 1st real decode hit on seeded experts [10, 11] hits with 0 loads and promotes to Protected!
        let hit_waves = cache.plan_step_waves(&[10, 11], 1).unwrap();
        assert_eq!(hit_waves.len(), 1);
        assert!(hit_waves[0].loads.is_empty());
        assert!(!hit_waves[0].requires_fence_before_load);
        assert!(cache.is_protected(10));
        assert!(cache.is_protected(11));
        assert_cache_invariants(&cache);
        cache.advance_completed_epoch(1);

        // Domain shift on a freshly seeded cache: every unhit seeded expert evicts cleanly
        // with zero fence and zero stickiness in Protected.
        let mut shifted = MoeLayerCache::new(64, 8).unwrap();
        for &eid in &seeded {
            assert!(shifted.seed_probation(eid).unwrap().is_some());
        }
        let new_domain: [u32; 8] = [30, 31, 32, 33, 34, 35, 36, 37];
        let shift_waves = shifted.plan_step_waves(&new_domain, 1).unwrap();
        assert_eq!(shift_waves.len(), 1);
        assert!(!shift_waves[0].requires_fence_before_load);
        assert_eq!(shift_waves[0].loads.len(), 8);
        for &old_eid in &seeded {
            assert!(
                shifted.slot_of(old_eid).is_none(),
                "stale seeded expert {old_eid} must evict cleanly on domain shift"
            );
        }
        for &new_eid in &new_domain {
            assert!(shifted.slot_of(new_eid).is_some());
        }
        assert_cache_invariants(&shifted);
    }

    #[test]
    fn expert_hotset_profile_atomic_save_load_validation_and_fail_open() {
        let base =
            std::env::temp_dir().join(format!("genie-hotset-profile-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let path = base.join("nested").join(EXPERT_HOTSET_FILENAME);

        // Missing file fails open with None.
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16).is_none());

        // Build profile from live caches (capped at each layer's slot_count).
        let mut c0 = MoeLayerCache::new(16, 3).unwrap();
        let mut c1 = MoeLayerCache::new(16, 2).unwrap();
        let _ = c0.plan_step_waves(&[9, 9, 4, 2, 1, 0], 1).unwrap();
        let _ = c1.plan_step_waves(&[15, 7, 7, 3], 1).unwrap();
        let profile = ExpertHotsetProfile::from_caches("sha-abc", &[c0, c1]);
        assert_eq!(profile.version, EXPERT_HOTSET_VERSION);
        assert_eq!(profile.num_layers, 2);
        assert_eq!(profile.num_experts, 16);
        assert_eq!(profile.layers[0].hot_experts, vec![9, 0, 1]);
        assert_eq!(profile.layers[1].hot_experts, vec![7, 3]);

        // Atomic save creates parent dirs and leaves zero stray temp files.
        profile.save_atomic(&path).expect("atomic save succeeds");
        assert!(path.is_file());
        let siblings: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(siblings.len(), 1);

        // Validated roundtrip succeeds.
        let loaded = ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16)
            .expect("valid profile must load");
        assert_eq!(loaded, profile);

        // Wrong digest, layer count, or expert count fail open.
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-other", 2, 16).is_none());
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 3, 16).is_none());
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 32).is_none());
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 0, 16).is_none());

        // Wrong schema version fails open.
        let mut bad_ver = profile.clone();
        bad_ver.version = EXPERT_HOTSET_VERSION + 1;
        bad_ver.save_atomic(&path).unwrap();
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16).is_none());

        // Duplicate layer indices fail open.
        let dup_layers = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: "sha-abc".to_string(),
            num_layers: 2,
            num_experts: 16,
            layers: vec![
                LayerHotset {
                    layer: 0,
                    hot_experts: vec![1, 2],
                    sorted_mass: Vec::new(),
                },
                LayerHotset {
                    layer: 0,
                    hot_experts: vec![3, 4],
                    sorted_mass: Vec::new(),
                },
            ],
        };
        dup_layers.save_atomic(&path).unwrap();
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16).is_none());

        // Out-of-range expert ID fails open.
        let oob_expert = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: "sha-abc".to_string(),
            num_layers: 2,
            num_experts: 16,
            layers: vec![LayerHotset {
                layer: 0,
                hot_experts: vec![1, 16],
                sorted_mass: Vec::new(),
            }],
        };
        oob_expert.save_atomic(&path).unwrap();
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16).is_none());

        // Duplicate expert IDs within a layer are deduplicated preserving rank order.
        let dup_experts = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: "sha-abc".to_string(),
            num_layers: 2,
            num_experts: 16,
            layers: vec![LayerHotset {
                layer: 1,
                hot_experts: vec![12, 5, 12, 3, 5, 12],
                sorted_mass: Vec::new(),
            }],
        };
        dup_experts.save_atomic(&path).unwrap();
        let deduped = ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16)
            .expect("duplicate experts deduplicate cleanly");
        assert_eq!(deduped.layers[0].hot_experts, vec![12, 5, 3]);

        // Corrupt JSON fails open.
        std::fs::write(&path, b"{not valid json").unwrap();
        assert!(ExpertHotsetProfile::load_validated(&path, "sha-abc", 2, 16).is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn expert_hotset_tracker_enforces_token_threshold_interval_and_forced_shutdown() {
        let base =
            std::env::temp_dir().join(format!("genie-hotset-tracker-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let path = base.join(EXPERT_HOTSET_FILENAME);
        let mut tracker = ExpertHotsetTracker::new(&path, "sha-tracker");
        assert_eq!(tracker.path(), path.as_path());
        assert_eq!(tracker.weights_digest(), "sha-tracker");
        assert_eq!(tracker.last_saved_tokens(), 0);

        let sample_profile = |digest: &str, hot: Vec<u32>| ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: digest.to_string(),
            num_layers: 1,
            num_experts: 8,
            layers: vec![LayerHotset {
                layer: 0,
                hot_experts: hot,
                sorted_mass: Vec::new(),
            }],
        };

        // Below MIN_EXPERT_HOTSET_TOKENS: neither periodic nor forced save triggers.
        assert!(!tracker
            .maybe_save(MIN_EXPERT_HOTSET_TOKENS - 1, false, |d, _| {
                Some(sample_profile(d, vec![1]))
            })
            .unwrap());
        assert!(!tracker
            .maybe_save(MIN_EXPERT_HOTSET_TOKENS - 1, true, |d, _| {
                Some(sample_profile(d, vec![1]))
            })
            .unwrap());
        assert!(!path.exists());

        // Reaching threshold triggers the first periodic save.
        assert!(tracker
            .maybe_save(MIN_EXPERT_HOTSET_TOKENS, false, |d, min_t| {
                assert_eq!(min_t, MIN_EXPERT_HOTSET_TOKENS);
                Some(sample_profile(d, vec![3, 1]))
            })
            .unwrap());
        assert_eq!(tracker.last_saved_tokens(), MIN_EXPERT_HOTSET_TOKENS);
        assert_eq!(
            ExpertHotsetProfile::load_validated(&path, "sha-tracker", 1, 8)
                .unwrap()
                .layers[0]
                .hot_experts,
            vec![3, 1]
        );

        // Within EXPERT_HOTSET_SAVE_INTERVAL: periodic save is throttled even with many new tokens.
        assert!(!tracker
            .maybe_save(MIN_EXPERT_HOTSET_TOKENS * 4, false, |d, _| {
                Some(sample_profile(d, vec![5, 2]))
            })
            .unwrap());
        assert_eq!(tracker.last_saved_tokens(), MIN_EXPERT_HOTSET_TOKENS);

        // Forced shutdown with no new tokens since last save skips redundant write.
        assert!(!tracker
            .maybe_save(MIN_EXPERT_HOTSET_TOKENS, true, |d, _| {
                Some(sample_profile(d, vec![5, 2]))
            })
            .unwrap());

        // Forced shutdown with new tokens flushes despite interval cooldown.
        assert!(tracker
            .maybe_save(MIN_EXPERT_HOTSET_TOKENS + 64, true, |d, _| {
                Some(sample_profile(d, vec![6, 4]))
            })
            .unwrap());
        assert_eq!(tracker.last_saved_tokens(), MIN_EXPERT_HOTSET_TOKENS + 64);
        assert_eq!(
            ExpertHotsetProfile::load_validated(&path, "sha-tracker", 1, 8)
                .unwrap()
                .layers[0]
                .hot_experts,
            vec![6, 4]
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn context_first_physical_bounds_coupon_collector_and_hotset_knee() {
        // Host ceilings across 16 GiB and 64 GiB Macs.
        assert_eq!(usable_uma_bytes(48 * GIB_U64, 64 * GIB_U64), 48 * GIB);
        assert_eq!(usable_uma_bytes(20 * GIB_U64, 64 * GIB_U64), 20 * GIB);
        let sixty_pct_64g = ((u128::from(64 * GIB_U64) * 3) / 5) as usize;
        assert_eq!(
            anon_vm_ceiling_bytes(48 * GIB_U64, 64 * GIB_U64),
            sixty_pct_64g
        );
        assert_eq!(anon_vm_ceiling_bytes(20 * GIB_U64, 64 * GIB_U64), 20 * GIB);
        assert_eq!(os_reserve_bytes(16 * GIB_U64), 2 * GIB_U64);
        assert_eq!(os_reserve_bytes(64 * GIB_U64), (64 * GIB_U64) / 10);
        let safe_16g = safe_uma_budget_bytes(
            12 * GIB_U64,
            16 * GIB_U64,
            DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
        );
        assert_eq!(safe_16g, 12 * GIB - 2 * GIB - 512 * MIB);

        // Coupon-collector exact matches against spec geometry:
        // Qwen4-35B-A3B: E=256, k=8, W=16 -> S=102; Decision W=1 -> S=8.
        assert_eq!(coupon_collector_burst_slots(256, 8, 1), 8);
        assert_eq!(coupon_collector_burst_slots(256, 8, 16), 102);
        // Hy4-flash: E=512, k=16, W=16 -> S=204.
        assert_eq!(coupon_collector_burst_slots(512, 16, 16), 204);
        // Boundary clamps: W=0 -> k, huge W -> E, k >= E -> E.
        assert_eq!(coupon_collector_burst_slots(64, 4, 0), 4);
        assert_eq!(coupon_collector_burst_slots(64, 4, 100_000), 64);
        assert_eq!(coupon_collector_burst_slots(8, 8, 16), 8);

        assert_eq!(MoeStepWorkload::Decision.step_width(), 1);
        assert_eq!(
            MoeStepWorkload::SpeculativeGeneration { max_spec_width: 16 }.step_width(),
            16
        );
        assert_eq!(
            MoeStepWorkload::Generation { concurrency: 4 }.step_width(),
            4
        );
        assert_eq!(
            MoeStepWorkload::Generation { concurrency: 0 }.step_width(),
            1
        );

        let qwen4_specs = uniform_specs(40, 256, 8, 1_769_472);
        let b_min = moe_min_working_set_bytes(&qwen4_specs, 0).unwrap();
        assert_eq!(b_min, 40 * 8 * 1_769_472);
        let b_sustain_dec = moe_burst_working_set_bytes(&qwen4_specs, 0, 1).unwrap();
        assert_eq!(b_sustain_dec, b_min);
        let b_sustain_spec = moe_burst_working_set_bytes(&qwen4_specs, 0, 16).unwrap();
        assert_eq!(b_sustain_spec, 40 * 102 * 1_769_472);

        // Empirical hotset mass-knee override: concentrated hotset where top 16 experts
        // hold 99.9% of mass yields far fewer slots than coupon-collector 102.
        let mut peaked_mass = vec![0.0f32; 256];
        for m in &mut peaked_mass[..16] {
            *m = 8.0 * 0.999 / 16.0;
        }
        for m in &mut peaked_mass[16..] {
            *m = 8.0 * 0.001 / 240.0;
        }
        let peaked_profile = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: "sha-q4".to_string(),
            num_layers: 40,
            num_experts: 256,
            layers: (0..40)
                .map(|layer| LayerHotset {
                    layer,
                    hot_experts: (0..16).collect(),
                    sorted_mass: peaked_mass.clone(),
                })
                .collect(),
        };
        let knee = HotsetKneeInputs {
            profile: &peaked_profile,
            trunk_bytes: 3 * GIB,
            uma_bandwidth_bytes_per_sec: 546.0e9,
            nvme_bandwidth_bytes_per_sec: 6.0e9,
        };
        let knee_slots = hotset_mass_knee_slots(&qwen4_specs, knee).expect("valid hotset knee");
        assert_eq!(knee_slots.len(), 40);
        assert!(
            knee_slots.iter().all(|&s| (8..=20).contains(&s)),
            "peaked hotset knee should cluster near top 16 experts, got {knee_slots:?}"
        );
        let b_sustain_hotset =
            moe_sustain_working_set_bytes(&qwen4_specs, 0, 16, Some(knee)).unwrap();
        assert!(b_sustain_hotset < b_sustain_spec);

        // Invalid bandwidth or empty v1 sorted_mass falls back cleanly to coupon-collector.
        let bad_bw = HotsetKneeInputs {
            uma_bandwidth_bytes_per_sec: 0.0,
            ..knee
        };
        assert!(hotset_mass_knee_slots(&qwen4_specs, bad_bw).is_none());
        assert_eq!(
            moe_sustain_working_set_bytes(&qwen4_specs, 0, 16, Some(bad_bw)).unwrap(),
            b_sustain_spec
        );
    }

    #[test]
    fn context_first_default_lazy_auto_coresidency_and_auto_cap() {
        // 64 GiB Mac, Qwen4-like 40L x 256E x 1.7 MiB (~16.9 GiB routed), 6 GiB non-expert.
        let specs = uniform_specs(40, 256, 8, 1_769_472);
        let routed_total = 40 * 256 * 1_769_472;
        let b_min = moe_min_working_set_bytes(&specs, 0).unwrap();

        // 1. Default Auto on ample 64 GiB UMA stays Streamed in Identity-Slot Mode (slot_count == E).
        let auto_single = plan_moe_residency_context_first(&ContextFirstResidencyInputs::new(
            48 * GIB_U64,
            64 * GIB_U64,
            6 * GIB,
            0,
            specs.clone(),
            ExpertResidencyPolicy::Auto,
        ))
        .expect("ample 64 GiB Auto plans default-lazy Identity-Slot Streamed");
        assert!(auto_single.is_streamed());
        assert!(auto_single.is_identity_full_capacity());
        assert_eq!(auto_single.layer_slots, vec![256; 40]);
        assert_eq!(auto_single.total_pool_bytes, routed_total);

        // 2. Multi-model co-residency (N_eff = 2): caps Auto expansion to
        //    min(B_routed, max(B_moe_sustain, min(B_safe, B_anon_ceil) / 2 - B_non_moe)).
        let co_res = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                6 * GIB,
                0,
                specs.clone(),
                ExpertResidencyPolicy::Auto,
            )
            .with_co_resident_models(2)
            .with_burst_step_width(16),
        )
        .expect("co-resident N=2 plans cleanly");
        assert!(co_res.is_streamed());
        assert!(!co_res.is_identity_full_capacity());
        let sixty_pct_64g = anon_vm_ceiling_bytes(48 * GIB_U64, 64 * GIB_U64);
        let per_model_cap = (sixty_pct_64g / 2) - 6 * GIB;
        assert!(
            co_res.total_streamed_bytes() <= per_model_cap,
            "co-resident pool ({}) must stay <= half of 60% anon ceiling minus non-expert ({per_model_cap})",
            co_res.total_streamed_bytes()
        );
        assert!(co_res.total_streamed_bytes() < auto_single.total_streamed_bytes());

        // Even when B_moe_sustain exceeds per_model_share, N_eff >= 2 must stay bounded
        // by per_model_share.max(moe_min_bytes) so N co-resident models do not overshoot ceiling.
        let tight_share = post_context_auto_pool_budget_bytes(
            20 * GIB,
            18 * GIB,
            6 * GIB,
            512 * MIB,
            8 * GIB, // sustain > per_model_share (9 GiB - 6 GiB = 3 GiB)
            16 * GIB,
            2,
        )
        .expect("tight share fits above moe_min");
        assert_eq!(tight_share, 3 * GIB);

        // Ragged topk_ids length not divisible by num_tokens must return InvalidConfig.
        let mut ragged_cache = MoeLayerCache::new(16, 8).unwrap();
        let ragged_err = ragged_cache.plan_step_waves_with_tokens(&[0, 1, 2, 3, 4], 2, 1, false);
        assert!(matches!(ragged_err, Err(MoeCacheError::InvalidConfig(_))));

        // 3. auto_expert_pool_cap_bytes clamps Auto without altering ForceResident or CappedBytes.
        let explicit_auto_cap = 4 * GIB;
        let auto_capped = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                6 * GIB,
                0,
                specs.clone(),
                ExpertResidencyPolicy::Auto,
            )
            .with_auto_expert_pool_cap_bytes(Some(explicit_auto_cap)),
        )
        .expect("auto cap clamps cleanly");
        assert!(auto_capped.is_streamed());
        assert!(auto_capped.total_streamed_bytes() <= explicit_auto_cap);
        assert!(explicit_auto_cap - auto_capped.total_streamed_bytes() < 1_769_472);

        // Sub-floor auto cap clamps at B_moe_min while headroom suffices.
        let auto_tiny_cap = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                6 * GIB,
                0,
                specs.clone(),
                ExpertResidencyPolicy::Auto,
            )
            .with_auto_expert_pool_cap_bytes(Some(1)),
        )
        .expect("sub-floor auto cap floors at B_moe_min");
        assert_eq!(auto_tiny_cap.total_streamed_bytes(), b_min);
        assert_eq!(auto_tiny_cap.layer_slots, vec![8; 40]);

        // ForceResident ignores auto_expert_pool_cap_bytes and co_resident_models.
        let forced = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                6 * GIB,
                0,
                specs.clone(),
                ExpertResidencyPolicy::ForceResident,
            )
            .with_auto_expert_pool_cap_bytes(Some(2 * GIB))
            .with_co_resident_models(4),
        )
        .expect("ForceResident bypasses caps");
        assert_eq!(forced.mode, ExpertResidencyMode::FullResident);
        assert!(!forced.is_streamed());
        assert_eq!(forced.layer_slots, vec![256; 40]);

        // CappedBytes ignores auto_expert_pool_cap_bytes and co_resident_models.
        let capped = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                6 * GIB,
                0,
                specs.clone(),
                ExpertResidencyPolicy::CappedBytes(8 * GIB),
            )
            .with_auto_expert_pool_cap_bytes(Some(2 * GIB))
            .with_co_resident_models(4),
        )
        .expect("CappedBytes ignores auto cap");
        assert!(capped.is_streamed());
        assert!(
            capped.total_streamed_bytes() > 7 * GIB && capped.total_streamed_bytes() <= 8 * GIB
        );

        // Insufficient UMA under 60% ceiling fails fast.
        let oom = plan_moe_residency_context_first(&ContextFirstResidencyInputs::new(
            12 * GIB_U64,
            16 * GIB_U64,
            9 * GIB + 300 * MIB,
            0,
            specs,
            ExpertResidencyPolicy::Auto,
        ));
        assert!(matches!(oom, Err(MoeCacheError::InsufficientUma { .. })));
    }

    #[test]
    fn context_first_live_genie_ceiling_clamps_auto_and_capped_but_not_force_resident() {
        const GIB_U64: u64 = 1024 * 1024 * 1024;
        const GIB: usize = 1024 * 1024 * 1024;
        const MIB: usize = 1024 * 1024;
        // 28 layers x 512 experts x 3.1875 MiB (3,342,336 B), top_k = 10
        let specs = uniform_specs(28, 512, 10, 3_342_336);
        let live_ceil = 31 * GIB + 800 * MIB;
        let fixed_non_expert = 6 * GIB + 740 * MIB;
        let expected_headroom = live_ceil - fixed_non_expert;

        // 1. Auto clamps to live_ceil - fixed_non_expert (< static 38.4 GiB - fixed).
        let auto_plan = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                fixed_non_expert,
                0,
                specs.clone(),
                ExpertResidencyPolicy::Auto,
            )
            .with_live_genie_ceiling_bytes(Some(live_ceil)),
        )
        .expect("Auto with live ceiling plans cleanly");
        assert!(auto_plan.is_streamed());
        assert!(auto_plan.total_streamed_bytes() <= expected_headroom);
        assert!(!auto_plan.is_identity_full_capacity());

        // 2. Oversized CappedBytes(30 GiB) clamps to live_ceil - fixed_non_expert.
        let cap30 = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                fixed_non_expert,
                0,
                specs.clone(),
                ExpertResidencyPolicy::CappedBytes(30 * GIB),
            )
            .with_live_genie_ceiling_bytes(Some(live_ceil)),
        )
        .expect("CappedBytes(30G) clamps to live headroom");
        assert!(cap30.is_streamed());
        assert!(cap30.total_streamed_bytes() <= expected_headroom);

        // 3. CappedBytes(24 GiB) against higher fixed_non_expert (8.68 GiB) also clamps cleanly.
        let fixed_high = 8 * GIB + 700 * MIB;
        let cap24 = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                fixed_high,
                0,
                specs.clone(),
                ExpertResidencyPolicy::CappedBytes(24 * GIB),
            )
            .with_live_genie_ceiling_bytes(Some(live_ceil)),
        )
        .expect("CappedBytes(24G) clamps to live headroom");
        assert!(cap24.total_streamed_bytes() <= live_ceil - fixed_high);

        // 4. ForceResident stays explicit and unclamped.
        let forced = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                fixed_high,
                0,
                specs.clone(),
                ExpertResidencyPolicy::ForceResident,
            )
            .with_live_genie_ceiling_bytes(Some(live_ceil)),
        )
        .expect("ForceResident remains explicit and unclamped");
        assert_eq!(forced.mode, ExpertResidencyMode::FullResident);
        assert_eq!(forced.layer_slots, vec![512; 28]);

        // 5. Negative control: live ceiling < fixed_non_expert + B_moe_min fails with InsufficientUma.
        let b_min = moe_min_working_set_bytes(&specs, 0).unwrap();
        let tight_live = fixed_high + b_min - 1;
        let err_auto = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                fixed_high,
                0,
                specs.clone(),
                ExpertResidencyPolicy::Auto,
            )
            .with_live_genie_ceiling_bytes(Some(tight_live)),
        );
        assert!(matches!(
            err_auto,
            Err(MoeCacheError::InsufficientUma { .. })
        ));

        let err_cap = plan_moe_residency_context_first(
            &ContextFirstResidencyInputs::new(
                48 * GIB_U64,
                64 * GIB_U64,
                fixed_high,
                0,
                specs,
                ExpertResidencyPolicy::CappedBytes(24 * GIB),
            )
            .with_live_genie_ceiling_bytes(Some(tight_live)),
        );
        assert!(matches!(
            err_cap,
            Err(MoeCacheError::InsufficientUma { .. })
        ));
    }

    #[test]
    fn identity_slot_mode_invariants_tail_completion_and_rollback() {
        let mut cache = MoeLayerCache::new(16, 16).expect("identity cache");
        assert!(cache.is_identity_mode());
        assert!(!cache.is_fully_resident());

        // seed_probation MUST bind dst_slot == expert_id even when seeded out of order.
        assert_eq!(cache.seed_probation(15).unwrap(), Some(15));
        assert_eq!(cache.seed_probation(7).unwrap(), Some(7));
        assert_eq!(cache.seed_probation(0).unwrap(), Some(0));
        assert_eq!(cache.seed_probation(7).unwrap(), None);
        assert_eq!(cache.resident_count(), 3);
        assert_cache_invariants(&cache);

        // claim_lookahead_probation MUST bind dst_slot == expert_id and respect limit.
        let claim = cache.claim_lookahead_probation(&[12, 7, 3, 9, 3], 2);
        assert_eq!(claim.loads, vec![(12, 12), (3, 3)]);
        assert_eq!(cache.resident_count(), 5);
        assert_cache_invariants(&cache);

        // Simulate failed lookahead DMA rollback.
        assert_eq!(cache.rollback_unverified_pairs(&claim.loads), 2);
        assert_eq!(cache.resident_count(), 3);
        assert_eq!(cache.slot_of(12), None);
        assert_eq!(cache.slot_of(3), None);
        assert_cache_invariants(&cache);

        // Step 1: 7 misses [1, 2, 3, 4, 5, 6, 8] -> resident becomes 10, remaining = 6 > top_k=4.
        // Must NOT trigger tail completion yet, and all 7 misses load at dst_slot == eid in 1 wave.
        let w1 = cache
            .plan_step_waves_with_phase(
                &[0, 1, 2, 3, 4, 5, 6, 8],
                2,
                4,
                1,
                StepPhase::DecodeOrVerify,
            )
            .unwrap();
        assert_eq!(w1.len(), 2);
        assert!(w1[0].loads.is_empty());
        assert_eq!(w1[0].active_pairs, vec![(0, 0)]);
        assert_eq!(
            w1[1].loads,
            vec![(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (8, 8)]
        );
        assert_eq!(w1[1].active_pairs, w1[1].loads);
        assert_eq!(cache.resident_count(), 10);
        assert!(!cache.is_fully_resident());
        assert_cache_invariants(&cache);
        cache.advance_completed_epoch(w1.last().unwrap().wave_epoch);

        // Step 2: 2 misses [9, 10] with top_k=4 -> remaining = 16 - (10 + 2) = 4 <= top_k (4)!
        // Must trigger single-wave tail completion appending [11, 12, 13, 14] into `loads`
        // at dst_slot == eid while keeping `active_pairs` strictly to [9, 10].
        let w2 = cache
            .plan_step_waves_with_phase(&[0, 7, 9, 10], 1, 4, 3, StepPhase::DecodeOrVerify)
            .unwrap();
        assert_eq!(w2.len(), 2);
        assert_eq!(w2[0].active_pairs, vec![(0, 0), (7, 7)]);
        assert_eq!(
            w2[1].loads,
            vec![(9, 9), (10, 10), (11, 11), (12, 12), (13, 13), (14, 14)]
        );
        assert_eq!(w2[1].active_pairs, vec![(9, 9), (10, 10)]);
        assert!(cache.is_fully_resident());
        assert_cache_invariants(&cache);

        // Simulate MTLIOCommandQueue failure on Wave 1: rollback reverts both routed misses
        // and piggybacked tail experts so layer does NOT falsely appear fully resident.
        let failed_eids: Vec<u32> = w2[1].loads.iter().map(|&(e, _)| e).collect();
        assert_eq!(cache.rollback_unverified_loads(&failed_eids), 6);
        assert!(!cache.is_fully_resident());
        assert_eq!(cache.resident_count(), 10);
        for &eid in &failed_eids {
            assert_eq!(cache.slot_of(eid), None);
        }
        assert_cache_invariants(&cache);
    }

    #[test]
    fn final_prefill_chunk_tail_row_ordering_preserves_protected_and_tail_experts() {
        let mut cache = MoeLayerCache::new(64, 16).unwrap();
        let mut ep = 1u64;

        // Warm 4 hot decode experts [0, 1, 2, 3] into Protected.
        for _ in 0..3 {
            let w = cache
                .plan_step_waves_with_phase(&[0, 1, 2, 3], 1, 4, ep, StepPhase::DecodeOrVerify)
                .unwrap();
            ep = w.last().unwrap().wave_epoch + 1;
            cache.advance_completed_epoch(ep - 1);
        }
        for eid in 0..4 {
            assert!(cache.is_protected(eid));
        }

        // Seed Probation expert 5 that will be a Wave-0 hit inside W_tail!
        assert!(cache.seed_probation(5).unwrap().is_some());
        assert!(!cache.is_protected(5));

        // FinalPrefillChunk: num_tokens = 12, top_k = 4, U_prob = 16 - 4 = 12 -> W_tail = 3 rows (rows 9, 10, 11).
        // Rows 0..9: non-tail misses 10..45 (with expert 12 appearing repeatedly to test freq tiebreak).
        // Rows 9..12 (tail): Wave-0 hit 5 + tail misses [50, 51, 52, 53, 54, 55, 56, 57].
        let mut topk_ids = Vec::with_capacity(12 * 4);
        for row in 0..9u32 {
            let base = 10 + row * 3;
            topk_ids.extend_from_slice(&[base, base + 1, base + 2, if row < 4 { 12 } else { 0 }]);
        }
        // Tail rows 9, 10, 11:
        topk_ids.extend_from_slice(&[5, 50, 51, 52]);
        topk_ids.extend_from_slice(&[0, 53, 54, 55]);
        topk_ids.extend_from_slice(&[1, 56, 57, 50]);

        let waves = cache
            .plan_step_waves_with_phase(&topk_ids, 12, 4, ep, StepPhase::FinalPrefillChunk)
            .unwrap();
        assert!(waves.len() >= 3);
        assert_cache_invariants(&cache);

        // Verify every assignment in topk_ids is covered exactly once and active_pairs are sorted.
        let mut covered = vec![0usize; topk_ids.len()];
        for w in &waves {
            assert!(w.active_pairs.windows(2).all(|p| p[0].0 < p[1].0));
            let (slots, _) = w.remap_topk_ids(&topk_ids, 64);
            for (i, &s) in slots.iter().enumerate() {
                if s != SLOT_ABSENT {
                    covered[i] += 1;
                }
            }
        }
        assert!(covered.iter().all(|&c| c == 1));

        // 1. All 4 Protected decode experts MUST remain resident and Protected.
        for eid in 0..4 {
            assert!(cache.is_protected(eid), "Protected expert {eid} evicted!");
        }
        // 2. Wave-0 tail hit (expert 5) MUST remain resident in Probation with refreshed last_touch.
        let slot5 = cache
            .slot_of(5)
            .expect("Wave-0 tail hit expert 5 must survive FinalPrefillChunk");
        assert!(!cache.is_protected(5));
        assert!(cache.meta[slot5 as usize].last_touch > 0);

        // 3. All 8 tail misses [50..57] MUST remain resident in Probation for Decode Token 1!
        for tail_eid in 50u32..=57 {
            assert!(
                cache.slot_of(tail_eid).is_some(),
                "prompt-tail expert {tail_eid} must stay resident after FinalPrefillChunk"
            );
            assert!(!cache.is_protected(tail_eid));
        }

        // Contrast: IntermediatePrefillScan sorts misses by expert_id, so low-numbered prompt-tail
        // experts [6, 7, 8, 9] would be evicted by high-numbered non-tail experts [40..55].
        let mut scan_cache = MoeLayerCache::new(64, 8).unwrap();
        let mut scan_topk = Vec::new();
        for row in 0..6u32 {
            let b = 20 + row * 4;
            scan_topk.extend_from_slice(&[b, b + 1, b + 2, b + 3]);
        }
        scan_topk.extend_from_slice(&[6, 7, 8, 9]); // low-ID prompt tail!
        let _ = scan_cache
            .plan_step_waves_with_phase(&scan_topk, 7, 4, 1, StepPhase::IntermediatePrefillScan)
            .unwrap();
        assert!(
            scan_cache.slot_of(6).is_none(),
            "IntermediatePrefillScan evicts low-ID tail expert"
        );

        let mut final_cache = MoeLayerCache::new(64, 8).unwrap();
        let _ = final_cache
            .plan_step_waves_with_phase(&scan_topk, 7, 4, 1, StepPhase::FinalPrefillChunk)
            .unwrap();
        for tail_eid in 6u32..=9 {
            assert!(
                final_cache.slot_of(tail_eid).is_some(),
                "FinalPrefillChunk keeps low-ID prompt-tail expert {tail_eid} resident"
            );
        }
    }

    #[test]
    fn lookahead_probation_claim_rules_last_touch_zero_and_rollback() {
        let mut cache = MoeLayerCache::new(32, 6).unwrap();

        // Warm 2 Protected experts [0, 1] (protected_limit = 4).
        for ep in 1..=2 {
            let _ = cache
                .plan_step_waves_with_phase(&[0, 1], 1, 2, ep, StepPhase::DecodeOrVerify)
                .unwrap();
            cache.advance_completed_epoch(ep);
        }
        assert!(cache.is_protected(0));
        assert!(cache.is_protected(1));

        // Load 2 Probation experts [2, 3] and keep them pinned at epoch 3 (completed=2).
        let _ = cache
            .plan_step_waves_with_phase(&[2, 3], 1, 2, 3, StepPhase::IntermediatePrefillScan)
            .unwrap();
        // Now 2 slots are Protected (0,1), 2 slots are pinned Probation (2,3), 2 slots are FREE!

        // Claim lookahead for [0 (already resident), 99 (oob), 10, 11, 12, 10 (dup)] with limit=4:
        // Only the 2 free unpinned slots are eligible!
        let claim1 = cache.claim_lookahead_probation(&[0, 99, 10, 11, 12, 10], 4);
        assert_eq!(claim1.len(), 2);
        assert_eq!(claim1.expert_ids(), vec![10, 11]);
        for &(eid, slot) in claim1.loads() {
            assert_eq!(cache.slot_of(eid), Some(slot));
            assert!(!cache.is_protected(eid));
            assert_eq!(cache.meta[slot as usize].freq, 0);
            assert_eq!(cache.meta[slot as usize].last_touch, 0);
            assert_eq!(cache.pin_epoch[slot as usize], 0);
        }
        // Protected [0, 1] and pinned [2, 3] remain untouched.
        assert!(cache.is_protected(0) && cache.is_protected(1));
        assert!(cache.slot_of(2).is_some() && cache.slot_of(3).is_some());
        assert_cache_invariants(&cache);

        // False-positive lookahead [10, 11] (last_touch=0) must be evicted BEFORE
        // genuinely used Probation [2, 3] (last_touch >= 1) once [2, 3] unpin!
        cache.advance_completed_epoch(3);
        let w = cache
            .plan_step_waves_with_phase(&[10, 20], 1, 2, 4, StepPhase::IntermediatePrefillScan)
            .unwrap();
        // 10 was a TRUE positive hit -> Wave 0 hit, refreshed last_touch > 0!
        // 20 is a miss -> Wave 1 evicts false-positive 11 (last_touch == 0), NOT 2 or 3!
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].active_pairs.len(), 1);
        assert_eq!(w[0].active_pairs[0].0, 10);
        assert!(
            cache.slot_of(11).is_none(),
            "false-positive 11 evicted first"
        );
        assert!(cache.slot_of(10).is_some(), "true-positive 10 survived");
        assert!(cache.slot_of(2).is_some() && cache.slot_of(3).is_some());
        assert!(cache.meta[cache.slot_of(10).unwrap() as usize].last_touch > 0);
        assert_cache_invariants(&cache);

        // Also ensure freq > 0 Probation slots are never evicted by lookahead.
        cache.advance_completed_epoch(w.last().unwrap().wave_epoch);
        let slot2 = cache.slot_of(2).unwrap() as usize;
        let slot3 = cache.slot_of(3).unwrap() as usize;
        let slot10 = cache.slot_of(10).unwrap() as usize;
        cache.meta[slot2].freq = 1;
        cache.meta[slot3].freq = 1;
        cache.meta[slot10].freq = 1;
        // Only slot holding expert 20 has tier=Probation, freq=0, unpinned -> limit=4 claims at most 1!
        let claim2 = cache.claim_lookahead_probation(&[21, 22, 23, 24], 4);
        assert_eq!(claim2.expert_ids(), vec![21]);
        assert!(
            cache.slot_of(2).is_some() && cache.slot_of(3).is_some() && cache.slot_of(10).is_some()
        );
        assert_eq!(cache.rollback_unverified_pairs(&claim2.loads), 1);
        assert_eq!(cache.slot_of(21), None);
        assert_cache_invariants(&cache);
    }

    #[test]
    fn hotset_v2_sorted_mass_concave_water_filling_and_fail_open_controls() {
        let base =
            std::env::temp_dir().join(format!("genie-hotset-v2-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let path = base.join(EXPERT_HOTSET_FILENAME);

        // 1. Export full E-length normalized descending sorted_mass from MoeLayerCache.
        let mut c0 = MoeLayerCache::new(8, 4).unwrap();
        let mut c1 = MoeLayerCache::new(8, 4).unwrap();
        // Layer 0: heavily concentrated on experts 0 and 1 (top_k = 2).
        for ep in 1..=10 {
            let _ = c0
                .plan_step_waves_with_phase(&[0, 1], 1, 2, ep, StepPhase::DecodeOrVerify)
                .unwrap();
            c0.advance_completed_epoch(ep);
        }
        // Layer 1: uniform across all 8 experts (top_k = 2).
        let _ = c1
            .plan_step_waves_with_phase(
                &[0, 1, 2, 3, 4, 5, 6, 7],
                4,
                2,
                1,
                StepPhase::DecodeOrVerify,
            )
            .unwrap();
        let lh0 = c0.export_layer_hotset(0, 2);
        assert_eq!(lh0.sorted_mass.len(), 8);
        assert!((lh0.sorted_mass[0] - 1.0).abs() < 1e-5);
        assert!((lh0.sorted_mass[1] - 1.0).abs() < 1e-5);
        assert!(lh0.sorted_mass[2..].iter().all(|&v| v == 0.0));

        let lh1 = c1.export_layer_hotset(1, 2);
        assert_eq!(lh1.sorted_mass.len(), 8);
        assert!(lh1.sorted_mass.iter().all(|&v| (v - 0.25).abs() < 1e-5));

        let profile_v2 = ExpertHotsetProfile::from_caches_with_top_k("sha-v2", &[c0, c1], &[2, 2]);
        assert_eq!(profile_v2.version, 2);
        profile_v2.save_atomic(&path).unwrap();
        let loaded_v2 = ExpertHotsetProfile::load_validated_with_top_k(&path, "sha-v2", 2, 8, 2)
            .expect("v2 profile roundtrips cleanly");
        assert_eq!(loaded_v2, profile_v2);

        // 2. Concave marginal-miss-bytes water-filling allocates extra slots to Layer 1
        //    (which still has pi = 0.25 at slot 2..7) rather than Layer 0 (already 0.0 miss mass after top_k=2)!
        let specs = uniform_specs(2, 8, 2, MIB);
        let budget = 8 * MIB; // 4 baseline slots (2 each) + 4 extra slots
        let concave_slots = distribute_layer_slots_with_hotset(&specs, budget, Some(&loaded_v2));
        let uniform_slots = distribute_layer_slots(&specs, budget);
        assert_eq!(uniform_slots, vec![4, 4]);
        assert_eq!(concave_slots, vec![2, 6]);

        // Under ample budget covering all 16 slots, trailing zeros in Layer 0 still fill to 8 each!
        let full_slots = distribute_layer_slots_with_hotset(&specs, 16 * MIB, Some(&loaded_v2));
        assert_eq!(full_slots, vec![8, 8]);

        // 3. Backward-compatible v1 JSON (version=1, no sorted_mass field) loads cleanly
        //    and degrades identically to distribute_layer_slots.
        let v1_json = r#"{
            "version": 1,
            "weights_digest": "sha-v2",
            "num_layers": 2,
            "num_experts": 8,
            "layers": [
                { "layer": 0, "hot_experts": [0, 1] },
                { "layer": 1, "hot_experts": [2, 3] }
            ]
        }"#;
        std::fs::write(&path, v1_json).unwrap();
        let loaded_v1 = ExpertHotsetProfile::load_validated_with_top_k(&path, "sha-v2", 2, 8, 2)
            .expect("v1 JSON must load cleanly");
        assert_eq!(loaded_v1.version, 1);
        assert!(loaded_v1.layers.iter().all(|l| l.sorted_mass.is_empty()));
        assert_eq!(
            distribute_layer_slots_with_hotset(&specs, budget, Some(&loaded_v1)),
            uniform_slots
        );
        assert_eq!(
            distribute_layer_slots_with_hotset(&specs, budget, None),
            uniform_slots
        );

        // 4. Fail-open negative controls on sorted_mass and schema version.
        let bad_cases = [
            // version 0
            r#"{"version":0,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[]}"#,
            // version 3
            r#"{"version":3,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[]}"#,
            // negative probability
            r#"{"version":2,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[{"layer":0,"hot_experts":[0],"sorted_mass":[0.5,0.2,0.0,-0.01]}]}"#,
            // probability > 1.0 + 1e-4
            r#"{"version":2,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[{"layer":0,"hot_experts":[0],"sorted_mass":[1.01,0.5,0.0,0.0]}]}"#,
            // unsorted sorted_mass
            r#"{"version":2,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[{"layer":0,"hot_experts":[0],"sorted_mass":[0.4,0.5,0.1,0.0]}]}"#,
            // wrong length (3 != 4)
            r#"{"version":2,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[{"layer":0,"hot_experts":[0],"sorted_mass":[0.5,0.3,0.2]}]}"#,
            // sum > top_k (2.0) + 1e-2 -> sum = 2.5
            r#"{"version":2,"weights_digest":"sha-v2","num_layers":1,"num_experts":4,"layers":[{"layer":0,"hot_experts":[0],"sorted_mass":[0.8,0.7,0.6,0.4]}]}"#,
        ];
        for (idx, payload) in bad_cases.iter().enumerate() {
            std::fs::write(&path, payload).unwrap();
            assert!(
                ExpertHotsetProfile::load_validated_with_top_k(&path, "sha-v2", 1, 4, 2).is_none(),
                "negative control #{idx} must fail open"
            );
        }

        // Direct in-memory NaN / Inf checks on validator helper.
        assert!(!is_valid_sorted_mass(
            &[f32::NAN, 0.5, 0.0, 0.0],
            4,
            Some(2)
        ));
        assert!(!is_valid_sorted_mass(
            &[f32::INFINITY, 0.5, 0.0, 0.0],
            4,
            Some(2)
        ));
        assert!(!is_valid_sorted_mass(
            &[0.5, f32::NEG_INFINITY, 0.0, 0.0],
            4,
            Some(2)
        ));

        // 5. Oversized (> 64 MiB) sparse file negative control must fail open without OOM.
        let oversized_path = base.join("oversized-hotset.json");
        {
            let file = std::fs::File::create(&oversized_path).unwrap();
            file.set_len(MAX_HOTSET_FILE_BYTES + 1).unwrap();
        }
        assert!(
            ExpertHotsetProfile::load_validated_with_top_k(&oversized_path, "sha-v2", 1, 4, 2)
                .is_none(),
            "oversized (> 64 MiB) hotset file must fail open"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn identity_slot_tail_completion_fires_on_100_percent_hit_step() {
        // Seed 6 of 8 experts via probation (leaving 2 <= top_k = 2 absent).
        // A 100%-hit step must still emit the 2 tail loads at dst_slot = eid
        // so the layer reaches full residency instead of stalling unpromoted.
        let mut cache = MoeLayerCache::new(8, 8).unwrap();
        for eid in 0..6u32 {
            assert_eq!(cache.seed_probation(eid).unwrap(), Some(eid));
        }
        assert!(!cache.is_fully_resident());

        let waves = cache
            .plan_step_waves_with_phase(&[0, 1], 1, 2, 1, StepPhase::DecodeOrVerify)
            .unwrap();
        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0].active_pairs, vec![(0, 0), (1, 1)]);
        assert_eq!(waves[0].loads, vec![(6, 6), (7, 7)]);
        assert!(!waves[0].requires_fence_before_load);
        assert_eq!(waves[0].wait_epoch, 0);
        assert!(cache.is_fully_resident());
    }

    #[test]
    fn identity_slot_amortized_hydration_converges_above_half_and_stays_lazy_below_half() {
        // Below 50% residency (5 of 16, remaining = 11 > top_k = 4): a 100%-hit step
        // must NOT hydrate cold experts so narrow 1-turn prompts keep lazy RAM savings.
        let mut cache = MoeLayerCache::new(16, 16).unwrap();
        for eid in 0..5u32 {
            assert_eq!(cache.seed_probation(eid).unwrap(), Some(eid));
        }
        let w_lazy = cache
            .plan_step_waves_with_phase(&[0, 1, 2, 3], 1, 4, 1, StepPhase::DecodeOrVerify)
            .unwrap();
        assert_eq!(w_lazy.len(), 1);
        assert!(w_lazy[0].loads.is_empty());
        assert_eq!(cache.resident_count(), 5);

        // Once >= 50% resident (10 of 16, remaining = 6 > top_k = 4): consecutive
        // 100%-hit steps drain up to `top_k` absent experts per step until promoted.
        for eid in 5..10u32 {
            assert_eq!(cache.seed_probation(eid).unwrap(), Some(eid));
        }
        cache.advance_completed_epoch(1);

        let w_step1 = cache
            .plan_step_waves_with_phase(&[0, 1, 2, 3], 1, 4, 2, StepPhase::DecodeOrVerify)
            .unwrap();
        assert_eq!(w_step1.len(), 1);
        assert_eq!(
            w_step1[0].loads,
            vec![(10, 10), (11, 11), (12, 12), (13, 13)]
        );
        assert_eq!(cache.resident_count(), 14);
        assert!(!cache.is_fully_resident());

        cache.advance_completed_epoch(2);
        let w_step2 = cache
            .plan_step_waves_with_phase(&[0, 1, 2, 3], 1, 4, 3, StepPhase::DecodeOrVerify)
            .unwrap();
        assert_eq!(w_step2.len(), 1);
        assert_eq!(w_step2[0].loads, vec![(14, 14), (15, 15)]);
        assert_eq!(cache.resident_count(), 16);
        assert!(cache.is_fully_resident());
    }

    #[test]
    fn slot_distributors_handle_unvalidated_specs_without_panicking() {
        let bad_specs = vec![
            LayerExpertSpec {
                num_experts: 2,
                top_k: 4, // invalid: top_k > num_experts
                bytes_per_expert: 0,
                visit_weight: 0,
            },
            LayerExpertSpec {
                num_experts: 4,
                top_k: 2,
                bytes_per_expert: MIB,
                visit_weight: 1,
            },
        ];
        assert_eq!(distribute_layer_slots(&bad_specs, 10 * MIB), vec![2, 4]);
        let profile = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: "d".to_string(),
            num_layers: 2,
            num_experts: 4,
            layers: vec![LayerHotset {
                layer: 1,
                hot_experts: vec![0, 1, 2, 3],
                sorted_mass: vec![0.9, 0.7, 0.3, 0.1],
            }],
        };
        assert_eq!(
            distribute_layer_slots_with_hotset(&bad_specs, 10 * MIB, Some(&profile)),
            vec![2, 4]
        );
        assert!(hotset_mass_knee_slots(
            &bad_specs,
            HotsetKneeInputs {
                profile: &profile,
                trunk_bytes: MIB,
                uma_bandwidth_bytes_per_sec: 400e9,
                nvme_bandwidth_bytes_per_sec: 6e9,
            }
        )
        .is_none());
    }

    #[test]
    fn static_full_resident_moe_fits_tracks_host_uma_and_policy() {
        let gib = 1024u64 * 1024 * 1024;
        let non_expert_and_kv = 6 * gib;
        let routed_experts = 47 * gib;
        let dflash2_bytes = 3 * gib;

        // 64 GiB host (static ceiling 38.4 GiB): 56 GiB > 38.4 GiB -> does not fit FullResident.
        assert!(!static_full_resident_moe_fits(
            48 * gib,
            64 * gib,
            ExpertResidencyPolicy::Auto,
            non_expert_and_kv,
            routed_experts,
            dflash2_bytes,
        ));
        // 128 GiB host (static ceiling 76.8 GiB): 56 GiB <= 76.8 GiB -> fits FullResident.
        assert!(static_full_resident_moe_fits(
            96 * gib,
            128 * gib,
            ExpertResidencyPolicy::Auto,
            non_expert_and_kv,
            routed_experts,
            dflash2_bytes,
        ));
        // 192 GiB host (static ceiling 115.2 GiB): fits FullResident.
        assert!(static_full_resident_moe_fits(
            144 * gib,
            192 * gib,
            ExpertResidencyPolicy::Auto,
            non_expert_and_kv,
            routed_experts,
            dflash2_bytes,
        ));
        // Explicit CappedBytes below routed_experts forces streaming -> false even on 192 GiB.
        assert!(!static_full_resident_moe_fits(
            144 * gib,
            192 * gib,
            ExpertResidencyPolicy::CappedBytes((24 * gib) as usize),
            non_expert_and_kv,
            routed_experts,
            dflash2_bytes,
        ));
        // ForceResident uses safe_budget (not anon_ceil): 96 GiB host has safe_budget ~61.9 GiB,
        // anon_ceil 57.6 GiB; a 59 GiB payload fits under ForceResident but not Auto.
        assert!(!static_full_resident_moe_fits(
            72 * gib,
            96 * gib,
            ExpertResidencyPolicy::Auto,
            9 * gib,
            routed_experts,
            dflash2_bytes,
        ));
        assert!(static_full_resident_moe_fits(
            72 * gib,
            96 * gib,
            ExpertResidencyPolicy::ForceResident,
            9 * gib,
            routed_experts,
            dflash2_bytes,
        ));
    }
}
