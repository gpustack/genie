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
pub const EXPERT_HOTSET_VERSION: u32 = 1;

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
    /// Automatically keep experts full-resident when they fit within usable
    /// UMA, or stream with a conservative 60% host-RAM ceiling otherwise.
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

/// Plan MoE expert residency and per-layer slot budgets from UMA headroom.
///
/// Computes `usable_uma_bytes = min(recommended_max_working_set_bytes, 3/4 * total_uma_bytes)`.
/// - [`ExpertResidencyPolicy::ForceResident`] always returns [`ExpertResidencyMode::FullResident`].
/// - [`ExpertResidencyPolicy::Auto`] returns [`ExpertResidencyMode::FullResident`] when all
///   routed experts fit inside `usable_uma_bytes - fixed_non_expert_bytes`; otherwise switches
///   to [`ExpertResidencyMode::Streamed`] under a conservative `3/5` (60%) host-RAM ceiling.
/// - [`ExpertResidencyPolicy::CappedBytes`] plans [`ExpertResidencyMode::Streamed`] with
///   `total_pool_bytes + shared_staging_bytes <= min(cap, usable_uma_bytes - fixed_non_expert_bytes)`.
pub fn plan_moe_residency(inputs: &UmaResidencyInputs) -> Result<UmaResidencyPlan, MoeCacheError> {
    if inputs.layer_specs.is_empty() {
        return Err(MoeCacheError::InvalidConfig(
            "layer_specs must be non-empty".to_string(),
        ));
    }

    let mut total_expert_bytes = 0usize;
    let mut min_expert_bytes = 0usize;
    let mut total_experts = 0usize;
    for (idx, spec) in inputs.layer_specs.iter().enumerate() {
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

/// Water-filling visit-weighted slot distribution honoring
/// `top_k <= slots[l] <= num_experts` and tie-breaking in
/// [`LoopSchedule::expert_residency_order`] (descending `visit_weight`,
/// ascending layer index).
fn distribute_layer_slots(specs: &[LayerExpertSpec], pool_budget_bytes: usize) -> Vec<usize> {
    let num_layers = specs.len();
    let mut slots: Vec<usize> = specs.iter().map(|s| s.top_k).collect();
    let min_bytes: usize = specs
        .iter()
        .map(|s| s.top_k.saturating_mul(s.bytes_per_expert))
        .fold(0usize, usize::saturating_add);
    let mut remaining_bytes = pool_budget_bytes.saturating_sub(min_bytes);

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
            let cap = spec.num_experts - slots[idx];
            if cap > 0 && spec.bytes_per_expert <= remaining_bytes {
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
            let cap = spec.num_experts - slots[idx];
            if cap == 0 || spec.bytes_per_expert > remaining_bytes {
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
            if slots[idx] < spec.num_experts && spec.bytes_per_expert <= remaining_bytes {
                slots[idx] += 1;
                remaining_bytes -= spec.bytes_per_expert;
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
    }

    slots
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

        Ok(Self {
            num_experts,
            slot_count,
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
        })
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

    /// Seed `expert_id` into a free GPU slot strictly inside the `Probation` zone
    /// (`freq = 0`, unpinned) so prewarmed experts promote on their first real hit
    /// yet evict cleanly under domain shift without sticking in `Protected`.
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
        let Some(free_slot) = self.slot_to_expert.iter().position(Option::is_none) else {
            return Ok(None);
        };

        self.slot_table[eid] = free_slot as u32;
        self.slot_to_expert[free_slot] = Some(expert_id);
        self.resident_count += 1;
        self.access_clock = self.access_clock.wrapping_add(1);
        self.meta[free_slot] = SlotMeta {
            tier: SlotTier::Probation,
            freq: 0,
            last_touch: self.access_clock,
        };
        self.pin_epoch[free_slot] = 0;
        Ok(Some(free_slot as u32))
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
        self.record_routing_observation(topk_ids, num_tokens);
        unique_experts.sort_unstable();
        unique_experts.dedup();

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

        // Mark all Wave 0 hit slots so promotions within the same step never
        // demote a sibling hit from the same step.
        let mut hit_slot_mask = vec![false; self.slot_count];
        for &(_, slot) in &hits {
            hit_slot_mask[slot as usize] = true;
        }

        // Fast 100%-hit path: pin hits at next_epoch, update hotness, return 1 wave.
        if misses.is_empty() {
            for &(_, slot) in &hits {
                self.touch_hit(slot as usize, is_scan, &hit_slot_mask);
                self.pin_epoch[slot as usize] = self.pin_epoch[slot as usize].max(next_epoch);
            }
            return Ok(vec![StreamedWavePlan {
                loads: Vec::new(),
                active_pairs: hits,
                wave_epoch: next_epoch,
                requires_fence_before_load: false,
                wait_epoch: 0,
            }]);
        }

        let mut waves = Vec::new();
        let mut wave_epoch = next_epoch;
        let step_base_epoch = next_epoch;
        let mut effective_completed_epoch = self.completed_epoch;

        // Wave 0: execute all resident hits first so NVMe miss loads can overlap.
        if !hits.is_empty() {
            for &(_, slot) in &hits {
                self.touch_hit(slot as usize, is_scan, &hit_slot_mask);
                self.pin_epoch[slot as usize] = self.pin_epoch[slot as usize].max(wave_epoch);
            }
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

        let mut remaining_misses = misses.as_slice();
        while !remaining_misses.is_empty() {
            let wave_capacity =
                self.choose_miss_wave_capacity(is_scan, effective_completed_epoch, step_base_epoch);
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
                );
                locked[victim] = true;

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

        Ok(waves)
    }

    fn touch_hit(&mut self, slot: usize, is_scan: bool, current_hit_mask: &[bool]) {
        self.access_clock = self.access_clock.wrapping_add(1);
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
    ) -> usize {
        let mut unpinned_total = 0usize;
        let mut unpinned_non_protected = 0usize;
        let mut total_non_protected = 0usize;
        let mut older_pinned = 0usize;

        for s in 0..self.slot_count {
            let unpinned = self.pin_epoch[s] <= effective_completed_epoch;
            let non_prot = self.is_non_protected(s);
            if unpinned {
                unpinned_total += 1;
                if non_prot {
                    unpinned_non_protected += 1;
                }
            } else if self.pin_epoch[s] < step_base_epoch {
                older_pinned += 1;
            }
            if non_prot {
                total_non_protected += 1;
            }
        }

        if is_scan {
            if unpinned_non_protected > 0 {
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

            let key = if is_empty && unpinned {
                (0u8, 0u8, 0u64, 0u8, 0u64, s)
            } else if unpinned && is_protected_rank == 0 {
                (1u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
            } else if is_scan {
                if is_protected_rank == 0 {
                    // Pinned Probation beats any Protected slot during a scan so
                    // hot decode experts are never evicted by a prefill flood.
                    (2u8, 0u8, pin, meta.freq, meta.last_touch, s)
                } else if unpinned {
                    (3u8, 0u8, 0u64, meta.freq, meta.last_touch, s)
                } else {
                    (4u8, 0u8, pin, meta.freq, meta.last_touch, s)
                }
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

    fn record_routing_observation(&mut self, topk_ids: &[u32], num_tokens: usize) {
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
        self.access_clock = self.access_clock.wrapping_add(1);
        self.meta[slot] = SlotMeta {
            tier: SlotTier::Probation,
            freq: 0,
            last_touch: self.access_clock,
        };
        self.pin_epoch[slot] = wave_epoch;
    }
}

/// Ranked hot routed-expert IDs for one streamed MoE layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerHotset {
    /// Zero-based streamed MoE layer index.
    pub layer: usize,
    /// Expert IDs ordered from hottest to coldest.
    pub hot_experts: Vec<u32>,
}

/// Persisted streamed-MoE hot-expert profile used to prewarm probation slots at startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertHotsetProfile {
    /// Schema version ([`EXPERT_HOTSET_VERSION`]).
    pub version: u32,
    /// Checkpoint weight digest binding this profile to one exact weights set.
    pub weights_digest: String,
    /// Number of streamed MoE layers expected by the model.
    pub num_layers: usize,
    /// Number of routed experts per MoE layer.
    pub num_experts: usize,
    /// Per-layer ranked hot expert lists.
    pub layers: Vec<LayerHotset>,
}

impl ExpertHotsetProfile {
    /// Snapshot ranked hot experts from every streamed layer cache (capped at
    /// each layer's resident slot count).
    pub fn from_caches(weights_digest: impl Into<String>, caches: &[MoeLayerCache]) -> Self {
        let num_layers = caches.len();
        let num_experts = caches.first().map_or(0, MoeLayerCache::num_experts);
        let layers = caches
            .iter()
            .enumerate()
            .map(|(layer, cache)| LayerHotset {
                layer,
                hot_experts: cache.ranked_hot_experts(cache.slot_count()),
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

    /// Load and validate a persisted hotset profile fail-open.
    ///
    /// Returns `None` on missing/unreadable files, oversized or malformed JSON,
    /// schema/digest/geometry mismatch, duplicate layer indices, or out-of-range
    /// expert IDs. Deduplicates `hot_experts` per layer while preserving rank order.
    pub fn load_validated(
        path: &Path,
        expected_weights_digest: &str,
        expected_num_layers: usize,
        expected_num_experts: usize,
    ) -> Option<Self> {
        if expected_num_layers == 0 || expected_num_experts == 0 {
            return None;
        }
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() || meta.len() > MAX_HOTSET_FILE_BYTES {
            return None;
        }
        let bytes = std::fs::read(path).ok()?;
        let mut profile: Self = serde_json::from_slice(&bytes).ok()?;
        if profile.version != EXPERT_HOTSET_VERSION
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
            .plan_step_waves_with_tokens(&[10, 3, 10, 7, 3, 2], 4, ep, false)
            .unwrap();
        ep = w.last().unwrap().wave_epoch + 1;
        cache.advance_completed_epoch(ep - 1);
        assert_eq!(cache.routed_tokens(), 4);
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
                .plan_step_waves_with_tokens(
                    &[42; 32],
                    HOTSET_DECAY_INTERVAL_TOKENS as usize,
                    ep,
                    false,
                )
                .unwrap();
            ep = w.last().unwrap().wave_epoch + 1;
            cache.advance_completed_epoch(ep - 1);
        }
        assert_eq!(
            cache.routed_tokens(),
            4 + 100 + 3 * HOTSET_DECAY_INTERVAL_TOKENS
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
                },
                LayerHotset {
                    layer: 0,
                    hot_experts: vec![3, 4],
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
}
