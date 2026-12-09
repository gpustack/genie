//! Host dispatch wrappers and shared GPU metadata layout for single-threadgroup
//! speculative draft tree selection (`nn_draft_select_tree.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{Buffer, Device, Encoder, GpuError};

/// Threadgroup size for `draft_select_tree_gpu` (1 simdgroup = 32 threads).
pub const DRAFT_SELECT_TG_THREADS: usize = 32;

/// Library stem for the portable Metal 3.1 draft tree selector (`genie.metallib`).
pub const DRAFT_SELECT_TREE_KERNEL_STEM: &str = "nn_draft_select_tree";

/// MSL entry point compiled from `nn_draft_select_tree.metal`.
pub const DRAFT_SELECT_TREE_KERNEL: &str = "draft_select_tree_gpu";

/// Cross-lane pooled verify row budget & tree compaction entry point in `nn_draft_select_tree.metal`.
pub const DRAFT_SELECT_TREE_POOL_ROWS_KERNEL: &str = "draft_select_tree_pool_rows";

/// Every MSL entry point compiled from `nn_draft_select_tree.metal`.
pub const DRAFT_SELECT_TREE_KERNELS: &[&str] =
    &[DRAFT_SELECT_TREE_KERNEL, DRAFT_SELECT_TREE_POOL_ROWS_KERNEL];

/// Maximum concurrent lanes supported by `draft_select_tree_pool_rows`.
pub const DRAFT_SELECT_POOL_MAX_LANES: usize = 8;

/// Maximum pooled verify rows supported by `draft_select_tree_pool_rows`.
pub const DRAFT_SELECT_POOL_MAX_TOTAL_ROWS: usize = 32;

/// Serialized byte size of [`DraftSelectPoolParams`] (exact 272 bytes).
pub const DRAFT_SELECT_POOL_PARAMS_BYTES: usize = 272;

/// Pool flag bit 0 (`1`): compact and remap `SpecTreeRejectMeta` in-place when pruning.
pub const DRAFT_SELECT_POOL_FLAG_EMIT_SPEC_META: u32 = 1;

/// Pool flag bit 1 (`2`): write packed contiguous verify tokens and `(offset, width)` metadata.
pub const DRAFT_SELECT_POOL_FLAG_WRITE_PACKED: u32 = 2;

/// Maximum tree width (`1` root anchor + up to `15` drafted nodes).
pub const DRAFT_SELECT_MAX_WIDTH: usize = 16;

/// Maximum drafted nodes per lane (`DRAFT_SELECT_MAX_WIDTH - 1`).
pub const DRAFT_SELECT_MAX_NODES: usize = 15;

/// Maximum proposal positions per lane.
pub const DRAFT_SELECT_MAX_POSITIONS: usize = 15;

/// Maximum selector candidates per position.
pub const DRAFT_SELECT_MAX_TOP_K: usize = 16;

/// Maximum children expanded per parent node.
pub const DRAFT_SELECT_MAX_CHILDREN: usize = 4;

/// Number of proposal positions modeled by logistic acceptance calibration.
pub const DRAFT_SELECT_CALIBRATION_POSITIONS: usize = 7;

/// Depth buckets in the suffix-lookup conditional acceptance rate table.
pub const DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS: usize = 6;

/// Agreement classes (`Top`, `Candidate`, `Absent`, `Unknown`) per depth bucket.
pub const DRAFT_SELECT_LOOKUP_AGREEMENTS: usize = 4;

/// Maximum sparse candidates per tree row in `SpecTreeRejectMeta`.
pub const DRAFT_SELECT_MAX_SPEC_CANDS: usize = 32;

/// Flag bit 0 (`1`): deterministic pre-sampling estimates (no Gumbel/random draw).
pub const DRAFT_SELECT_FLAG_DETERMINISTIC_ESTIMATES: u32 = 1;
/// Flag bit 1 (`2`): linear-chain selection mode with step-0 suffix-lookup corroboration.
pub const DRAFT_SELECT_FLAG_LINEAR_CHAIN: u32 = 2;
/// Flag bit 2 (`4`): allow wide (`> slots`, up to `max_nodes`) suffix-lookup extension
/// in linear-chain mode when step 0 is corroborated by the drafter.
pub const DRAFT_SELECT_FLAG_ALLOW_WIDE_LOOKUP: u32 = 4;

/// Maximum EOS token IDs that can be masked per lane in `draft_select_tree_gpu`.
pub const DRAFT_SELECT_MAX_EOS_MASK: usize = 8;

/// Serialized byte size of one [`DraftSelectTreeLaneDesc`] entry (exact 304 bytes).
pub const DRAFT_SELECT_LANE_DESC_BYTES: usize = 304;

/// Byte offset of `cand_ids: [u32; 16 * 32]` inside one lane's [`SpecTreeRejectMeta`].
pub const SPEC_TREE_REJECT_META_CAND_IDS_OFFSET: usize = 0;

/// Byte offset of `cand_probs: [f32; 16 * 32]` inside one lane's [`SpecTreeRejectMeta`].
pub const SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET: usize = 2048;

/// Byte offset of `edge_meta: [[u32; 2]; 16]` inside one lane's [`SpecTreeRejectMeta`].
pub const SPEC_TREE_REJECT_META_EDGE_META_OFFSET: usize = 4096;

/// Byte offset of `row_meta: [[u32; 4]; 16]` inside one lane's [`SpecTreeRejectMeta`].
pub const SPEC_TREE_REJECT_META_ROW_META_OFFSET: usize = 4224;

/// Byte offset of `row_steps: [u64; 16]` inside one lane's [`SpecTreeRejectMeta`].
pub const SPEC_TREE_REJECT_META_ROW_STEPS_OFFSET: usize = 4480;

/// Total byte size of one lane's contiguous GPU [`SpecTreeRejectMeta`] region (`18 * 256`).
pub const SPEC_TREE_REJECT_META_BYTES: usize = 4608;

/// Collect all draft tree selector kernels for [`Device::open`].
pub fn required_draft_select_tree_kernels() -> Vec<&'static str> {
    DRAFT_SELECT_TREE_KERNELS.to_vec()
}

/// Softcap placement mode matching the selector scoring contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftSelectSoftcapMode {
    /// Apply `cap * tanh(unary / cap) + pair`.
    #[default]
    BeforeCorrection = 0,
    /// Apply `cap * tanh((unary + pair) / cap)`.
    AfterCorrection = 1,
}

/// Host-staged per-lane descriptor consumed by `draft_select_tree_gpu`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftSelectTreeLaneDesc {
    pub seed: u64,
    pub step_base: u64,
    pub anchor: u32,
    pub max_nodes: u32,
    pub slots: u32,
    pub top_k: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub sample_top_k: i32,
    pub softcap: f32,
    pub softcap_mode: DraftSelectSoftcapMode,
    pub calibration_slope: f32,
    pub calibration_intercepts: [f32; DRAFT_SELECT_CALIBRATION_POSITIONS],
    pub lookup_match_tokens: u32,
    pub lookup_len: u32,
    pub lookup_tokens: [u32; DRAFT_SELECT_MAX_NODES],
    pub lookup_rates: [[f32; DRAFT_SELECT_LOOKUP_AGREEMENTS]; DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS],
    /// Bit 0 (`1`): compute deterministic pre-sampling estimates (no Gumbel noise).
    pub flags: u32,
    /// Minimum calibrated marginal acceptance estimate `est[r]` required to retain
    /// trailing non-root nodes (`<= 0.0` disables pruning).
    pub marginal_cost_floor: f32,
    /// Minimum non-root drafted nodes retained when `marginal_cost_floor > 0.0`
    /// (`min_width = 1 + min(min_nodes, max_nodes)`).
    pub min_nodes: u32,
    /// Number of valid entries in `eos_mask_tokens` (`0..=DRAFT_SELECT_MAX_EOS_MASK`).
    pub eos_mask_count: u32,
    /// Optional EOS token IDs excluded from draft candidate selection and
    /// rejection-sampling probabilities when `--mask-eos-on-ignore-eos` is active.
    pub eos_mask_tokens: [u32; DRAFT_SELECT_MAX_EOS_MASK],
}

/// Derive the analytical marginal-acceptance pruning floor from measured verify step
/// latency: `d/dW [G(W) / C(W)] >= 0 <=> G'(W) >= (delta_cost_ms / step_cost_ms) * G(W)`.
#[inline]
pub fn compute_marginal_cost_floor(
    delta_cost_ms: f64,
    step_cost_ms: f64,
    expected_round_tokens: f64,
) -> f32 {
    if !delta_cost_ms.is_finite()
        || !step_cost_ms.is_finite()
        || !expected_round_tokens.is_finite()
        || delta_cost_ms <= 0.0
        || step_cost_ms <= 0.0
        || expected_round_tokens <= 0.0
    {
        return 0.0;
    }
    ((delta_cost_ms / step_cost_ms) * expected_round_tokens).clamp(0.0, 0.95) as f32
}

impl DraftSelectTreeLaneDesc {
    /// Analytical marginal-cost floor helper (`(delta_cost_ms / step_cost_ms) * expected_round_tokens`).
    #[inline]
    pub fn compute_marginal_cost_floor(
        delta_cost_ms: f64,
        step_cost_ms: f64,
        expected_round_tokens: f64,
    ) -> f32 {
        compute_marginal_cost_floor(delta_cost_ms, step_cost_ms, expected_round_tokens)
    }

    /// Construct a greedy (`temperature = 0`) per-lane tree descriptor.
    #[allow(clippy::too_many_arguments)]
    pub fn greedy(
        anchor: u32,
        max_nodes: usize,
        slots: usize,
        top_k: usize,
        calibration_slope: f32,
        calibration_intercepts: [f32; DRAFT_SELECT_CALIBRATION_POSITIONS],
    ) -> Self {
        Self {
            seed: 0,
            step_base: 0,
            anchor,
            max_nodes: max_nodes.min(DRAFT_SELECT_MAX_NODES) as u32,
            slots: slots.min(DRAFT_SELECT_MAX_POSITIONS) as u32,
            top_k: top_k.min(DRAFT_SELECT_MAX_TOP_K) as u32,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            sample_top_k: 0,
            softcap: 0.0,
            softcap_mode: DraftSelectSoftcapMode::BeforeCorrection,
            calibration_slope,
            calibration_intercepts,
            lookup_match_tokens: 0,
            lookup_len: 0,
            lookup_tokens: [0; DRAFT_SELECT_MAX_NODES],
            lookup_rates: [[0.0; DRAFT_SELECT_LOOKUP_AGREEMENTS];
                DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS],
            flags: 0,
            marginal_cost_floor: 0.0,
            min_nodes: 0,
            eos_mask_count: 0,
            eos_mask_tokens: [0; DRAFT_SELECT_MAX_EOS_MASK],
        }
    }

    /// Construct a stochastic (`temperature > 0`) per-lane tree descriptor.
    #[allow(clippy::too_many_arguments)]
    pub fn stochastic(
        anchor: u32,
        max_nodes: usize,
        slots: usize,
        top_k: usize,
        temperature: f32,
        sample_top_k: i32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        step_base: u64,
        calibration_slope: f32,
        calibration_intercepts: [f32; DRAFT_SELECT_CALIBRATION_POSITIONS],
    ) -> Self {
        Self {
            seed,
            step_base,
            anchor,
            max_nodes: max_nodes.min(DRAFT_SELECT_MAX_NODES) as u32,
            slots: slots.min(DRAFT_SELECT_MAX_POSITIONS) as u32,
            top_k: top_k.min(DRAFT_SELECT_MAX_TOP_K) as u32,
            temperature,
            top_p,
            min_p,
            sample_top_k,
            softcap: 0.0,
            softcap_mode: DraftSelectSoftcapMode::BeforeCorrection,
            calibration_slope,
            calibration_intercepts,
            lookup_match_tokens: 0,
            lookup_len: 0,
            lookup_tokens: [0; DRAFT_SELECT_MAX_NODES],
            lookup_rates: [[0.0; DRAFT_SELECT_LOOKUP_AGREEMENTS];
                DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS],
            flags: 0,
            marginal_cost_floor: 0.0,
            min_nodes: 0,
            eos_mask_count: 0,
            eos_mask_tokens: [0; DRAFT_SELECT_MAX_EOS_MASK],
        }
    }

    /// Attach optional tanh logit softcapping to selector edge scoring.
    pub fn with_softcap(mut self, softcap: Option<f32>, mode: DraftSelectSoftcapMode) -> Self {
        self.softcap = softcap.unwrap_or(0.0);
        self.softcap_mode = mode;
        self
    }

    /// Attach an optional suffix-lookup continuation chain and its `[6][4]`
    /// calibrated conditional acceptance rate table.
    pub fn with_lookup(
        mut self,
        match_tokens: usize,
        tokens: &[u32],
        rates: [[f32; DRAFT_SELECT_LOOKUP_AGREEMENTS]; DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS],
    ) -> Self {
        let len = tokens.len().min(DRAFT_SELECT_MAX_NODES);
        self.lookup_match_tokens = match_tokens.min(u32::MAX as usize) as u32;
        self.lookup_len = len as u32;
        self.lookup_tokens = [0; DRAFT_SELECT_MAX_NODES];
        self.lookup_tokens[..len].copy_from_slice(&tokens[..len]);
        self.lookup_rates = rates;
        self
    }

    /// Toggle deterministic pre-sampling estimates (`flags` bit 0).
    pub fn with_deterministic_estimates(mut self, deterministic: bool) -> Self {
        if deterministic {
            self.flags |= DRAFT_SELECT_FLAG_DETERMINISTIC_ESTIMATES;
        } else {
            self.flags &= !DRAFT_SELECT_FLAG_DETERMINISTIC_ESTIMATES;
        }
        self
    }

    /// Enable linear-chain selection mode (`flags` bit 1) with optional wide
    /// suffix-lookup corroboration (`flags` bit 2), emitting `verify_tokens` and
    /// the exact 4608-byte `SpecTreeRejectMeta` ABI without altering tree mode.
    pub fn with_linear_chain(mut self, linear_chain: bool, allow_wide_lookup: bool) -> Self {
        if linear_chain {
            self.flags |= DRAFT_SELECT_FLAG_LINEAR_CHAIN;
        } else {
            self.flags &= !DRAFT_SELECT_FLAG_LINEAR_CHAIN;
        }
        if allow_wide_lookup {
            self.flags |= DRAFT_SELECT_FLAG_ALLOW_WIDE_LOOKUP;
        } else {
            self.flags &= !DRAFT_SELECT_FLAG_ALLOW_WIDE_LOOKUP;
        }
        self
    }

    /// Configure GPU node-level marginal-cost row pruning (`marginal_cost_floor <= 0.0`
    /// disables pruning; `min_nodes` retains at least `min(min_nodes, max_nodes)`
    /// non-root drafted nodes).
    pub fn with_marginal_cost_pruning(
        mut self,
        marginal_cost_floor: f32,
        min_nodes: usize,
    ) -> Self {
        self.marginal_cost_floor = if marginal_cost_floor.is_finite() && marginal_cost_floor > 0.0 {
            marginal_cost_floor
        } else {
            0.0
        };
        self.min_nodes = min_nodes.min(DRAFT_SELECT_MAX_NODES) as u32;
        self
    }

    /// Mask up to `DRAFT_SELECT_MAX_EOS_MASK` EOS token IDs out of draft candidate
    /// selection so `SpecTreeRejectMeta` probabilities match an EOS-masked target
    /// sampler losslessly.
    pub fn with_eos_mask(mut self, eos_tokens: &[u32]) -> Self {
        let count = eos_tokens.len().min(DRAFT_SELECT_MAX_EOS_MASK);
        self.eos_mask_count = count as u32;
        self.eos_mask_tokens = [0; DRAFT_SELECT_MAX_EOS_MASK];
        self.eos_mask_tokens[..count].copy_from_slice(&eos_tokens[..count]);
        self
    }

    /// Serialize this lane descriptor into the exact 304-byte MSL layout.
    pub fn to_bytes(&self) -> [u8; DRAFT_SELECT_LANE_DESC_BYTES] {
        let mut out = [0u8; DRAFT_SELECT_LANE_DESC_BYTES];
        let mut off = 0usize;

        let mut push = |bytes: &[u8]| {
            out[off..off + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
        };

        push(&self.seed.to_le_bytes());
        push(&self.step_base.to_le_bytes());
        push(&self.anchor.to_le_bytes());
        push(&self.max_nodes.to_le_bytes());
        push(&self.slots.to_le_bytes());
        push(&self.top_k.to_le_bytes());
        push(&self.temperature.to_le_bytes());
        push(&self.top_p.to_le_bytes());
        push(&self.min_p.to_le_bytes());
        push(&self.sample_top_k.to_le_bytes());
        push(&self.softcap.to_le_bytes());
        push(&(self.softcap_mode as u32).to_le_bytes());
        push(&self.calibration_slope.to_le_bytes());
        for v in self.calibration_intercepts {
            push(&v.to_le_bytes());
        }
        push(&self.lookup_match_tokens.to_le_bytes());
        push(&self.lookup_len.to_le_bytes());
        for tok in self.lookup_tokens {
            push(&tok.to_le_bytes());
        }
        for row in self.lookup_rates {
            for r in row {
                push(&r.to_le_bytes());
            }
        }
        push(&self.flags.to_le_bytes());
        push(&self.marginal_cost_floor.to_le_bytes());
        push(&self.min_nodes.to_le_bytes());
        push(&self.eos_mask_count.to_le_bytes());
        for tok in self.eos_mask_tokens {
            push(&tok.to_le_bytes());
        }
        push(&0u32.to_le_bytes());
        debug_assert_eq!(off, DRAFT_SELECT_LANE_DESC_BYTES);
        out
    }
}

/// Serialize a batch of lane descriptors into contiguous bytes ready for device upload.
pub fn encode_lane_descs(descs: &[DraftSelectTreeLaneDesc]) -> Vec<u8> {
    let mut out = Vec::with_capacity(descs.len() * DRAFT_SELECT_LANE_DESC_BYTES);
    for desc in descs {
        out.extend_from_slice(&desc.to_bytes());
    }
    out
}

/// Packed GPU rejection-sampling metadata emitted per lane by `draft_select_tree_gpu`
/// and consumed directly by `sample_topk32_tree_reject` with zero CPU readback.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecTreeRejectMeta {
    /// Per-row distinct candidate token IDs `[16][32]`.
    pub cand_ids: [[u32; DRAFT_SELECT_MAX_SPEC_CANDS]; DRAFT_SELECT_MAX_WIDTH],
    /// Per-edge normalized conditional proposal probabilities `[16][32]`.
    pub cand_probs: [[f32; DRAFT_SELECT_MAX_SPEC_CANDS]; DRAFT_SELECT_MAX_WIDTH],
    /// Per-edge `(child_row, cand_slot)` descriptors `[16]`.
    pub edge_meta: [[u32; 2]; DRAFT_SELECT_MAX_WIDTH],
    /// Per-row `(num_cands, num_children, edge_offset, depth)` descriptors `[16]`.
    pub row_meta: [[u32; 4]; DRAFT_SELECT_MAX_WIDTH],
    /// Per-row RNG counters `step_base + depth` `[16]`.
    pub row_steps: [u64; DRAFT_SELECT_MAX_WIDTH],
}

impl SpecTreeRejectMeta {
    /// Byte offset of lane `lane` inside a multi-lane `spec_meta` GPU buffer.
    #[inline]
    pub const fn lane_byte_offset(lane: usize) -> usize {
        lane * SPEC_TREE_REJECT_META_BYTES
    }

    /// Decode one lane's 4608-byte `SpecTreeRejectMeta` slice read back from device memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GpuError> {
        if bytes.len() < SPEC_TREE_REJECT_META_BYTES {
            return Err(GpuError::Encode(format!(
                "SpecTreeRejectMeta slice holds {} bytes, need at least {SPEC_TREE_REJECT_META_BYTES}",
                bytes.len()
            )));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let read_f32 = |off: usize| -> f32 {
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let read_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };

        let mut cand_ids = [[0u32; DRAFT_SELECT_MAX_SPEC_CANDS]; DRAFT_SELECT_MAX_WIDTH];
        for (r, row) in cand_ids.iter_mut().enumerate() {
            for (c, dst) in row.iter_mut().enumerate() {
                let off = SPEC_TREE_REJECT_META_CAND_IDS_OFFSET
                    + (r * DRAFT_SELECT_MAX_SPEC_CANDS + c) * 4;
                *dst = read_u32(off);
            }
        }
        let mut cand_probs = [[0.0f32; DRAFT_SELECT_MAX_SPEC_CANDS]; DRAFT_SELECT_MAX_WIDTH];
        for (e, row) in cand_probs.iter_mut().enumerate() {
            for (c, dst) in row.iter_mut().enumerate() {
                let off = SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET
                    + (e * DRAFT_SELECT_MAX_SPEC_CANDS + c) * 4;
                *dst = read_f32(off);
            }
        }
        let mut edge_meta = [[0u32; 2]; DRAFT_SELECT_MAX_WIDTH];
        for (e, dst) in edge_meta.iter_mut().enumerate() {
            let off = SPEC_TREE_REJECT_META_EDGE_META_OFFSET + e * 8;
            dst[0] = read_u32(off);
            dst[1] = read_u32(off + 4);
        }
        let mut row_meta = [[0u32; 4]; DRAFT_SELECT_MAX_WIDTH];
        for (r, dst) in row_meta.iter_mut().enumerate() {
            let off = SPEC_TREE_REJECT_META_ROW_META_OFFSET + r * 16;
            dst[0] = read_u32(off);
            dst[1] = read_u32(off + 4);
            dst[2] = read_u32(off + 8);
            dst[3] = read_u32(off + 12);
        }
        let mut row_steps = [0u64; DRAFT_SELECT_MAX_WIDTH];
        for (r, dst) in row_steps.iter_mut().enumerate() {
            let off = SPEC_TREE_REJECT_META_ROW_STEPS_OFFSET + r * 8;
            *dst = read_u64(off);
        }
        Ok(Self {
            cand_ids,
            cand_probs,
            edge_meta,
            row_meta,
            row_steps,
        })
    }
}

/// Dispatch geometry for `draft_select_tree_gpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftSelectTreeShape {
    /// Number of parallel lanes (`>= 1`).
    pub lanes: usize,
    /// Per-lane position stride in `top_k_ids`, `unary`, and `pairs` (`0..=15`).
    pub positions_stride: usize,
    /// Per-position candidate stride in `top_k_ids`, `unary`, and `pairs` (`0..=16`).
    pub top_k_stride: usize,
    /// Whether to write per-lane [`SpecTreeRejectMeta`] into `spec_meta`.
    pub emit_spec_meta: bool,
}

impl DraftSelectTreeShape {
    /// Create and validate a dispatch geometry.
    pub fn new(
        lanes: usize,
        positions_stride: usize,
        top_k_stride: usize,
        emit_spec_meta: bool,
    ) -> Result<Self, GpuError> {
        if lanes == 0 {
            return Err(GpuError::Encode(
                "draft_select_tree requires lanes >= 1".to_owned(),
            ));
        }
        if positions_stride > DRAFT_SELECT_MAX_POSITIONS {
            return Err(GpuError::Encode(format!(
                "draft_select_tree positions_stride {positions_stride} exceeds max {DRAFT_SELECT_MAX_POSITIONS}"
            )));
        }
        if top_k_stride > DRAFT_SELECT_MAX_TOP_K {
            return Err(GpuError::Encode(format!(
                "draft_select_tree top_k_stride {top_k_stride} exceeds max {DRAFT_SELECT_MAX_TOP_K}"
            )));
        }
        Ok(Self {
            lanes,
            positions_stride,
            top_k_stride,
            emit_spec_meta,
        })
    }
}

/// Borrowed input and output buffers for [`encode_draft_select_tree`].
#[derive(Clone, Copy)]
pub struct DraftSelectTreeBuffers<'a> {
    pub top_k_ids: &'a Buffer,
    pub unary: &'a Buffer,
    pub pairs: &'a Buffer,
    pub lane_descs: &'a Buffer,
    pub verify_tokens: &'a Buffer,
    pub verify_parent: &'a Buffer,
    pub verify_depths: &'a Buffer,
    pub verify_anc_masks: &'a Buffer,
    pub verify_width: &'a Buffer,
    pub verify_estimates: &'a Buffer,
    pub spec_meta: &'a Buffer,
}

/// Host-staged parameters for [`encode_draft_select_tree_pool_rows`] (exact 272 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftSelectPoolParams {
    pub lanes: u32,
    pub min_total_rows: u32,
    pub max_total_rows: u32,
    pub flags: u32,
    pub is_stochastic_mask: u32,
    pub per_pass_ms_per_1k_kv: f32,
    pub min_node_probability: f32,
    pub lane_caps: [u32; DRAFT_SELECT_POOL_MAX_LANES],
    pub lane_min_widths: [u32; DRAFT_SELECT_POOL_MAX_LANES],
    pub lane_kv_1k: [f32; DRAFT_SELECT_POOL_MAX_LANES],
    pub step_cost_ms: [f32; DRAFT_SELECT_POOL_MAX_TOTAL_ROWS + 1],
}

impl DraftSelectPoolParams {
    /// Construct pooled row-budget parameters from hardware-measured `step_cost_ms`
    /// (`len >= 1`, indexed by `total_rows`), per-lane width caps, and KV lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lanes: usize,
        min_total_rows: usize,
        max_total_rows: usize,
        lane_caps: &[usize],
        lane_min_widths: &[usize],
        lane_kv_tokens: &[usize],
        step_cost_ms: &[f32],
        per_pass_ms_per_1k_kv: f32,
        min_node_probability: f32,
        is_stochastic_mask: u32,
        emit_spec_meta: bool,
        write_packed: bool,
    ) -> Result<Self, GpuError> {
        if lanes == 0 || lanes > DRAFT_SELECT_POOL_MAX_LANES {
            return Err(GpuError::Encode(format!(
                "draft_select_tree_pool_rows requires 1..={DRAFT_SELECT_POOL_MAX_LANES} lanes, got {lanes}"
            )));
        }
        if max_total_rows < lanes || max_total_rows > DRAFT_SELECT_POOL_MAX_TOTAL_ROWS {
            return Err(GpuError::Encode(format!(
                "draft_select_tree_pool_rows max_total_rows {max_total_rows} must be in {lanes}..={DRAFT_SELECT_POOL_MAX_TOTAL_ROWS}"
            )));
        }
        let clamped_min = min_total_rows.clamp(lanes, max_total_rows);
        let mut caps_arr = [1u32; DRAFT_SELECT_POOL_MAX_LANES];
        let mut mins_arr = [1u32; DRAFT_SELECT_POOL_MAX_LANES];
        let mut kv_arr = [0.0f32; DRAFT_SELECT_POOL_MAX_LANES];
        for i in 0..lanes {
            let cap = lane_caps
                .get(i)
                .copied()
                .unwrap_or(DRAFT_SELECT_MAX_WIDTH)
                .clamp(1, DRAFT_SELECT_MAX_WIDTH);
            let min_w = lane_min_widths.get(i).copied().unwrap_or(1).clamp(1, cap);
            caps_arr[i] = cap as u32;
            mins_arr[i] = min_w as u32;
            kv_arr[i] = lane_kv_tokens.get(i).copied().unwrap_or(0) as f32 / 1_000.0;
        }
        let mut cost_arr = [0.0f32; DRAFT_SELECT_POOL_MAX_TOTAL_ROWS + 1];
        for (r, dst) in cost_arr.iter_mut().enumerate() {
            let v = step_cost_ms.get(r).copied().unwrap_or(0.0);
            *dst = if v.is_finite() && v > 0.0 {
                v
            } else {
                r.max(1) as f32
            };
        }
        let mut flags = 0u32;
        if emit_spec_meta {
            flags |= DRAFT_SELECT_POOL_FLAG_EMIT_SPEC_META;
        }
        if write_packed {
            flags |= DRAFT_SELECT_POOL_FLAG_WRITE_PACKED;
        }
        Ok(Self {
            lanes: lanes as u32,
            min_total_rows: clamped_min as u32,
            max_total_rows: max_total_rows as u32,
            flags,
            is_stochastic_mask,
            per_pass_ms_per_1k_kv: if per_pass_ms_per_1k_kv.is_finite()
                && per_pass_ms_per_1k_kv > 0.0
            {
                per_pass_ms_per_1k_kv
            } else {
                0.0
            },
            min_node_probability: if min_node_probability.is_finite() && min_node_probability > 0.0
            {
                min_node_probability
            } else {
                0.0
            },
            lane_caps: caps_arr,
            lane_min_widths: mins_arr,
            lane_kv_1k: kv_arr,
            step_cost_ms: cost_arr,
        })
    }

    /// Serialize into the exact 272-byte MSL `DraftSelectPoolParams` layout.
    pub fn to_bytes(&self) -> [u8; DRAFT_SELECT_POOL_PARAMS_BYTES] {
        let mut out = [0u8; DRAFT_SELECT_POOL_PARAMS_BYTES];
        let mut off = 0usize;
        let mut push = |bytes: &[u8]| {
            out[off..off + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
        };
        push(&self.lanes.to_le_bytes());
        push(&self.min_total_rows.to_le_bytes());
        push(&self.max_total_rows.to_le_bytes());
        push(&self.flags.to_le_bytes());
        push(&self.is_stochastic_mask.to_le_bytes());
        push(&self.per_pass_ms_per_1k_kv.to_le_bytes());
        push(&self.min_node_probability.to_le_bytes());
        push(&0u32.to_le_bytes());
        for v in self.lane_caps {
            push(&v.to_le_bytes());
        }
        for v in self.lane_min_widths {
            push(&v.to_le_bytes());
        }
        for v in self.lane_kv_1k {
            push(&v.to_le_bytes());
        }
        for v in self.step_cost_ms {
            push(&v.to_le_bytes());
        }
        for _ in 0..3 {
            push(&0u32.to_le_bytes());
        }
        debug_assert_eq!(off, DRAFT_SELECT_POOL_PARAMS_BYTES);
        out
    }
}

/// Borrowed buffers for [`encode_draft_select_tree_pool_rows`].
#[derive(Clone, Copy)]
pub struct DraftSelectPoolBuffers<'a> {
    pub verify_tokens: &'a Buffer,
    pub verify_parent: &'a Buffer,
    pub verify_depths: &'a Buffer,
    pub verify_anc_masks: &'a Buffer,
    pub verify_width: &'a Buffer,
    pub verify_estimates: &'a Buffer,
    pub spec_meta: &'a Buffer,
    pub packed_tokens: &'a Buffer,
    pub packed_lane_meta: &'a Buffer,
    pub pool_params: &'a Buffer,
}

/// Reusable GPU output and descriptor staging workspace for `draft_select_tree_gpu`
/// and `draft_select_tree_pool_rows`.
pub struct DraftSelectTreeWorkspace {
    pub max_lanes: usize,
    pub lane_descs: Buffer,
    pub verify_tokens: Buffer,
    pub verify_parent: Buffer,
    pub verify_depths: Buffer,
    pub verify_anc_masks: Buffer,
    pub verify_width: Buffer,
    pub verify_estimates: Buffer,
    pub spec_meta: Buffer,
    pub packed_tokens: Buffer,
    pub packed_lane_meta: Buffer,
    pub pool_params: Buffer,
}

impl DraftSelectTreeWorkspace {
    /// Allocate GPU-resident staging and output buffers for up to `max_lanes` lanes.
    pub fn new(device: &Device, max_lanes: usize) -> Result<Self, GpuError> {
        if max_lanes == 0 {
            return Err(GpuError::Encode(
                "DraftSelectTreeWorkspace requires max_lanes >= 1".to_owned(),
            ));
        }
        let packed_meta_elems = max_lanes.max(DRAFT_SELECT_POOL_MAX_LANES) * 2 + 1;
        Ok(Self {
            max_lanes,
            lane_descs: device.buffer(max_lanes * DRAFT_SELECT_LANE_DESC_BYTES)?,
            verify_tokens: device.buffer(max_lanes * DRAFT_SELECT_MAX_WIDTH * size_of::<u32>())?,
            verify_parent: device.buffer(max_lanes * DRAFT_SELECT_MAX_WIDTH * size_of::<i32>())?,
            verify_depths: device.buffer(max_lanes * DRAFT_SELECT_MAX_WIDTH * size_of::<u32>())?,
            verify_anc_masks: device
                .buffer(max_lanes * DRAFT_SELECT_MAX_WIDTH * size_of::<u32>())?,
            verify_width: device.buffer(max_lanes * size_of::<u32>())?,
            verify_estimates: device
                .buffer(max_lanes * DRAFT_SELECT_MAX_WIDTH * size_of::<f32>())?,
            spec_meta: device.buffer(max_lanes * SPEC_TREE_REJECT_META_BYTES)?,
            packed_tokens: device.buffer(DRAFT_SELECT_POOL_MAX_TOTAL_ROWS * size_of::<u32>())?,
            packed_lane_meta: device.buffer(packed_meta_elems * size_of::<u32>())?,
            pool_params: device.buffer(DRAFT_SELECT_POOL_PARAMS_BYTES)?,
        })
    }

    /// Stage per-lane descriptors into the device buffer before encoding.
    pub fn write_lane_descs(&mut self, descs: &[DraftSelectTreeLaneDesc]) -> Result<(), GpuError> {
        if descs.len() > self.max_lanes {
            return Err(GpuError::Encode(format!(
                "lane descriptor count {} exceeds workspace max_lanes {}",
                descs.len(),
                self.max_lanes
            )));
        }
        let bytes = encode_lane_descs(descs);
        self.lane_descs.write_range(0, &bytes)
    }

    /// Stage cross-lane pooling parameters into the device buffer before encoding.
    pub fn write_pool_params(&mut self, params: &DraftSelectPoolParams) -> Result<(), GpuError> {
        self.pool_params.write_range(0, &params.to_bytes())
    }

    /// Build a [`DraftSelectTreeBuffers`] bundle paired with selector score buffers.
    pub fn buffers<'a>(
        &'a self,
        top_k_ids: &'a Buffer,
        unary: &'a Buffer,
        pairs: &'a Buffer,
    ) -> DraftSelectTreeBuffers<'a> {
        DraftSelectTreeBuffers {
            top_k_ids,
            unary,
            pairs,
            lane_descs: &self.lane_descs,
            verify_tokens: &self.verify_tokens,
            verify_parent: &self.verify_parent,
            verify_depths: &self.verify_depths,
            verify_anc_masks: &self.verify_anc_masks,
            verify_width: &self.verify_width,
            verify_estimates: &self.verify_estimates,
            spec_meta: &self.spec_meta,
        }
    }

    /// Build a [`DraftSelectPoolBuffers`] bundle for [`encode_draft_select_tree_pool_rows`].
    pub fn pool_buffers(&self) -> DraftSelectPoolBuffers<'_> {
        DraftSelectPoolBuffers {
            verify_tokens: &self.verify_tokens,
            verify_parent: &self.verify_parent,
            verify_depths: &self.verify_depths,
            verify_anc_masks: &self.verify_anc_masks,
            verify_width: &self.verify_width,
            verify_estimates: &self.verify_estimates,
            spec_meta: &self.spec_meta,
            packed_tokens: &self.packed_tokens,
            packed_lane_meta: &self.packed_lane_meta,
            pool_params: &self.pool_params,
        }
    }
}

fn check_min_bytes(buf: &Buffer, min_bytes: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < min_bytes {
        return Err(GpuError::Encode(format!(
            "{label} buffer holds {} bytes, need at least {min_bytes}",
            buf.len()
        )));
    }
    Ok(())
}

/// Encode `draft_select_tree_gpu` (`1` threadgroup of `32` threads per lane)
/// onto a caller-owned compute encoder with zero CPU readback.
pub fn encode_draft_select_tree(
    encoder: &Encoder<'_>,
    shape: DraftSelectTreeShape,
    buffers: DraftSelectTreeBuffers<'_>,
) -> Result<(), GpuError> {
    let valid = DraftSelectTreeShape::new(
        shape.lanes,
        shape.positions_stride,
        shape.top_k_stride,
        shape.emit_spec_meta,
    )?;
    let id_elems = valid.lanes * valid.positions_stride * valid.top_k_stride;
    let pair_elems = id_elems * valid.top_k_stride;
    check_min_bytes(buffers.top_k_ids, id_elems * size_of::<u32>(), "top_k_ids")?;
    check_min_bytes(buffers.unary, id_elems * size_of::<f32>(), "unary")?;
    check_min_bytes(buffers.pairs, pair_elems * size_of::<f32>(), "pairs")?;
    check_min_bytes(
        buffers.lane_descs,
        valid.lanes * DRAFT_SELECT_LANE_DESC_BYTES,
        "lane_descs",
    )?;
    let tree_elems = valid.lanes * DRAFT_SELECT_MAX_WIDTH;
    check_min_bytes(
        buffers.verify_tokens,
        tree_elems * size_of::<u32>(),
        "verify_tokens",
    )?;
    check_min_bytes(
        buffers.verify_parent,
        tree_elems * size_of::<i32>(),
        "verify_parent",
    )?;
    check_min_bytes(
        buffers.verify_depths,
        tree_elems * size_of::<u32>(),
        "verify_depths",
    )?;
    check_min_bytes(
        buffers.verify_anc_masks,
        tree_elems * size_of::<u32>(),
        "verify_anc_masks",
    )?;
    check_min_bytes(
        buffers.verify_width,
        valid.lanes * size_of::<u32>(),
        "verify_width",
    )?;
    check_min_bytes(
        buffers.verify_estimates,
        tree_elems * size_of::<f32>(),
        "verify_estimates",
    )?;
    if valid.emit_spec_meta {
        check_min_bytes(
            buffers.spec_meta,
            valid.lanes * SPEC_TREE_REJECT_META_BYTES,
            "spec_meta",
        )?;
    }

    encoder.bind(0, buffers.top_k_ids);
    encoder.bind(1, buffers.unary);
    encoder.bind(2, buffers.pairs);
    encoder.bind(3, buffers.lane_descs);
    encoder.bind(4, buffers.verify_tokens);
    encoder.bind(5, buffers.verify_parent);
    encoder.bind(6, buffers.verify_depths);
    encoder.bind(7, buffers.verify_anc_masks);
    encoder.bind(8, buffers.verify_width);
    encoder.bind(9, buffers.spec_meta);
    encoder.set_u32x4(
        10,
        [
            valid.lanes as u32,
            valid.positions_stride as u32,
            valid.top_k_stride as u32,
            u32::from(valid.emit_spec_meta),
        ],
    );
    encoder.bind(11, buffers.verify_estimates);
    encoder.dispatch_threadgroups(
        DRAFT_SELECT_TREE_KERNEL,
        valid.lanes,
        1,
        DRAFT_SELECT_TG_THREADS,
    )
}

/// Encode `draft_select_tree_pool_rows` (`1` threadgroup of `32` threads) onto a
/// caller-owned compute encoder with zero CPU readback.
pub fn encode_draft_select_tree_pool_rows(
    encoder: &Encoder<'_>,
    params: &DraftSelectPoolParams,
    buffers: DraftSelectPoolBuffers<'_>,
) -> Result<(), GpuError> {
    let lanes = params.lanes as usize;
    if lanes == 0 || lanes > DRAFT_SELECT_POOL_MAX_LANES {
        return Err(GpuError::Encode(format!(
            "draft_select_tree_pool_rows requires 1..={DRAFT_SELECT_POOL_MAX_LANES} lanes, got {lanes}"
        )));
    }
    let tree_elems = lanes * DRAFT_SELECT_MAX_WIDTH;
    check_min_bytes(
        buffers.verify_tokens,
        tree_elems * size_of::<u32>(),
        "verify_tokens",
    )?;
    check_min_bytes(
        buffers.verify_parent,
        tree_elems * size_of::<i32>(),
        "verify_parent",
    )?;
    check_min_bytes(
        buffers.verify_depths,
        tree_elems * size_of::<u32>(),
        "verify_depths",
    )?;
    check_min_bytes(
        buffers.verify_anc_masks,
        tree_elems * size_of::<u32>(),
        "verify_anc_masks",
    )?;
    check_min_bytes(
        buffers.verify_width,
        lanes * size_of::<u32>(),
        "verify_width",
    )?;
    check_min_bytes(
        buffers.verify_estimates,
        tree_elems * size_of::<f32>(),
        "verify_estimates",
    )?;
    if (params.flags & DRAFT_SELECT_POOL_FLAG_EMIT_SPEC_META) != 0 {
        check_min_bytes(
            buffers.spec_meta,
            lanes * SPEC_TREE_REJECT_META_BYTES,
            "spec_meta",
        )?;
    }
    if (params.flags & DRAFT_SELECT_POOL_FLAG_WRITE_PACKED) != 0 {
        check_min_bytes(
            buffers.packed_tokens,
            (params.max_total_rows as usize) * size_of::<u32>(),
            "packed_tokens",
        )?;
        check_min_bytes(
            buffers.packed_lane_meta,
            (lanes * 2 + 1) * size_of::<u32>(),
            "packed_lane_meta",
        )?;
    }

    check_min_bytes(
        buffers.pool_params,
        DRAFT_SELECT_POOL_PARAMS_BYTES,
        "pool_params",
    )?;

    encoder.bind(0, buffers.verify_tokens);
    encoder.bind(1, buffers.verify_parent);
    encoder.bind(2, buffers.verify_depths);
    encoder.bind(3, buffers.verify_anc_masks);
    encoder.bind(4, buffers.verify_width);
    encoder.bind(5, buffers.verify_estimates);
    encoder.bind(6, buffers.spec_meta);
    encoder.bind(7, buffers.packed_tokens);
    encoder.bind(8, buffers.packed_lane_meta);
    encoder.bind(9, buffers.pool_params);
    encoder.dispatch_threadgroups(
        DRAFT_SELECT_TREE_POOL_ROWS_KERNEL,
        1,
        1,
        DRAFT_SELECT_TG_THREADS,
    )
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    use super::*;

    const DEFAULT_GREEDY_SLOPE: f32 = 0.95;
    const DEFAULT_GREEDY_INTERCEPTS: [f32; 7] = [0.0, -0.08, -0.15, -0.20, -0.24, -0.28, -0.30];
    const DEFAULT_SAMPLED_SLOPE: f32 = 0.90;
    const DEFAULT_SAMPLED_INTERCEPTS: [f32; 7] = [0.05, -0.04, -0.10, -0.15, -0.19, -0.23, -0.26];

    fn ref_score_edge(u: f32, p: f32, softcap: Option<f32>, mode: DraftSelectSoftcapMode) -> f32 {
        match softcap {
            None => u + p,
            Some(cap) => match mode {
                DraftSelectSoftcapMode::BeforeCorrection => cap * (u / cap).tanh() + p,
                DraftSelectSoftcapMode::AfterCorrection => {
                    let raw = u + p;
                    cap * (raw / cap).tanh()
                }
            },
        }
    }

    fn ref_log_softmax(scores: &[f32]) -> Vec<f32> {
        if scores.is_empty() {
            return Vec::new();
        }
        let mut max_val = f32::NEG_INFINITY;
        for &v in scores {
            if v > max_val {
                max_val = v;
            }
        }
        if !max_val.is_finite() {
            return vec![-(scores.len() as f32).ln(); scores.len()];
        }
        let max_f64 = max_val as f64;
        let mut sum_exp = 0.0f64;
        for &v in scores {
            if v.is_finite() {
                sum_exp += (v as f64 - max_f64).exp();
            }
        }
        let log_z = max_f64 + sum_exp.ln();
        scores
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    (v as f64 - log_z) as f32
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect()
    }

    fn ref_cal_estimate(slope: f32, intercepts: [f32; 7], q: f32, pos: usize) -> f32 {
        if !q.is_finite() || q <= 0.0 {
            return 0.0;
        }
        let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
        let logit_q = (qc / (1.0 - qc)).ln();
        let z = slope * logit_q + intercepts[pos.min(6)];
        1.0 / (1.0 + (-z).exp())
    }

    fn ref_depth_bucket(depth: usize) -> usize {
        match depth {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            8..=15 => 4,
            _ => 5,
        }
    }

    fn ref_tree_hash(mut v: u64) -> u64 {
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    }

    fn ref_tree_root_key(seed: u64, step_base: u64) -> u64 {
        ref_tree_hash(
            seed ^ step_base
                .wrapping_add(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15),
        )
    }

    fn ref_tree_child_key(parent_key: u64, token: u32) -> u64 {
        ref_tree_hash(
            parent_key.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(token) + 1)),
        )
    }

    fn ref_tree_gumbel(row_key: u64, token: u32) -> f32 {
        let h =
            ref_tree_hash(row_key ^ 0xD1B5_4A32_D192_ED03u64.wrapping_mul(u64::from(token) + 1));
        let uniform = ((h >> 41) as f32 + 0.5) * f32::from_bits(0x3400_0000);
        -(-uniform.ln()).ln()
    }

    #[derive(Debug, Clone, PartialEq)]
    struct RefTreeOutput {
        tokens: Vec<u32>,
        parent: Vec<i32>,
        depths: Vec<u32>,
        anc_masks: Vec<u32>,
        cand_ids: Vec<Vec<u32>>,
        edges: Vec<Vec<(usize, usize, Vec<f32>)>>,
    }

    fn compute_anc_masks(parent: &[i32]) -> Vec<u32> {
        let mut masks = vec![0u32; parent.len()];
        for r in 0..parent.len() {
            let p = parent[r];
            masks[r] = if p < 0 {
                1u32 << r
            } else {
                masks[p as usize] | (1u32 << r)
            };
        }
        masks
    }

    /// Independent CPU reference matching best-first calibrated greedy tree selection with lookup merge.
    fn cpu_reference_greedy(
        desc: &DraftSelectTreeLaneDesc,
        cand: &[u32],
        unary: &[f32],
        pairs: &[f32],
    ) -> RefTreeOutput {
        #[derive(Clone, Copy)]
        struct Entry {
            cum_logp: f32,
            estimate: f32,
            seq: usize,
            parent_row: usize,
            slot: usize,
            cand_opt: Option<usize>,
            on_lookup: bool,
            token: u32,
        }
        impl PartialEq for Entry {
            fn eq(&self, other: &Self) -> bool {
                self.estimate.to_bits() == other.estimate.to_bits()
                    && self.cum_logp.to_bits() == other.cum_logp.to_bits()
                    && self.seq == other.seq
            }
        }
        impl Eq for Entry {}
        impl PartialOrd for Entry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Entry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.estimate
                    .total_cmp(&other.estimate)
                    .then_with(|| self.cum_logp.total_cmp(&other.cum_logp))
                    .then_with(|| other.seq.cmp(&self.seq))
            }
        }

        let slots = desc.slots as usize;
        let top_k = desc.top_k as usize;
        let max_nodes = desc.max_nodes as usize;
        let lookup_len = desc.lookup_len as usize;
        let lookup_valid = desc.lookup_match_tokens >= 3 && lookup_len > 0;
        let softcap = (desc.softcap > 0.0 && desc.softcap.is_finite()).then_some(desc.softcap);

        let mut scores = Vec::with_capacity(slots * top_k * top_k);
        for s in 0..slots {
            for p in 0..top_k {
                for c in 0..top_k {
                    scores.push(ref_score_edge(
                        unary[s * top_k + c],
                        pairs[(s * top_k + p) * top_k + c],
                        softcap,
                        desc.softcap_mode,
                    ));
                }
            }
        }

        let max_width = 1 + max_nodes;
        let mut raw_tokens = vec![desc.anchor];
        let mut raw_parent = vec![-1i32];
        let mut raw_depths = vec![0u32];
        let mut raw_children: Vec<Vec<usize>> = vec![Vec::new()];
        let mut raw_estimates = vec![1.0f32];
        let mut heap = BinaryHeap::new();
        let mut seq = 0usize;

        let push_children = |heap: &mut BinaryHeap<Entry>,
                             seq: &mut usize,
                             parent_row: usize,
                             parent_cum_lp: f32,
                             parent_est: f32,
                             slot: usize,
                             parent_cand_opt: Option<usize>,
                             parent_on_lookup: bool| {
            let lookup_tok = (lookup_valid && parent_on_lookup && slot < lookup_len)
                .then(|| desc.lookup_tokens[slot]);
            if let (Some(parent_cand), true) = (parent_cand_opt, slot < slots && top_k > 0) {
                let row_off = (slot * top_k + parent_cand) * top_k;
                let row_scores = &scores[row_off..row_off + top_k];
                let lp = ref_log_softmax(row_scores);
                let mut ord: Vec<usize> = (0..top_k).collect();
                ord.sort_by(|&a, &b| {
                    row_scores[b]
                        .total_cmp(&row_scores[a])
                        .then_with(|| a.cmp(&b))
                });
                let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
                let mut drawn: Vec<(u32, usize, f32, f32)> = Vec::new();
                let mut top_tok = None;
                for &k in &ord {
                    if drawn.len() >= 4 {
                        break;
                    }
                    let clp = lp[k];
                    let q = if clp.is_finite() { clp.exp() } else { 0.0 };
                    if !q.is_finite() || q <= 0.0 {
                        break;
                    }
                    let tok = cand_slice[k];
                    if drawn.iter().any(|c| c.0 == tok) {
                        continue;
                    }
                    if top_tok.is_none() {
                        top_tok = Some(tok);
                    }
                    let raw_p = ref_cal_estimate(
                        desc.calibration_slope,
                        desc.calibration_intercepts,
                        q,
                        slot,
                    );
                    let dr = if q < 0.10 { raw_p.min(q * 1.2) } else { raw_p };
                    drawn.push((tok, k, dr, clp));
                }
                let mut left = 1.0f32;
                let mut joined: Option<(u32, f32)> = None;
                if let Some(ltok) = lookup_tok {
                    let agr = if top_tok == Some(ltok) {
                        0
                    } else if cand_slice.contains(&ltok) {
                        1
                    } else {
                        2
                    };
                    let rl = desc.lookup_rates[ref_depth_bucket(slot)][agr];
                    if drawn.iter().any(|c| c.0 == ltok) {
                        joined = Some((ltok, rl));
                    } else if rl > 0.0 {
                        let own = rl.clamp(0.0, 1.0);
                        left = (1.0 - own).max(0.0);
                        let bound = parent_est * own;
                        let cis = cand_slice.iter().position(|&t| t == ltok);
                        let llp = own.max(1.0e-6).ln();
                        let clp = cis
                            .map(|k| lp[k])
                            .filter(|v| v.is_finite())
                            .map_or(llp, |v| v.max(llp));
                        let cum = parent_cum_lp + clp;
                        if cum.is_finite() && bound > 0.0 {
                            heap.push(Entry {
                                cum_logp: cum,
                                estimate: bound,
                                seq: *seq,
                                parent_row,
                                slot,
                                cand_opt: cis,
                                on_lookup: true,
                                token: ltok,
                            });
                            *seq += 1;
                        }
                    }
                }
                if let Some((ltok, rl)) = joined {
                    if let Some(pos) = drawn.iter().position(|c| c.0 == ltok) {
                        let eff = drawn[pos].2.max(rl);
                        if pos > 0 && eff > drawn[0].2 {
                            let item = drawn.remove(pos);
                            drawn.insert(0, item);
                        }
                    }
                }
                for (tok, k, dr, clp) in drawn {
                    let cap = left;
                    let (eff_rate, eff_lp, on_lookup) = match joined {
                        Some((ltok, rl)) if tok == ltok => {
                            (dr.max(rl), clp.max(rl.max(1.0e-6).ln()), true)
                        }
                        _ => (dr, clp, false),
                    };
                    let own = eff_rate.clamp(0.0, cap);
                    left = (left - own).max(0.0);
                    let bound = parent_est * own;
                    let cum = parent_cum_lp + eff_lp;
                    if cum.is_finite() && bound > 0.0 {
                        heap.push(Entry {
                            cum_logp: cum,
                            estimate: bound,
                            seq: *seq,
                            parent_row,
                            slot,
                            cand_opt: Some(k),
                            on_lookup,
                            token: tok,
                        });
                        *seq += 1;
                    }
                }
            } else if let Some(ltok) = lookup_tok {
                let (agr, cis) = if slot < slots && top_k > 0 {
                    let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
                    let pos = cand_slice.iter().position(|&t| t == ltok);
                    let a = match pos {
                        Some(0) => 0,
                        Some(_) => 1,
                        None => 2,
                    };
                    (a, pos)
                } else {
                    (3, None)
                };
                let own = desc.lookup_rates[ref_depth_bucket(slot)][agr].clamp(0.0, 1.0);
                let bound = parent_est * own;
                let cum = parent_cum_lp + own.max(1.0e-6).ln();
                if cum.is_finite() && bound > 0.0 {
                    heap.push(Entry {
                        cum_logp: cum,
                        estimate: bound,
                        seq: *seq,
                        parent_row,
                        slot,
                        cand_opt: cis,
                        on_lookup: true,
                        token: ltok,
                    });
                    *seq += 1;
                }
            }
        };

        if max_nodes > 0 && ((slots > 0 && top_k > 0) || lookup_valid) {
            push_children(
                &mut heap,
                &mut seq,
                0,
                0.0,
                1.0,
                0,
                (slots > 0 && top_k > 0).then_some(0),
                lookup_valid,
            );
            while raw_tokens.len() < max_width {
                let Some(e) = heap.pop() else {
                    break;
                };
                if raw_children[e.parent_row]
                    .iter()
                    .any(|&c| raw_tokens[c] == e.token)
                {
                    continue;
                }
                let row = raw_tokens.len();
                let mono_est = e.estimate.min(*raw_estimates.last().unwrap());
                raw_tokens.push(e.token);
                raw_parent.push(e.parent_row as i32);
                raw_depths.push(raw_depths[e.parent_row] + 1);
                raw_children.push(Vec::new());
                raw_children[e.parent_row].push(row);
                raw_estimates.push(mono_est);
                let next_slot = e.slot + 1;
                let can_d = e.cand_opt.is_some() && next_slot < slots && top_k > 0;
                let can_l = e.on_lookup && lookup_valid && next_slot < lookup_len;
                if (can_d || can_l) && raw_tokens.len() < max_width {
                    push_children(
                        &mut heap,
                        &mut seq,
                        row,
                        e.cum_logp,
                        mono_est,
                        next_slot,
                        e.cand_opt,
                        e.on_lookup,
                    );
                }
            }
        }

        let cost_floor = if desc.marginal_cost_floor.is_finite() && desc.marginal_cost_floor > 0.0 {
            desc.marginal_cost_floor
        } else {
            0.0
        };
        if cost_floor > 0.0 && raw_tokens.len() > 1 {
            let min_w = raw_tokens
                .len()
                .min(1 + (desc.min_nodes as usize).min(max_nodes));
            let mut keep_w = min_w;
            while keep_w < raw_tokens.len()
                && raw_estimates[keep_w].is_finite()
                && raw_estimates[keep_w] >= cost_floor
            {
                keep_w += 1;
            }
            raw_tokens.truncate(keep_w);
            raw_parent.truncate(keep_w);
            raw_depths.truncate(keep_w);
            raw_estimates.truncate(keep_w);
        }

        let w = raw_tokens.len();
        let mut best_leaf = 0usize;
        for r in 1..w {
            let ord = raw_depths[r]
                .cmp(&raw_depths[best_leaf])
                .then_with(|| raw_estimates[r].total_cmp(&raw_estimates[best_leaf]))
                .then_with(|| best_leaf.cmp(&r));
            if ord == Ordering::Greater {
                best_leaf = r;
            }
        }
        let mut spine = Vec::new();
        let mut cur = best_leaf;
        loop {
            spine.push(cur);
            let p = raw_parent[cur];
            if p < 0 {
                break;
            }
            cur = p as usize;
        }
        spine.reverse();
        let mut in_spine = vec![false; w];
        for &r in &spine {
            in_spine[r] = true;
        }
        let mut order = spine;
        for (r, &on) in in_spine.iter().enumerate() {
            if !on {
                order.push(r);
            }
        }
        let mut old_to_new = vec![0usize; w];
        for (ni, &oi) in order.iter().enumerate() {
            old_to_new[oi] = ni;
        }
        let mut tokens = Vec::with_capacity(w);
        let mut parent = Vec::with_capacity(w);
        let mut depths = Vec::with_capacity(w);
        for &oi in &order {
            tokens.push(raw_tokens[oi]);
            depths.push(raw_depths[oi]);
            parent.push(if raw_parent[oi] < 0 {
                -1
            } else {
                old_to_new[raw_parent[oi] as usize] as i32
            });
        }
        let anc_masks = compute_anc_masks(&parent);
        RefTreeOutput {
            tokens,
            parent,
            depths,
            anc_masks,
            cand_ids: vec![Vec::new(); w],
            edges: vec![Vec::new(); w],
        }
    }

    /// Independent CPU reference matching without-replacement Gumbel-top-k stochastic tree selection
    /// with per-drawn-child calibrated estimates and a parallel deterministic lookup chain.
    fn cpu_reference_stochastic(
        desc: &DraftSelectTreeLaneDesc,
        cand: &[u32],
        unary: &[f32],
        pairs: &[f32],
    ) -> RefTreeOutput {
        #[derive(Clone, Copy)]
        struct CandEntry {
            cand_opt: Option<usize>,
            tok: u32,
            scaled: f32,
            weight: f32,
        }
        struct ActivePool {
            entries: Vec<CandEntry>,
            rem_weights: Vec<f32>,
            drawn_order: Vec<usize>,
            drawn_est: Vec<f32>,
            row_key: u64,
        }
        #[derive(Clone, Copy)]
        struct SlotEntry {
            estimate: f32,
            seq: usize,
            is_lookup: bool,
            parent_row: usize,
            child_ord: usize,
        }
        impl PartialEq for SlotEntry {
            fn eq(&self, other: &Self) -> bool {
                self.estimate.to_bits() == other.estimate.to_bits() && self.seq == other.seq
            }
        }
        impl Eq for SlotEntry {}
        impl PartialOrd for SlotEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for SlotEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.estimate
                    .total_cmp(&other.estimate)
                    .then_with(|| other.seq.cmp(&self.seq))
            }
        }

        let slots = desc.slots as usize;
        let top_k = desc.top_k as usize;
        let max_nodes = desc.max_nodes as usize;
        let lookup_len = desc.lookup_len as usize;
        let lookup_valid = desc.lookup_match_tokens >= 3 && lookup_len > 0;
        let sample_random = (desc.flags & 1) == 0;
        let softcap = (desc.softcap > 0.0 && desc.softcap.is_finite()).then_some(desc.softcap);

        let mut scores = Vec::with_capacity(slots * top_k * top_k);
        for s in 0..slots {
            for p in 0..top_k {
                for c in 0..top_k {
                    scores.push(ref_score_edge(
                        unary[s * top_k + c],
                        pairs[(s * top_k + p) * top_k + c],
                        softcap,
                        desc.softcap_mode,
                    ));
                }
            }
        }

        let lookup_chain_rate = |slot: usize| -> f32 {
            let ltok = desc.lookup_tokens[slot];
            let agr = if slot < slots && top_k > 0 {
                let slice = &cand[slot * top_k..(slot + 1) * top_k];
                match slice.iter().position(|&t| t == ltok) {
                    Some(0) => 0,
                    Some(_) => 1,
                    None => 2,
                }
            } else {
                3
            };
            desc.lookup_rates[ref_depth_bucket(slot)][agr].clamp(0.0, 0.99)
        };

        let draw_gumbel = |entries: &[CandEntry], row_key: u64| -> Vec<usize> {
            let limit = entries.len().min(4);
            let mut keys = Vec::with_capacity(entries.len());
            for e in entries {
                if !e.weight.is_finite() || e.weight <= 0.0 {
                    keys.push(f32::NEG_INFINITY);
                } else if sample_random {
                    keys.push(e.weight.ln() + ref_tree_gumbel(row_key, e.tok));
                } else {
                    keys.push(e.weight);
                }
            }
            let mut taken = vec![false; entries.len()];
            let mut out = Vec::with_capacity(limit);
            for _ in 0..limit {
                let mut best: Option<usize> = None;
                let mut bk = f32::NEG_INFINITY;
                for (i, &k) in keys.iter().enumerate() {
                    if !taken[i] && k > f32::NEG_INFINITY && (best.is_none() || k > bk) {
                        best = Some(i);
                        bk = k;
                    }
                }
                let Some(c) = best else {
                    break;
                };
                taken[c] = true;
                out.push(c);
            }
            out
        };

        let build_pool = |slot: usize,
                          parent_cand: usize,
                          row_on_lookup: bool,
                          row_key: u64,
                          parent_est: f32|
         -> Option<ActivePool> {
            if slot >= slots || top_k == 0 || desc.temperature <= 0.0 {
                return None;
            }
            let cand_slice = &cand[slot * top_k..(slot + 1) * top_k];
            let row_off = (slot * top_k + parent_cand) * top_k;
            let row_scores = &scores[row_off..row_off + top_k];
            let inv_t = 1.0 / desc.temperature;
            let mut entries: Vec<CandEntry> = Vec::new();
            for k in 0..top_k {
                let s = row_scores[k];
                if !s.is_finite() {
                    continue;
                }
                let tok = cand_slice[k];
                let scaled = s * inv_t;
                if let Some(ex) = entries.iter_mut().find(|e| e.tok == tok) {
                    if scaled > ex.scaled {
                        ex.cand_opt = Some(k);
                        ex.scaled = scaled;
                    }
                } else {
                    entries.push(CandEntry {
                        cand_opt: Some(k),
                        tok,
                        scaled,
                        weight: 0.0,
                    });
                }
            }
            entries.sort_by(|a, b| {
                b.scaled
                    .total_cmp(&a.scaled)
                    .then_with(|| a.cand_opt.cmp(&b.cand_opt))
            });
            let first = entries.first()?;
            let max_s = first.scaled;
            let mut sum_w = 0.0f32;
            for e in &mut entries {
                let w = (e.scaled - max_s).exp();
                e.weight = if w.is_finite() && w > 0.0 { w } else { 0.0 };
                sum_w += e.weight;
            }
            if !(sum_w > 0.0 && sum_w.is_finite()) {
                return None;
            }
            for e in &mut entries {
                e.weight /= sum_w;
            }
            let rem_weights: Vec<f32> = entries.iter().map(|e| e.weight).collect();
            let drawn_order = draw_gumbel(&entries, row_key);
            let row_has_chain = lookup_valid && row_on_lookup && slot < lookup_len;
            let chain_rate = if row_has_chain {
                lookup_chain_rate(slot)
            } else {
                0.0
            };
            let chain_tok = if row_has_chain {
                desc.lookup_tokens[slot]
            } else {
                0
            };
            let mut left = (1.0 - chain_rate).max(0.0);
            let mut reserved = chain_rate;
            let mut bound = parent_est;
            let si = slot.min(6);
            let mut drawn_est = Vec::with_capacity(drawn_order.len());
            for &idx in &drawn_order {
                let ctok = entries[idx].tok;
                let cq = entries[idx].weight;
                let joins = row_has_chain && chain_rate > 0.0 && ctok == chain_tok;
                let cap = if joins { left + reserved } else { left };
                let est_c =
                    ref_cal_estimate(desc.calibration_slope, desc.calibration_intercepts, cq, si);
                let own = est_c.min(cap);
                left = if joins {
                    (cap - own.max(reserved)).max(0.0)
                } else {
                    (left - own).max(0.0)
                };
                if joins {
                    reserved = 0.0;
                }
                bound = bound.min(parent_est * own);
                drawn_est.push(bound);
            }
            Some(ActivePool {
                entries,
                rem_weights,
                drawn_order,
                drawn_est,
                row_key,
            })
        };

        let max_width = 1 + max_nodes;
        let mut raw_tokens = vec![desc.anchor];
        let mut raw_parent = vec![-1i32];
        let mut raw_depths = vec![0u32];
        let mut raw_estimates = vec![1.0f32];
        let mut raw_on_lookup = vec![lookup_valid];
        let mut raw_draft_expanded = vec![false];
        let mut raw_pools: Vec<Option<ActivePool>> = vec![None];
        let mut raw_child_edges: Vec<Vec<(usize, usize, Vec<f32>)>> = vec![Vec::new()];

        let mut heap = BinaryHeap::new();
        let mut seq = 0usize;
        let mut lq_parent_row = 0usize;
        let mut lq_slot = 0usize;

        if max_nodes > 0 {
            if lookup_valid && lookup_len > 0 {
                let cr0 = lookup_chain_rate(0);
                if cr0 > 0.0 {
                    heap.push(SlotEntry {
                        estimate: cr0,
                        seq,
                        is_lookup: true,
                        parent_row: 0,
                        child_ord: 0,
                    });
                    seq += 1;
                }
            }
            if slots > 0 && top_k > 0 {
                raw_draft_expanded[0] = true;
                let root_key = ref_tree_root_key(desc.seed, desc.step_base);
                if let Some(pool) = build_pool(0, 0, lookup_valid, root_key, 1.0) {
                    let est0 = pool.drawn_est.first().copied().unwrap_or(0.0);
                    raw_pools[0] = Some(pool);
                    if est0 > 0.0 {
                        heap.push(SlotEntry {
                            estimate: est0,
                            seq,
                            is_lookup: false,
                            parent_row: 0,
                            child_ord: 0,
                        });
                        seq += 1;
                    }
                }
            }

            while raw_tokens.len() < max_width {
                let Some(se) = heap.pop() else {
                    break;
                };
                if se.is_lookup {
                    if se.parent_row != lq_parent_row || se.child_ord != lq_slot {
                        continue;
                    }
                    let ltok = desc.lookup_tokens[lq_slot];
                    let exists = (1..raw_tokens.len())
                        .any(|r| raw_parent[r] == lq_parent_row as i32 && raw_tokens[r] == ltok);
                    if !exists {
                        let child_row = raw_tokens.len();
                        let mono_est = se.estimate.min(*raw_estimates.last().unwrap());
                        let child_depth = (lq_slot + 1) as u32;
                        raw_tokens.push(ltok);
                        raw_parent.push(lq_parent_row as i32);
                        raw_depths.push(child_depth);
                        raw_estimates.push(mono_est);
                        raw_on_lookup.push(true);
                        raw_draft_expanded.push(false);
                        raw_pools.push(None);
                        raw_child_edges.push(Vec::new());
                        lq_parent_row = child_row;
                        lq_slot = child_depth as usize;
                        if lq_slot < lookup_len && raw_tokens.len() < max_width {
                            let cr = lookup_chain_rate(lq_slot);
                            if cr > 0.0 {
                                heap.push(SlotEntry {
                                    estimate: mono_est.min(mono_est * cr),
                                    seq,
                                    is_lookup: true,
                                    parent_row: lq_parent_row,
                                    child_ord: lq_slot,
                                });
                                seq += 1;
                            }
                        }
                    }
                    continue;
                }

                let pr = se.parent_row;
                let co = se.child_ord;
                let (picked, probs, chosen, pkey, next_sib) = {
                    let Some(pool) = raw_pools[pr].as_mut() else {
                        continue;
                    };
                    let Some(&pk) = pool.drawn_order.get(co) else {
                        continue;
                    };
                    let sum_rem: f32 = pool.rem_weights.iter().sum();
                    if sum_rem <= 0.0
                        || !sum_rem.is_finite()
                        || pool.rem_weights.get(pk).copied().unwrap_or(0.0) <= 0.0
                    {
                        continue;
                    }
                    let probs: Vec<f32> = pool.rem_weights.iter().map(|&w| w / sum_rem).collect();
                    pool.rem_weights[pk] = 0.0;
                    let chosen = pool.entries[pk];
                    let next_ord = co + 1;
                    let ns = pool
                        .drawn_est
                        .get(next_ord)
                        .copied()
                        .filter(|&e| e > 0.0)
                        .map(|e| (next_ord, e));
                    (pk, probs, chosen, pool.row_key, ns)
                };

                if let Some((no, s_est)) = next_sib {
                    heap.push(SlotEntry {
                        estimate: s_est,
                        seq,
                        is_lookup: false,
                        parent_row: pr,
                        child_ord: no,
                    });
                    seq += 1;
                }

                let child_depth = raw_depths[pr] + 1;
                let next_slot = child_depth as usize;
                if let Some(existing_row) = (1..raw_tokens.len())
                    .find(|&r| raw_parent[r] == pr as i32 && raw_tokens[r] == chosen.tok)
                {
                    raw_child_edges[pr].push((existing_row, picked, probs));
                    if !raw_draft_expanded[existing_row] {
                        if let (Some(cc), true) = (
                            chosen.cand_opt,
                            next_slot < slots && top_k > 0 && raw_tokens.len() < max_width,
                        ) {
                            raw_draft_expanded[existing_row] = true;
                            let ckey = ref_tree_child_key(pkey, chosen.tok);
                            if let Some(pool) = build_pool(
                                next_slot,
                                cc,
                                raw_on_lookup[existing_row],
                                ckey,
                                raw_estimates[existing_row],
                            ) {
                                let est0 = pool.drawn_est.first().copied().unwrap_or(0.0);
                                raw_pools[existing_row] = Some(pool);
                                if est0 > 0.0 {
                                    heap.push(SlotEntry {
                                        estimate: est0,
                                        seq,
                                        is_lookup: false,
                                        parent_row: existing_row,
                                        child_ord: 0,
                                    });
                                    seq += 1;
                                }
                            }
                        }
                    }
                    continue;
                }

                let child_row = raw_tokens.len();
                let mono_est = se.estimate.min(*raw_estimates.last().unwrap());
                raw_tokens.push(chosen.tok);
                raw_parent.push(pr as i32);
                raw_depths.push(child_depth);
                raw_estimates.push(mono_est);
                let hit_lq = lookup_valid
                    && pr == lq_parent_row
                    && lq_slot < lookup_len
                    && chosen.tok == desc.lookup_tokens[lq_slot];
                raw_on_lookup.push(hit_lq);
                raw_draft_expanded.push(false);
                raw_pools.push(None);
                raw_child_edges.push(Vec::new());
                raw_child_edges[pr].push((child_row, picked, probs));

                if hit_lq {
                    lq_parent_row = child_row;
                    lq_slot = next_slot;
                    if lq_slot < lookup_len && raw_tokens.len() < max_width {
                        let cr = lookup_chain_rate(lq_slot);
                        if cr > 0.0 {
                            heap.push(SlotEntry {
                                estimate: mono_est.min(mono_est * cr),
                                seq,
                                is_lookup: true,
                                parent_row: lq_parent_row,
                                child_ord: lq_slot,
                            });
                            seq += 1;
                        }
                    }
                }

                if let (Some(cc), true) = (
                    chosen.cand_opt,
                    next_slot < slots && top_k > 0 && raw_tokens.len() < max_width,
                ) {
                    raw_draft_expanded[child_row] = true;
                    let ckey = ref_tree_child_key(pkey, chosen.tok);
                    if let Some(pool) = build_pool(next_slot, cc, hit_lq, ckey, mono_est) {
                        let est0 = pool.drawn_est.first().copied().unwrap_or(0.0);
                        raw_pools[child_row] = Some(pool);
                        if est0 > 0.0 {
                            heap.push(SlotEntry {
                                estimate: est0,
                                seq,
                                is_lookup: false,
                                parent_row: child_row,
                                child_ord: 0,
                            });
                            seq += 1;
                        }
                    }
                }
            }
        }

        let cost_floor = if desc.marginal_cost_floor.is_finite() && desc.marginal_cost_floor > 0.0 {
            desc.marginal_cost_floor
        } else {
            0.0
        };
        if cost_floor > 0.0 && raw_tokens.len() > 1 {
            let min_w = raw_tokens
                .len()
                .min(1 + (desc.min_nodes as usize).min(max_nodes));
            let mut keep_w = min_w;
            while keep_w < raw_tokens.len()
                && raw_estimates[keep_w].is_finite()
                && raw_estimates[keep_w] >= cost_floor
            {
                keep_w += 1;
            }
            raw_tokens.truncate(keep_w);
            raw_parent.truncate(keep_w);
            raw_depths.truncate(keep_w);
            raw_estimates.truncate(keep_w);
            raw_child_edges.truncate(keep_w);
            for edges_row in &mut raw_child_edges {
                let kept = edges_row
                    .iter()
                    .take_while(|&&(child_row, _, _)| child_row < keep_w)
                    .count();
                edges_row.truncate(kept);
            }
        }

        let w = raw_tokens.len();
        let mut spine = Vec::new();
        let mut cur = 0usize;
        loop {
            spine.push(cur);
            if let Some(fc) = ((cur + 1)..w).find(|&r| raw_parent[r] == cur as i32) {
                cur = fc;
            } else {
                break;
            }
        }
        let mut in_spine = vec![false; w];
        for &r in &spine {
            in_spine[r] = true;
        }
        let mut order = spine;
        for (r, &on) in in_spine.iter().enumerate() {
            if !on {
                order.push(r);
            }
        }
        let mut old_to_new = vec![0usize; w];
        for (ni, &oi) in order.iter().enumerate() {
            old_to_new[oi] = ni;
        }
        let mut tokens = Vec::with_capacity(w);
        let mut parent = Vec::with_capacity(w);
        let mut depths = Vec::with_capacity(w);
        let mut cand_ids = Vec::with_capacity(w);
        let mut edges = Vec::with_capacity(w);
        for &oi in &order {
            tokens.push(raw_tokens[oi]);
            depths.push(raw_depths[oi]);
            parent.push(if raw_parent[oi] < 0 {
                -1
            } else {
                old_to_new[raw_parent[oi] as usize] as i32
            });
            if raw_child_edges[oi].is_empty() {
                cand_ids.push(Vec::new());
                edges.push(Vec::new());
            } else {
                let cids = raw_pools[oi]
                    .as_ref()
                    .map(|p| p.entries.iter().map(|e| e.tok).collect())
                    .unwrap_or_default();
                let mut evec = Vec::new();
                for &(rc, cs, ref pr) in &raw_child_edges[oi] {
                    evec.push((old_to_new[rc], cs, pr.clone()));
                }
                cand_ids.push(cids);
                edges.push(evec);
            }
        }
        let anc_masks = compute_anc_masks(&parent);
        RefTreeOutput {
            tokens,
            parent,
            depths,
            anc_masks,
            cand_ids,
            edges,
        }
    }

    fn deterministic_fixture(
        seed: u64,
        slots: usize,
        top_k: usize,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let mut state = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut next_u64 = || -> u64 {
            state = ref_tree_hash(state.wrapping_add(0x9E37_79B9_7F4A_7C15));
            state
        };
        let mut ids = Vec::with_capacity(slots * top_k);
        let mut unary = Vec::with_capacity(slots * top_k);
        let mut pairs = Vec::with_capacity(slots * top_k * top_k);
        for s in 0..slots {
            for k in 0..top_k {
                // Keep tokens mostly distinct, with occasional deterministic overlap.
                let tok = 1000 + (s as u32) * 100 + ((next_u64() % 29) as u32);
                ids.push(tok);
                let base = 4.0 - (k as f32) * 0.42;
                let jitter = ((next_u64() % 1000) as f32) * 0.0012 - 0.6;
                unary.push(base + jitter);
            }
            for _p in 0..top_k {
                for _c in 0..top_k {
                    let v = ((next_u64() % 2000) as f32) * 0.001 - 1.0;
                    pairs.push(v);
                }
            }
        }
        (ids, unary, pairs)
    }

    fn sample_lookup_rates(stochastic: bool) -> [[f32; 4]; 6] {
        let base = [
            [0.981, 0.307, 0.163, 0.812],
            [0.985, 0.419, 0.292, 0.851],
            [0.989, 0.634, 0.633, 0.897],
            [0.988, 0.753, 0.789, 0.920],
            [0.985, 0.682, 0.626, 0.933],
            [0.989, 0.738, 0.688, 0.960],
        ];
        if !stochastic {
            return base;
        }
        let mut out = base;
        for row in &mut out {
            for v in row.iter_mut() {
                *v = (*v * 0.93).clamp(0.0, 0.99);
            }
        }
        out
    }

    #[test]
    fn lane_desc_serialization_is_exact_304_bytes() {
        let desc = DraftSelectTreeLaneDesc::stochastic(
            42,
            15,
            7,
            16,
            0.6,
            20,
            0.95,
            0.02,
            0xDEAD_BEEF,
            123,
            DEFAULT_SAMPLED_SLOPE,
            DEFAULT_SAMPLED_INTERCEPTS,
        )
        .with_marginal_cost_pruning(0.125, 2)
        .with_eos_mask(&[248_044, 248_046]);
        let bytes = desc.to_bytes();
        assert_eq!(bytes.len(), DRAFT_SELECT_LANE_DESC_BYTES);
        assert_eq!(
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            0xDEAD_BEEF
        );
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 123);
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 15);
        assert_eq!(
            f32::from_le_bytes(bytes[256..260].try_into().unwrap()),
            0.125
        );
        assert_eq!(u32::from_le_bytes(bytes[260..264].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(bytes[264..268].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[268..272].try_into().unwrap()),
            248_044
        );
        assert_eq!(
            u32::from_le_bytes(bytes[272..276].try_into().unwrap()),
            248_046
        );
    }

    #[test]
    fn marginal_cost_floor_formula_and_cpu_reference_invariants() {
        assert_eq!(compute_marginal_cost_floor(0.0, 24.0, 4.0), 0.0);
        assert_eq!(compute_marginal_cost_floor(-1.0, 24.0, 4.0), 0.0);
        assert_eq!(compute_marginal_cost_floor(1.0, 0.0, 4.0), 0.0);
        assert_eq!(compute_marginal_cost_floor(f64::NAN, 24.0, 4.0), 0.0);
        let f = compute_marginal_cost_floor(0.6, 24.0, 4.0);
        assert!((f - 0.10).abs() <= 1.0e-6, "expected 0.10, got {f}");

        let slots = 7usize;
        let top_k = 16usize;
        let (ids, unary, pairs) = deterministic_fixture(31415, slots, top_k);
        let mut ltoks: Vec<u32> = (0..slots).map(|s| ids[s * top_k]).collect();
        ltoks.extend(55006..55014);

        let base_greedy = DraftSelectTreeLaneDesc::greedy(
            700,
            15,
            slots,
            top_k,
            DEFAULT_GREEDY_SLOPE,
            DEFAULT_GREEDY_INTERCEPTS,
        )
        .with_lookup(16, &ltoks, sample_lookup_rates(false));
        let unpruned_g = cpu_reference_greedy(&base_greedy, &ids, &unary, &pairs);
        assert_eq!(unpruned_g.tokens.len(), 16);
        assert_eq!(
            cpu_reference_greedy(
                &base_greedy.with_marginal_cost_pruning(0.0, 0),
                &ids,
                &unary,
                &pairs,
            ),
            unpruned_g
        );

        let mut prev_w = unpruned_g.tokens.len();
        for floor in [0.15f32, 0.45, 0.80, 0.95] {
            let pruned = cpu_reference_greedy(
                &base_greedy.with_marginal_cost_pruning(floor, 2),
                &ids,
                &unary,
                &pairs,
            );
            assert!(pruned.tokens.len() >= 3 && pruned.tokens.len() <= prev_w);
            assert_eq!(pruned.parent[0], -1);
            for (r, &p) in pruned
                .parent
                .iter()
                .enumerate()
                .take(pruned.tokens.len())
                .skip(1)
            {
                assert!(
                    p >= 0 && (p as usize) < r,
                    "invalid parent[{r}] = {p} at floor={floor}"
                );
            }
            prev_w = pruned.tokens.len();
        }
        assert!(prev_w < unpruned_g.tokens.len());

        // High-est lookup chain nodes survive moderate pruning past depth 7.
        let mod_pruned = cpu_reference_greedy(
            &base_greedy.with_marginal_cost_pruning(0.30, 1),
            &ids,
            &unary,
            &pairs,
        );
        assert!(
            mod_pruned.depths.iter().copied().max().unwrap_or(0) >= 8,
            "high-estimate lookup chain must survive moderate marginal_cost_floor pruning"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_draft_select_tree_greedy_matches_cpu_with_and_without_lookup() {
        let device =
            Device::open(&required_draft_select_tree_kernels()).expect("open metal device");
        assert!(device.supports_draft_select_tree());

        let slots = 7usize;
        let top_k = 16usize;
        let lanes = 4usize;

        let mut all_ids = Vec::new();
        let mut all_unary = Vec::new();
        let mut all_pairs = Vec::new();
        let mut descs = Vec::new();

        for lane in 0..lanes {
            let (ids, unary, pairs) = deterministic_fixture(100 + lane as u64, slots, top_k);
            let mut desc = DraftSelectTreeLaneDesc::greedy(
                500 + lane as u32,
                if lane == 3 { 15 } else { 7 + lane * 2 },
                slots,
                top_k,
                DEFAULT_GREEDY_SLOPE,
                DEFAULT_GREEDY_INTERCEPTS,
            );
            if lane == 1 {
                // Lookup chain agreeing with top candidates + extending beyond 7 slots.
                let mut ltoks = vec![ids[0], ids[top_k + 1], 99991, ids[3 * top_k], 99992];
                ltoks.extend(90000..90007);
                desc = desc.with_lookup(12, &ltoks, sample_lookup_rates(false));
            } else if lane == 2 {
                // Softcap before correction + lookup.
                let ltoks = vec![ids[2], 88881, 88882, 88883];
                desc = desc
                    .with_softcap(Some(30.0), DraftSelectSoftcapMode::BeforeCorrection)
                    .with_lookup(8, &ltoks, sample_lookup_rates(false));
            } else if lane == 3 {
                // Softcap after correction, full 15-node budget.
                desc = desc.with_softcap(Some(25.0), DraftSelectSoftcapMode::AfterCorrection);
            }
            all_ids.extend_from_slice(&ids);
            all_unary.extend_from_slice(&unary);
            all_pairs.extend_from_slice(&pairs);
            descs.push(desc);
        }

        let mut ids_buf = device.buffer(all_ids.len() * 4).unwrap();
        let mut unary_buf = device.buffer(all_unary.len() * 4).unwrap();
        let mut pairs_buf = device.buffer(all_pairs.len() * 4).unwrap();
        ids_buf.write_u32(&all_ids).unwrap();
        unary_buf.write_f32(&all_unary).unwrap();
        pairs_buf.write_f32(&all_pairs).unwrap();

        let mut ws = DraftSelectTreeWorkspace::new(&device, lanes).unwrap();
        ws.write_lane_descs(&descs).unwrap();

        let shape = DraftSelectTreeShape::new(lanes, slots, top_k, true).unwrap();
        let encoder = device.encode().unwrap();
        assert!(encoder.supports_draft_select_tree());
        encode_draft_select_tree(
            &encoder,
            shape,
            ws.buffers(&ids_buf, &unary_buf, &pairs_buf),
        )
        .unwrap();
        encoder.finish().unwrap();

        let gpu_tokens = ws.verify_tokens.read_u32().unwrap();
        let gpu_parent_u32 = ws.verify_parent.read_u32().unwrap();
        let gpu_depths = ws.verify_depths.read_u32().unwrap();
        let gpu_masks = ws.verify_anc_masks.read_u32().unwrap();
        let gpu_widths = ws.verify_width.read_u32().unwrap();

        for lane in 0..lanes {
            let id_base = lane * slots * top_k;
            let pair_base = id_base * top_k;
            let expected = cpu_reference_greedy(
                &descs[lane],
                &all_ids[id_base..id_base + slots * top_k],
                &all_unary[id_base..id_base + slots * top_k],
                &all_pairs[pair_base..pair_base + slots * top_k * top_k],
            );
            let w = gpu_widths[lane] as usize;
            assert_eq!(w, expected.tokens.len(), "lane {lane} width mismatch");
            let out_base = lane * DRAFT_SELECT_MAX_WIDTH;
            let got_tokens = &gpu_tokens[out_base..out_base + w];
            let got_parent: Vec<i32> = gpu_parent_u32[out_base..out_base + w]
                .iter()
                .map(|&v| v as i32)
                .collect();
            let got_depths = &gpu_depths[out_base..out_base + w];
            let got_masks = &gpu_masks[out_base..out_base + w];
            assert_eq!(got_tokens, expected.tokens.as_slice(), "lane {lane} tokens");
            assert_eq!(got_parent, expected.parent, "lane {lane} parent");
            assert_eq!(got_depths, expected.depths.as_slice(), "lane {lane} depths");
            assert_eq!(
                got_masks,
                expected.anc_masks.as_slice(),
                "lane {lane} anc_masks"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_draft_select_tree_stochastic_gumbel4_matches_cpu_and_emits_spec_meta() {
        let device =
            Device::open(&required_draft_select_tree_kernels()).expect("open metal device");
        let slots = 7usize;
        let top_k = 16usize;
        let lanes = 4usize;

        let mut all_ids = Vec::new();
        let mut all_unary = Vec::new();
        let mut all_pairs = Vec::new();
        let mut descs = Vec::new();

        for lane in 0..lanes {
            let (ids, unary, pairs) = deterministic_fixture(777 + lane as u64, slots, top_k);
            let mut desc = DraftSelectTreeLaneDesc::stochastic(
                800 + lane as u32,
                15,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                if lane == 2 { 0.05 } else { 0.0 },
                0x1234_5678_9ABC_DEF0 ^ (lane as u64 * 0x101),
                100 + lane as u64 * 17,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            );
            if lane == 1 {
                // Lookup chain extending past 7 slots.
                let mut ltoks = vec![ids[0], ids[top_k + 2], 77701, ids[3 * top_k + 1], 77702];
                ltoks.extend(78000..78008);
                desc = desc.with_lookup(16, &ltoks, sample_lookup_rates(true));
            } else if lane == 3 {
                // Pure lookup-only lane (slots = 0, top_k = 0).
                desc.slots = 0;
                desc.top_k = 0;
                desc = desc.with_lookup(10, &[401, 402, 403, 404, 405], sample_lookup_rates(true));
            }
            all_ids.extend_from_slice(&ids);
            all_unary.extend_from_slice(&unary);
            all_pairs.extend_from_slice(&pairs);
            descs.push(desc);
        }

        let mut ids_buf = device.buffer(all_ids.len() * 4).unwrap();
        let mut unary_buf = device.buffer(all_unary.len() * 4).unwrap();
        let mut pairs_buf = device.buffer(all_pairs.len() * 4).unwrap();
        ids_buf.write_u32(&all_ids).unwrap();
        unary_buf.write_f32(&all_unary).unwrap();
        pairs_buf.write_f32(&all_pairs).unwrap();

        let mut ws = DraftSelectTreeWorkspace::new(&device, lanes).unwrap();
        ws.write_lane_descs(&descs).unwrap();

        let shape = DraftSelectTreeShape::new(lanes, slots, top_k, true).unwrap();
        let encoder = device.encode().unwrap();
        encode_draft_select_tree(
            &encoder,
            shape,
            ws.buffers(&ids_buf, &unary_buf, &pairs_buf),
        )
        .unwrap();
        encoder.finish().unwrap();

        let gpu_tokens = ws.verify_tokens.read_u32().unwrap();
        let gpu_parent_u32 = ws.verify_parent.read_u32().unwrap();
        let gpu_depths = ws.verify_depths.read_u32().unwrap();
        let gpu_masks = ws.verify_anc_masks.read_u32().unwrap();
        let gpu_widths = ws.verify_width.read_u32().unwrap();
        let meta_bytes = ws
            .spec_meta
            .read_range(0, lanes * SPEC_TREE_REJECT_META_BYTES)
            .unwrap();

        for lane in 0..lanes {
            let id_base = lane * slots * top_k;
            let pair_base = id_base * top_k;
            let expected = cpu_reference_stochastic(
                &descs[lane],
                &all_ids[id_base..id_base + slots * top_k],
                &all_unary[id_base..id_base + slots * top_k],
                &all_pairs[pair_base..pair_base + slots * top_k * top_k],
            );
            let w = gpu_widths[lane] as usize;
            assert_eq!(w, expected.tokens.len(), "lane {lane} width mismatch");
            let out_base = lane * DRAFT_SELECT_MAX_WIDTH;
            assert_eq!(
                &gpu_tokens[out_base..out_base + w],
                expected.tokens.as_slice(),
                "lane {lane} stochastic tokens"
            );
            let got_parent: Vec<i32> = gpu_parent_u32[out_base..out_base + w]
                .iter()
                .map(|&v| v as i32)
                .collect();
            assert_eq!(got_parent, expected.parent, "lane {lane} stochastic parent");
            assert_eq!(
                &gpu_depths[out_base..out_base + w],
                expected.depths.as_slice(),
                "lane {lane} stochastic depths"
            );
            assert_eq!(
                &gpu_masks[out_base..out_base + w],
                expected.anc_masks.as_slice(),
                "lane {lane} stochastic anc_masks"
            );

            // Verify packed `SpecTreeRejectMeta` (`cand_ids`, `edge_meta`, `row_meta`, `Q_k`, `row_steps`).
            let lane_meta_off = SpecTreeRejectMeta::lane_byte_offset(lane);
            let meta = SpecTreeRejectMeta::from_bytes(
                &meta_bytes[lane_meta_off..lane_meta_off + SPEC_TREE_REJECT_META_BYTES],
            )
            .unwrap();
            let mut edge_cursor = 0usize;
            for r in 0..w {
                let exp_cids = &expected.cand_ids[r];
                let exp_edges = &expected.edges[r];
                assert_eq!(
                    meta.row_meta[r][0] as usize,
                    exp_cids.len(),
                    "lane {lane} row {r} num_cands"
                );
                assert_eq!(
                    meta.row_meta[r][1] as usize,
                    exp_edges.len(),
                    "lane {lane} row {r} num_children"
                );
                assert_eq!(
                    meta.row_meta[r][2] as usize, edge_cursor,
                    "lane {lane} row {r} edge_offset"
                );
                assert_eq!(
                    meta.row_meta[r][3], expected.depths[r],
                    "lane {lane} row {r} depth"
                );
                assert_eq!(
                    meta.row_steps[r],
                    descs[lane].step_base + u64::from(expected.depths[r]),
                    "lane {lane} row {r} step"
                );
                assert_eq!(
                    &meta.cand_ids[r][..exp_cids.len()],
                    exp_cids.as_slice(),
                    "lane {lane} row {r} cand_ids"
                );
                for (ch_i, (exp_child_row, exp_slot, exp_probs)) in exp_edges.iter().enumerate() {
                    let e = edge_cursor + ch_i;
                    assert_eq!(
                        meta.edge_meta[e][0] as usize, *exp_child_row,
                        "lane {lane} edge {e} child_row"
                    );
                    assert_eq!(
                        meta.edge_meta[e][1] as usize, *exp_slot,
                        "lane {lane} edge {e} cand_slot"
                    );
                    for (c, &ep) in exp_probs.iter().enumerate() {
                        let gp = meta.cand_probs[e][c];
                        assert!(
                            (gp - ep).abs() <= 1.0e-5,
                            "lane {lane} edge {e} cand {c} prob mismatch: gpu={gp} cpu={ep}"
                        );
                    }
                }
                edge_cursor += exp_edges.len();
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_draft_select_tree_in_cb_dispatch_latency_is_under_budget() {
        let device =
            Device::open(&required_draft_select_tree_kernels()).expect("open metal device");
        let slots = 7usize;
        let top_k = 16usize;
        let (ids, unary, pairs) = deterministic_fixture(4242, slots, top_k);
        let desc = DraftSelectTreeLaneDesc::stochastic(
            999,
            15,
            slots,
            top_k,
            0.6,
            20,
            0.95,
            0.0,
            0xCAFE_BABE,
            50,
            DEFAULT_SAMPLED_SLOPE,
            DEFAULT_SAMPLED_INTERCEPTS,
        );
        let mut ids_buf = device.buffer(ids.len() * 4).unwrap();
        let mut unary_buf = device.buffer(unary.len() * 4).unwrap();
        let mut pairs_buf = device.buffer(pairs.len() * 4).unwrap();
        ids_buf.write_u32(&ids).unwrap();
        unary_buf.write_f32(&unary).unwrap();
        pairs_buf.write_f32(&pairs).unwrap();

        let mut ws = DraftSelectTreeWorkspace::new(&device, 1).unwrap();
        ws.write_lane_descs(&[desc]).unwrap();
        let shape = DraftSelectTreeShape::new(1, slots, top_k, true).unwrap();

        // Warm up GPU DVFS clocks with a parallel 64-lane burst (simulating active inference
        // where drafter scoring just ran in the same command buffer).
        let warm_lanes = 64usize;
        let warm_ids: Vec<u32> = ids
            .iter()
            .copied()
            .cycle()
            .take(warm_lanes * ids.len())
            .collect();
        let warm_unary: Vec<f32> = unary
            .iter()
            .copied()
            .cycle()
            .take(warm_lanes * unary.len())
            .collect();
        let warm_pairs: Vec<f32> = pairs
            .iter()
            .copied()
            .cycle()
            .take(warm_lanes * pairs.len())
            .collect();
        let mut warm_ids_buf = device.buffer(warm_ids.len() * 4).unwrap();
        let mut warm_unary_buf = device.buffer(warm_unary.len() * 4).unwrap();
        let mut warm_pairs_buf = device.buffer(warm_pairs.len() * 4).unwrap();
        warm_ids_buf.write_u32(&warm_ids).unwrap();
        warm_unary_buf.write_f32(&warm_unary).unwrap();
        warm_pairs_buf.write_f32(&warm_pairs).unwrap();
        let mut warm_ws = DraftSelectTreeWorkspace::new(&device, warm_lanes).unwrap();
        warm_ws.write_lane_descs(&vec![desc; warm_lanes]).unwrap();
        let warm_shape = DraftSelectTreeShape::new(warm_lanes, slots, top_k, true).unwrap();
        for _ in 0..16 {
            let enc = device.encode().unwrap();
            for _ in 0..8 {
                encode_draft_select_tree(
                    &enc,
                    warm_shape,
                    warm_ws.buffers(&warm_ids_buf, &warm_unary_buf, &warm_pairs_buf),
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        const REPS: usize = 64;
        let mut measure_median_us = |lane_desc: DraftSelectTreeLaneDesc| -> f64 {
            ws.write_lane_descs(&[lane_desc]).unwrap();
            let mut samples = Vec::with_capacity(7);
            for _ in 0..7 {
                let enc = device.encode().unwrap();
                for _ in 0..REPS {
                    encode_draft_select_tree(
                        &enc,
                        shape,
                        ws.buffers(&ids_buf, &unary_buf, &pairs_buf),
                    )
                    .unwrap();
                }
                let t = enc.finish_timed().unwrap();
                samples.push(((t.gpu_end_seconds - t.gpu_start_seconds) * 1.0e6) / (REPS as f64));
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        };

        let stoch_gpu_us = measure_median_us(desc);
        let greedy_desc = DraftSelectTreeLaneDesc::greedy(
            999,
            15,
            slots,
            top_k,
            DEFAULT_GREEDY_SLOPE,
            DEFAULT_GREEDY_INTERCEPTS,
        );
        let greedy_gpu_us = measure_median_us(greedy_desc);

        assert!(
            stoch_gpu_us < 150.0,
            "draft_select_tree_gpu stochastic W=16 in-CB GPU latency {stoch_gpu_us:.2} us exceeded 150 us budget"
        );
        assert!(
            greedy_gpu_us < 150.0,
            "draft_select_tree_gpu greedy W=16 in-CB GPU latency {greedy_gpu_us:.2} us exceeded 150 us budget"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_draft_select_tree_marginal_cost_pruning_matches_cpu_bit_exact() {
        let device =
            Device::open(&required_draft_select_tree_kernels()).expect("open metal device");
        let slots = 7usize;
        let top_k = 16usize;

        for is_stochastic in [false, true] {
            let lanes = 6usize;
            let mut all_ids = Vec::new();
            let mut all_unary = Vec::new();
            let mut all_pairs = Vec::new();
            let mut descs = Vec::new();
            let mut unpruned_descs = Vec::new();

            let configs: [(f32, usize, bool); 6] = [
                (0.0, 0, false),
                (0.12, 1, false),
                (0.30, 1, true),
                (0.55, 2, false),
                (0.85, 0, true),
                (0.94, 3, false),
            ];

            for (lane, &(floor, min_nodes, use_lookup)) in configs.iter().enumerate() {
                let (ids, unary, pairs) =
                    deterministic_fixture(9090 + (lane as u64) * 31, slots, top_k);
                let mut base_desc = if is_stochastic {
                    DraftSelectTreeLaneDesc::stochastic(
                        600 + lane as u32,
                        15,
                        slots,
                        top_k,
                        0.65,
                        20,
                        0.95,
                        0.0,
                        0xABCD_EF01_2345_6789 ^ (lane as u64 * 0x333),
                        50 + lane as u64 * 11,
                        DEFAULT_SAMPLED_SLOPE,
                        DEFAULT_SAMPLED_INTERCEPTS,
                    )
                } else {
                    DraftSelectTreeLaneDesc::greedy(
                        600 + lane as u32,
                        15,
                        slots,
                        top_k,
                        DEFAULT_GREEDY_SLOPE,
                        DEFAULT_GREEDY_INTERCEPTS,
                    )
                };
                if use_lookup {
                    let mut ltoks: Vec<u32> = (0..slots).map(|s| ids[s * top_k]).collect();
                    ltoks.extend(66006..66014);
                    let high_repeat_rates = [[0.995, 0.950, 0.930, 0.985]; 6];
                    base_desc = base_desc.with_lookup(64, &ltoks, high_repeat_rates);
                }
                unpruned_descs.push(base_desc);
                descs.push(base_desc.with_marginal_cost_pruning(floor, min_nodes));
                all_ids.extend_from_slice(&ids);
                all_unary.extend_from_slice(&unary);
                all_pairs.extend_from_slice(&pairs);
            }

            let mut ids_buf = device.buffer(all_ids.len() * 4).unwrap();
            let mut unary_buf = device.buffer(all_unary.len() * 4).unwrap();
            let mut pairs_buf = device.buffer(all_pairs.len() * 4).unwrap();
            ids_buf.write_u32(&all_ids).unwrap();
            unary_buf.write_f32(&all_unary).unwrap();
            pairs_buf.write_f32(&all_pairs).unwrap();

            let mut ws = DraftSelectTreeWorkspace::new(&device, lanes).unwrap();
            ws.write_lane_descs(&descs).unwrap();
            let shape = DraftSelectTreeShape::new(lanes, slots, top_k, is_stochastic).unwrap();
            let enc = device.encode().unwrap();
            encode_draft_select_tree(&enc, shape, ws.buffers(&ids_buf, &unary_buf, &pairs_buf))
                .unwrap();
            enc.finish().unwrap();

            let gpu_tokens = ws.verify_tokens.read_u32().unwrap();
            let gpu_parent_u32 = ws.verify_parent.read_u32().unwrap();
            let gpu_depths = ws.verify_depths.read_u32().unwrap();
            let gpu_masks = ws.verify_anc_masks.read_u32().unwrap();
            let gpu_widths = ws.verify_width.read_u32().unwrap();
            let meta_bytes = is_stochastic.then(|| {
                ws.spec_meta
                    .read_range(0, lanes * SPEC_TREE_REJECT_META_BYTES)
                    .unwrap()
            });

            let mut saw_strictly_pruned = false;
            for (lane, &(floor, min_nodes, use_lookup)) in configs.iter().enumerate() {
                let id_base = lane * slots * top_k;
                let pair_base = id_base * top_k;
                let expected = if is_stochastic {
                    cpu_reference_stochastic(
                        &descs[lane],
                        &all_ids[id_base..id_base + slots * top_k],
                        &all_unary[id_base..id_base + slots * top_k],
                        &all_pairs[pair_base..pair_base + slots * top_k * top_k],
                    )
                } else {
                    cpu_reference_greedy(
                        &descs[lane],
                        &all_ids[id_base..id_base + slots * top_k],
                        &all_unary[id_base..id_base + slots * top_k],
                        &all_pairs[pair_base..pair_base + slots * top_k * top_k],
                    )
                };
                let unpruned = if is_stochastic {
                    cpu_reference_stochastic(
                        &unpruned_descs[lane],
                        &all_ids[id_base..id_base + slots * top_k],
                        &all_unary[id_base..id_base + slots * top_k],
                        &all_pairs[pair_base..pair_base + slots * top_k * top_k],
                    )
                } else {
                    cpu_reference_greedy(
                        &unpruned_descs[lane],
                        &all_ids[id_base..id_base + slots * top_k],
                        &all_unary[id_base..id_base + slots * top_k],
                        &all_pairs[pair_base..pair_base + slots * top_k * top_k],
                    )
                };

                let w = gpu_widths[lane] as usize;
                assert_eq!(
                    w,
                    expected.tokens.len(),
                    "mode={is_stochastic} lane={lane} width mismatch"
                );
                if floor == 0.0 {
                    assert_eq!(expected, unpruned, "floor=0.0 must be bit-identical");
                } else {
                    assert!(w > min_nodes.min(unpruned.tokens.len().saturating_sub(1)));
                    assert!(w <= unpruned.tokens.len());
                    if w < unpruned.tokens.len() {
                        saw_strictly_pruned = true;
                    }
                    if use_lookup && (floor - 0.30).abs() < 1.0e-6 {
                        assert!(
                            expected.depths.iter().copied().max().unwrap_or(0) >= 8,
                            "high-est lookup chain must survive floor=0.30 past depth 7"
                        );
                    }
                }

                let out_base = lane * DRAFT_SELECT_MAX_WIDTH;
                let got_parent: Vec<i32> = gpu_parent_u32[out_base..out_base + w]
                    .iter()
                    .map(|&v| v as i32)
                    .collect();
                for (r, &p) in got_parent.iter().enumerate() {
                    if r == 0 {
                        assert_eq!(p, -1);
                    } else {
                        assert!(p >= 0 && (p as usize) < r);
                    }
                }
                assert_eq!(
                    &gpu_tokens[out_base..out_base + w],
                    expected.tokens.as_slice(),
                    "mode={is_stochastic} lane={lane} tokens"
                );
                assert_eq!(
                    got_parent, expected.parent,
                    "mode={is_stochastic} lane={lane} parent"
                );
                assert_eq!(
                    &gpu_depths[out_base..out_base + w],
                    expected.depths.as_slice(),
                    "mode={is_stochastic} lane={lane} depths"
                );
                assert_eq!(
                    &gpu_masks[out_base..out_base + w],
                    expected.anc_masks.as_slice(),
                    "mode={is_stochastic} lane={lane} anc_masks"
                );

                if let Some(ref mb) = meta_bytes {
                    let lane_meta_off = SpecTreeRejectMeta::lane_byte_offset(lane);
                    let meta = SpecTreeRejectMeta::from_bytes(
                        &mb[lane_meta_off..lane_meta_off + SPEC_TREE_REJECT_META_BYTES],
                    )
                    .unwrap();
                    let mut edge_cursor = 0usize;
                    for r in 0..w {
                        let exp_cids = &expected.cand_ids[r];
                        let exp_edges = &expected.edges[r];
                        assert_eq!(meta.row_meta[r][0] as usize, exp_cids.len());
                        assert_eq!(meta.row_meta[r][1] as usize, exp_edges.len());
                        assert_eq!(meta.row_meta[r][2] as usize, edge_cursor);
                        assert_eq!(meta.row_meta[r][3], expected.depths[r]);
                        assert_eq!(&meta.cand_ids[r][..exp_cids.len()], exp_cids.as_slice());
                        for (ch_i, (exp_child_row, exp_slot, exp_probs)) in
                            exp_edges.iter().enumerate()
                        {
                            let e = edge_cursor + ch_i;
                            assert!(*exp_child_row < w);
                            assert_eq!(meta.edge_meta[e][0] as usize, *exp_child_row);
                            assert_eq!(meta.edge_meta[e][1] as usize, *exp_slot);
                            for (c, &ep) in exp_probs.iter().enumerate() {
                                assert!((meta.cand_probs[e][c] - ep).abs() <= 1.0e-5);
                            }
                        }
                        edge_cursor += exp_edges.len();
                    }
                }
            }
            assert!(
                saw_strictly_pruned,
                "mode={is_stochastic} must strictly prune trailing low-gain nodes on positive floor"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_linear_chain_greedy_stochastic_and_lookup_corroboration_parity() {
        let device = Device::open(DRAFT_SELECT_TREE_KERNELS).expect("open Metal device");
        let lanes = 4usize;
        let slots = 7usize;
        let top_k = 16usize;

        let mut ids = vec![0u32; lanes * slots * top_k];
        let mut unary = vec![0.0f32; lanes * slots * top_k];
        let mut pairs = vec![0.0f32; lanes * slots * top_k * top_k];
        for l in 0..lanes {
            for s in 0..slots {
                for k in 0..top_k {
                    let base = (l * slots + s) * top_k + k;
                    ids[base] = (1000 + l * 100 + s * 20 + k) as u32;
                    // Make candidate 0 strongly dominant at step 0 for lanes 1 & 3 (corroborated lookup),
                    // and candidate 0 dominant over an absent lookup token for lane 2 (uncorroborated).
                    unary[base] = if k == 0 {
                        3.5 - 0.1 * (s as f32)
                    } else {
                        1.0 - 0.15 * (k as f32) + 0.05 * ((l + s) as f32)
                    };
                    for p in 0..top_k {
                        let poff = ((l * slots + s) * top_k + p) * top_k + k;
                        pairs[poff] = 0.02 * (((p + k + s) % 5) as f32);
                    }
                }
            }
        }

        let lookup_corrob_toks: Vec<u32> = (0..12)
            .map(|i| {
                if i == 0 {
                    ids[slots * top_k]
                } else {
                    5000 + i as u32
                }
            })
            .collect();
        let lookup_corrob_stoch: Vec<u32> = (0..12)
            .map(|i| {
                if i == 0 {
                    ids[3 * slots * top_k]
                } else {
                    6000 + i as u32
                }
            })
            .collect();
        let lookup_uncorrob: Vec<u32> = (0..10).map(|i| 9900 + i as u32).collect();
        let zero_rates =
            [[0.0f32; DRAFT_SELECT_LOOKUP_AGREEMENTS]; DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS];

        // Lane 0: greedy linear chain without lookup (`max_nodes = 5`, `w = 6`)
        // Lane 1: greedy linear chain WITH corroborated wide lookup (`max_nodes = 12`, `w = 13`)
        // Lane 2: stochastic linear chain WITH uncorroborated lookup (`max_nodes = 10`, falls back to `w = 1 + slots = 8`)
        // Lane 3: stochastic linear chain WITH corroborated wide lookup (`max_nodes = 12`, `w = 13`, point-mass q=1.0)
        let descs = vec![
            DraftSelectTreeLaneDesc::greedy(42, 5, slots, top_k, 1.0, [0.0; 7])
                .with_linear_chain(true, false),
            DraftSelectTreeLaneDesc::greedy(43, 12, slots, top_k, 1.0, [0.0; 7])
                .with_lookup(8, &lookup_corrob_toks, zero_rates)
                .with_linear_chain(true, true),
            DraftSelectTreeLaneDesc::stochastic(
                44, 10, slots, top_k, 0.6, 20, 0.95, 0.0, 1234, 10, 1.0, [0.0; 7],
            )
            .with_lookup(8, &lookup_uncorrob, zero_rates)
            .with_linear_chain(true, true),
            DraftSelectTreeLaneDesc::stochastic(
                45, 12, slots, top_k, 0.6, 20, 0.95, 0.0, 5678, 20, 1.0, [0.0; 7],
            )
            .with_lookup(8, &lookup_corrob_stoch, zero_rates)
            .with_linear_chain(true, true),
        ];

        let ids_buf = device
            .buffer_from_bytes(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let unary_buf = device
            .buffer_from_bytes(
                &unary
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let pairs_buf = device
            .buffer_from_bytes(
                &pairs
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let mut ws = DraftSelectTreeWorkspace::new(&device, lanes).unwrap();
        ws.write_lane_descs(&descs).unwrap();

        let shape = DraftSelectTreeShape::new(lanes, slots, top_k, true).unwrap();
        let enc = device.encode().unwrap();
        encode_draft_select_tree(&enc, shape, ws.buffers(&ids_buf, &unary_buf, &pairs_buf))
            .unwrap();
        enc.finish().unwrap();

        let widths: Vec<u32> = ws
            .verify_width
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let tokens: Vec<u32> = ws
            .verify_tokens
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let parents: Vec<i32> = ws
            .verify_parent
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let depths: Vec<u32> = ws
            .verify_depths
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let masks: Vec<u32> = ws
            .verify_anc_masks
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let meta_bytes = ws.spec_meta.read_bytes();

        // Lane 0: greedy linear chain, width 6
        assert_eq!(widths[0], 6);
        assert_eq!(tokens[0], 42);
        for r in 0..6 {
            assert_eq!(parents[r], r as i32 - 1);
            assert_eq!(depths[r], r as u32);
            assert_eq!(masks[r], (1u32 << (r + 1)) - 1);
            if r > 0 {
                assert_eq!(tokens[r], ids[(r - 1) * top_k]);
            }
        }

        // Lane 1: greedy corroborated wide lookup, width 13
        assert_eq!(widths[1], 13);
        assert_eq!(tokens[16], 43);
        assert_eq!(&tokens[17..29], &lookup_corrob_toks[..12]);

        // Lane 2: stochastic uncorroborated lookup -> falls back to DFlash2 chain width 1 + slots = 8
        assert_eq!(widths[2], 8);
        assert_eq!(tokens[32], 44);
        let meta2 = SpecTreeRejectMeta::from_bytes(
            &meta_bytes[SpecTreeRejectMeta::lane_byte_offset(2)
                ..SpecTreeRejectMeta::lane_byte_offset(2) + SPEC_TREE_REJECT_META_BYTES],
        )
        .unwrap();
        for r in 0..7 {
            let n_cands = meta2.row_meta[r][0] as usize;
            assert!(n_cands >= 1 && n_cands <= top_k);
            assert_eq!(meta2.row_meta[r][1], 1);
            assert_eq!(meta2.row_meta[r][2] as usize, r);
            assert_eq!(meta2.row_meta[r][3] as usize, r);
            assert_eq!(meta2.row_steps[r], 10 + r as u64);
            let child_row = meta2.edge_meta[r][0] as usize;
            let cand_slot = meta2.edge_meta[r][1] as usize;
            assert_eq!(child_row, r + 1);
            assert_eq!(meta2.cand_ids[r][cand_slot], tokens[32 + r + 1]);
            let p_sum: f32 = meta2.cand_probs[r][..n_cands].iter().sum();
            assert!(
                (p_sum - 1.0).abs() <= 1e-5,
                "lane 2 row {r} prob sum = {p_sum}"
            );
        }
        assert_eq!(meta2.row_meta[7][1], 0, "leaf row must have 0 children");
        assert_eq!(meta2.row_steps[7], 17);

        // Lane 3: stochastic corroborated wide lookup -> width 13, lossless point-mass q = 1.0
        assert_eq!(widths[3], 13);
        assert_eq!(tokens[48], 45);
        assert_eq!(&tokens[49..61], &lookup_corrob_stoch[..12]);
        let meta3 = SpecTreeRejectMeta::from_bytes(
            &meta_bytes[SpecTreeRejectMeta::lane_byte_offset(3)
                ..SpecTreeRejectMeta::lane_byte_offset(3) + SPEC_TREE_REJECT_META_BYTES],
        )
        .unwrap();
        for (r, &expected_tok) in lookup_corrob_stoch.iter().enumerate().take(12) {
            assert_eq!(meta3.row_meta[r], [1, 1, r as u32, r as u32]);
            assert_eq!(meta3.row_steps[r], 20 + r as u64);
            assert_eq!(meta3.edge_meta[r], [(r + 1) as u32, 0]);
            assert_eq!(meta3.cand_ids[r][0], expected_tok);
            assert_eq!(meta3.cand_probs[r][0], 1.0);
        }
        assert_eq!(meta3.row_meta[12][1], 0);
        assert_eq!(meta3.row_steps[12], 32);
    }

    #[test]
    fn gpu_draft_select_tree_eos_mask_excludes_eos_in_greedy_and_stochastic_modes() {
        let Some(device) = Device::open(&[DRAFT_SELECT_TREE_KERNEL]).ok().filter(|d| {
            d.max_threads_per_threadgroup(DRAFT_SELECT_TREE_KERNEL)
                .is_some()
        }) else {
            return;
        };
        let slots = 7usize;
        let top_k = 16usize;
        let eos0 = 248_044u32;
        let eos1 = 248_046u32;
        let mut ids = vec![0u32; 4 * slots * top_k];
        let mut unary = vec![0.0f32; 4 * slots * top_k];
        let pairs = vec![0.0f32; 4 * slots * top_k * top_k];
        for lane in 0..4 {
            for s in 0..slots {
                let base = (lane * slots + s) * top_k;
                // Place both EOS tokens at the highest unary scores (slots 0 and 1).
                ids[base] = eos0;
                unary[base] = 10.0;
                ids[base + 1] = eos1;
                unary[base + 1] = 9.0;
                for c in 2..top_k {
                    ids[base + c] = 500 + (s as u32) * 32 + c as u32;
                    unary[base + c] = 4.0 - (c as f32) * 0.25;
                }
            }
        }
        let descs = vec![
            // Lane 0: linear greedy with EOS mask
            DraftSelectTreeLaneDesc::greedy(
                10,
                5,
                slots,
                top_k,
                DEFAULT_GREEDY_SLOPE,
                DEFAULT_GREEDY_INTERCEPTS,
            )
            .with_linear_chain(true, false)
            .with_eos_mask(&[eos0, eos1]),
            // Lane 1: linear stochastic with EOS mask
            DraftSelectTreeLaneDesc::stochastic(
                11,
                5,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                0.0,
                77,
                0,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            )
            .with_linear_chain(true, false)
            .with_eos_mask(&[eos0, eos1]),
            // Lane 2: tree greedy with EOS mask
            DraftSelectTreeLaneDesc::greedy(
                12,
                5,
                slots,
                top_k,
                DEFAULT_GREEDY_SLOPE,
                DEFAULT_GREEDY_INTERCEPTS,
            )
            .with_eos_mask(&[eos0, eos1]),
            // Lane 3: tree stochastic with EOS mask
            DraftSelectTreeLaneDesc::stochastic(
                13,
                5,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                0.0,
                88,
                0,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            )
            .with_eos_mask(&[eos0, eos1]),
        ];
        let mut ws = DraftSelectTreeWorkspace::new(&device, 4).unwrap();
        ws.write_lane_descs(&descs).unwrap();
        let ids_buf = device
            .buffer_from_bytes(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let unary_buf = device
            .buffer_from_bytes(
                &unary
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let pairs_buf = device
            .buffer_from_bytes(
                &pairs
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let shape = DraftSelectTreeShape::new(4, slots, top_k, true).unwrap();
        let enc = device.encode().unwrap();
        encode_draft_select_tree(&enc, shape, ws.buffers(&ids_buf, &unary_buf, &pairs_buf))
            .unwrap();
        enc.finish().unwrap();

        let widths: Vec<u32> = ws
            .verify_width
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let tokens: Vec<u32> = ws
            .verify_tokens
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let meta_bytes = ws.spec_meta.read_bytes();

        for lane in 0..4 {
            let w = widths[lane] as usize;
            assert_eq!(w, 6, "lane {lane} width");
            let slice = &tokens[lane * DRAFT_SELECT_MAX_WIDTH..lane * DRAFT_SELECT_MAX_WIDTH + w];
            for &tok in &slice[1..] {
                assert_ne!(tok, eos0, "lane {lane} emitted masked eos0");
                assert_ne!(tok, eos1, "lane {lane} emitted masked eos1");
            }
        }
        // Stochastic lanes (1 and 3) must renormalize SpecTreeRejectMeta over non-EOS candidates.
        for lane in [1usize, 3usize] {
            let meta = SpecTreeRejectMeta::from_bytes(
                &meta_bytes[SpecTreeRejectMeta::lane_byte_offset(lane)
                    ..SpecTreeRejectMeta::lane_byte_offset(lane) + SPEC_TREE_REJECT_META_BYTES],
            )
            .unwrap();
            for r in 0..6 {
                let n_cands = meta.row_meta[r][0] as usize;
                let n_children = meta.row_meta[r][1] as usize;
                if n_children > 0 {
                    assert!(n_cands > 0);
                    for &cand_id in &meta.cand_ids[r][..n_cands] {
                        assert_ne!(cand_id, eos0);
                        assert_ne!(cand_id, eos1);
                    }
                    let sum: f32 = meta.cand_probs[r][..n_cands].iter().sum();
                    assert!(
                        (sum - 1.0).abs() <= 1e-4,
                        "lane {lane} row {r} prob sum = {sum}"
                    );
                }
            }
        }
    }

    #[test]
    fn shape_and_meta_validation_rejects_invalid_inputs() {
        assert!(DraftSelectTreeShape::new(0, 7, 16, true).is_err());
        assert!(DraftSelectTreeShape::new(1, DRAFT_SELECT_MAX_POSITIONS + 1, 16, true).is_err());
        assert!(DraftSelectTreeShape::new(1, 7, DRAFT_SELECT_MAX_TOP_K + 1, true).is_err());
        assert!(SpecTreeRejectMeta::from_bytes(&[0u8; 16]).is_err());
        assert!(DraftSelectPoolParams::new(
            0,
            1,
            16,
            &[16],
            &[1],
            &[0],
            &[15.0; 17],
            0.0,
            0.0,
            0,
            false,
            false,
        )
        .is_err());
        assert!(DraftSelectPoolParams::new(
            2,
            2,
            DRAFT_SELECT_POOL_MAX_TOTAL_ROWS + 1,
            &[16, 16],
            &[1, 1],
            &[0, 0],
            &[15.0; 33],
            0.0,
            0.0,
            0,
            false,
            false,
        )
        .is_err());
        let valid_pool = DraftSelectPoolParams::new(
            2,
            16,
            16,
            &[16, 16],
            &[1, 1],
            &[64_000, 64_000],
            &[18.0; 33],
            0.05,
            0.03,
            0b10,
            true,
            true,
        )
        .unwrap();
        assert_eq!(valid_pool.to_bytes().len(), DRAFT_SELECT_POOL_PARAMS_BYTES);
    }

    #[test]
    fn gpu_branched_neural_tree_w16_matches_cpu_greedy_and_stochastic_without_lookup() {
        let device = Device::open(DRAFT_SELECT_TREE_KERNELS).expect("open Metal device");
        let lanes = 4usize;
        let slots = 7usize;
        let top_k = 16usize;

        let mut ids = vec![0u32; lanes * slots * top_k];
        let mut unary = vec![0.0f32; lanes * slots * top_k];
        let mut pairs = vec![0.0f32; lanes * slots * top_k * top_k];

        // Moderate-entropy logits where top-2/top-3 candidates compete at each of the
        // 7 DFlash2 slots so a 16-node branched tree forms without any suffix lookup.
        for lane in 0..lanes {
            for s in 0..slots {
                let base = (lane * slots + s) * top_k;
                for c in 0..top_k {
                    ids[base + c] = 2_000 + (lane as u32) * 512 + (s as u32) * 32 + c as u32;
                    let spread = if s % 2 == 0 { 0.42 } else { 0.55 };
                    unary[base + c] = 3.2 - (c as f32) * spread;
                }
                for p in 0..top_k {
                    let pbase = ((lane * slots + s) * top_k + p) * top_k;
                    for c in 0..top_k {
                        pairs[pbase + c] = if (p + c) % 3 == 0 { 0.18 } else { -0.05 };
                    }
                }
            }
        }

        // Lane 0: greedy W=16 neural tree, no lookup
        // Lane 1: stochastic (T=0.6, top_p=0.95, top_k=20) W=16 neural tree, no lookup
        // Lane 2: greedy W=16 neural tree with uncorroborated lookup + ALLOW_WIDE_LOOKUP
        //         (must STILL expand to W=16 branched neural tree instead of clamping to slots=7!)
        // Lane 3: stochastic W=16 neural tree with uncorroborated lookup + ALLOW_WIDE_LOOKUP
        let uncorroborated_lookup = [99_901u32; 15];
        let zero_rates = [[0.0f32; 4]; 6];
        let descs = vec![
            DraftSelectTreeLaneDesc::greedy(
                101,
                15,
                slots,
                top_k,
                DEFAULT_GREEDY_SLOPE,
                DEFAULT_GREEDY_INTERCEPTS,
            ),
            DraftSelectTreeLaneDesc::stochastic(
                102,
                15,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                0.0,
                0xBEEF_1234,
                42,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            ),
            DraftSelectTreeLaneDesc::greedy(
                103,
                15,
                slots,
                top_k,
                DEFAULT_GREEDY_SLOPE,
                DEFAULT_GREEDY_INTERCEPTS,
            )
            .with_linear_chain(false, true)
            .with_lookup(5, &uncorroborated_lookup, zero_rates),
            DraftSelectTreeLaneDesc::stochastic(
                104,
                15,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                0.0,
                0xCAFE_5678,
                77,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            )
            .with_linear_chain(false, true)
            .with_lookup(5, &uncorroborated_lookup, zero_rates),
        ];

        let ids_buf = device
            .buffer_from_bytes(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let unary_buf = device
            .buffer_from_bytes(
                &unary
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let pairs_buf = device
            .buffer_from_bytes(
                &pairs
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let mut ws = DraftSelectTreeWorkspace::new(&device, lanes).unwrap();
        ws.write_lane_descs(&descs).unwrap();
        let shape = DraftSelectTreeShape::new(lanes, slots, top_k, true).unwrap();
        let enc = device.encode().unwrap();
        encode_draft_select_tree(&enc, shape, ws.buffers(&ids_buf, &unary_buf, &pairs_buf))
            .unwrap();
        enc.finish().unwrap();

        let widths: Vec<u32> = ws
            .verify_width
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let tokens: Vec<u32> = ws
            .verify_tokens
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let parents: Vec<i32> = ws
            .verify_parent
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let depths: Vec<u32> = ws
            .verify_depths
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let masks: Vec<u32> = ws
            .verify_anc_masks
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let estimates: Vec<f32> = ws
            .verify_estimates
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let meta_bytes = ws.spec_meta.read_bytes();

        for (lane, desc) in descs.iter().enumerate() {
            let id_off = lane * slots * top_k;
            let pair_off = id_off * top_k;
            let is_stoch = desc.temperature > 0.0;
            let expected = if is_stoch {
                cpu_reference_stochastic(
                    desc,
                    &ids[id_off..id_off + slots * top_k],
                    &unary[id_off..id_off + slots * top_k],
                    &pairs[pair_off..pair_off + slots * top_k * top_k],
                )
            } else {
                cpu_reference_greedy(
                    desc,
                    &ids[id_off..id_off + slots * top_k],
                    &unary[id_off..id_off + slots * top_k],
                    &pairs[pair_off..pair_off + slots * top_k * top_k],
                )
            };

            let w = widths[lane] as usize;
            assert_eq!(
                w, 16,
                "lane {lane} must expand full W=16 branched neural tree without lookup, got {w}"
            );
            assert_eq!(w, expected.tokens.len(), "lane {lane} width vs CPU ref");

            let base = lane * DRAFT_SELECT_MAX_WIDTH;
            let got_toks = &tokens[base..base + w];
            let got_par = &parents[base..base + w];
            let got_dep = &depths[base..base + w];
            let got_mask = &masks[base..base + w];
            let got_est = &estimates[base..base + w];

            assert_eq!(got_toks, expected.tokens.as_slice(), "lane {lane} tokens");
            assert_eq!(got_par, expected.parent.as_slice(), "lane {lane} parents");
            assert_eq!(got_dep, expected.depths.as_slice(), "lane {lane} depths");
            assert_eq!(
                got_mask,
                expected.anc_masks.as_slice(),
                "lane {lane} anc_masks"
            );

            // Structural invariants: genuine branching (`max_depth <= slots = 7`, `w = 16`),
            // valid ancestor masks, zero duplicate `(parent, token)` siblings, parent est >= child est.
            let max_depth = got_dep.iter().copied().max().unwrap_or(0) as usize;
            assert!(
                max_depth <= slots,
                "lane {lane} branched neural tree max_depth {max_depth} exceeds slots {slots}"
            );
            assert!((got_est[0] - 1.0).abs() < 1e-6);
            let mut seen_edges = std::collections::BTreeSet::new();
            for r in 1..w {
                let p = got_par[r];
                assert!(p >= 0 && (p as usize) < r, "lane {lane} row {r} parent {p}");
                let pu = p as usize;
                assert_eq!(got_dep[r], got_dep[pu] + 1);
                assert_eq!(got_mask[r], got_mask[pu] | (1u32 << r));
                assert!(
                    seen_edges.insert((pu, got_toks[r])),
                    "lane {lane} duplicate sibling edge ({pu}, {})",
                    got_toks[r]
                );
                assert!(
                    got_est[r].is_finite() && got_est[r] >= 0.0 && got_est[r] <= got_est[pu] + 1e-6,
                    "lane {lane} row {r} estimate {} > parent estimate {}",
                    got_est[r],
                    got_est[pu]
                );
            }

            if is_stoch {
                let meta = SpecTreeRejectMeta::from_bytes(
                    &meta_bytes[SpecTreeRejectMeta::lane_byte_offset(lane)
                        ..SpecTreeRejectMeta::lane_byte_offset(lane) + SPEC_TREE_REJECT_META_BYTES],
                )
                .unwrap();
                for (r, &expected_dep) in got_dep.iter().enumerate().take(w) {
                    let [n_cands, n_ch, e_off, dep] = meta.row_meta[r];
                    assert_eq!(dep, expected_dep);
                    assert_eq!(meta.row_steps[r], desc.step_base + u64::from(dep));
                    for j in 0..(n_ch as usize) {
                        let e = e_off as usize + j;
                        let child_row = meta.edge_meta[e][0] as usize;
                        let cand_slot = meta.edge_meta[e][1] as usize;
                        assert!(child_row < w && got_par[child_row] == r as i32);
                        assert_eq!(meta.cand_ids[r][cand_slot], got_toks[child_row]);
                        let psum: f32 = meta.cand_probs[e][..(n_cands as usize)].iter().sum();
                        assert!((psum - 1.0).abs() <= 1e-4);
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_draft_select_tree_pool_rows_allocates_asymmetric_m16_tile_and_compacts_spec_meta() {
        let device = Device::open(DRAFT_SELECT_TREE_KERNELS).expect("open Metal device");
        let lanes = 2usize;
        let slots = 7usize;
        let top_k = 16usize;

        let mut ids = vec![0u32; lanes * slots * top_k];
        let mut unary = vec![0.0f32; lanes * slots * top_k];
        let pairs = vec![0.0f32; lanes * slots * top_k * top_k];

        // Lane 0: high-confidence branched neural tree (strong top-2/top-3 candidates).
        for s in 0..slots {
            let base = s * top_k;
            ids[base] = 3_000 + (s as u32) * 32;
            unary[base] = 4.5;
            ids[base + 1] = 3_001 + (s as u32) * 32;
            unary[base + 1] = 3.8;
            for c in 2..top_k {
                ids[base + c] = 3_000 + (s as u32) * 32 + c as u32;
                unary[base + c] = -2.0 - (c as f32) * 0.25;
            }
        }
        // Lane 1: low-confidence high-entropy logits (flat distribution over 16 candidates).
        for s in 0..slots {
            let base = (slots + s) * top_k;
            for c in 0..top_k {
                ids[base + c] = 6_000 + (s as u32) * 32 + c as u32;
                unary[base + c] = 0.08 - (c as f32) * 0.01;
            }
        }

        let descs = vec![
            DraftSelectTreeLaneDesc::stochastic(
                501,
                15,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                0.0,
                0x1111_2222,
                10,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            )
            .with_deterministic_estimates(true),
            DraftSelectTreeLaneDesc::stochastic(
                502,
                15,
                slots,
                top_k,
                0.6,
                20,
                0.95,
                0.0,
                0x3333_4444,
                20,
                DEFAULT_SAMPLED_SLOPE,
                DEFAULT_SAMPLED_INTERCEPTS,
            )
            .with_deterministic_estimates(true),
        ];

        let ids_buf = device
            .buffer_from_bytes(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let unary_buf = device
            .buffer_from_bytes(
                &unary
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let pairs_buf = device
            .buffer_from_bytes(
                &pairs
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        // Hardware-measured Apple M5 Max c=2 step costs (M16 tile ~17.99 ms, M32 cliff >22 ms).
        let mut step_cost_ms = [0.0f32; DRAFT_SELECT_POOL_MAX_TOTAL_ROWS + 1];
        for (r, slot) in step_cost_ms.iter_mut().enumerate() {
            *slot = if r <= 4 {
                14.0
            } else if r <= 8 {
                15.04
            } else if r <= 16 {
                15.04 + (17.99 - 15.04) * ((r - 8) as f32 / 8.0)
            } else {
                17.99 + 0.55 * ((r - 16) as f32)
            };
        }

        // Run fixed-tile M16 pooled split (`min_total_rows = 16, max_total_rows = 16`)
        // in ONE command buffer directly after `draft_select_tree_gpu`.
        let pool_params = DraftSelectPoolParams::new(
            lanes,
            16,
            16,
            &[16, 16],
            &[1, 1],
            &[4_096, 4_096],
            &step_cost_ms,
            0.0,
            0.0,
            0b11,
            true,
            true,
        )
        .unwrap();

        let mut ws = DraftSelectTreeWorkspace::new(&device, lanes).unwrap();
        ws.write_lane_descs(&descs).unwrap();
        ws.write_pool_params(&pool_params).unwrap();
        let shape = DraftSelectTreeShape::new(lanes, slots, top_k, true).unwrap();
        let enc = device.encode().unwrap();
        encode_draft_select_tree(&enc, shape, ws.buffers(&ids_buf, &unary_buf, &pairs_buf))
            .unwrap();
        encode_draft_select_tree_pool_rows(&enc, &pool_params, ws.pool_buffers()).unwrap();
        enc.finish().unwrap();

        let widths: Vec<u32> = ws
            .verify_width
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let tokens: Vec<u32> = ws
            .verify_tokens
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let parents: Vec<i32> = ws
            .verify_parent
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let depths: Vec<u32> = ws
            .verify_depths
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let masks: Vec<u32> = ws
            .verify_anc_masks
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let raw_estimates: Vec<f32> = ws
            .verify_estimates
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let packed_tokens: Vec<u32> = ws
            .packed_tokens
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let packed_meta: Vec<u32> = ws
            .packed_lane_meta
            .read_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let meta_bytes = ws.spec_meta.read_bytes();

        let w0 = widths[0] as usize;
        let w1 = widths[1] as usize;
        assert_eq!(w0 + w1, 16, "fixed M16 tile must sum to 16 rows");
        assert!(
            w0 > 8 && w1 < 8,
            "high-confidence Lane 0 ({w0}) must take > 8 rows and low-confidence Lane 1 ({w1}) < 8 rows"
        );
        assert_eq!(packed_meta[0], 0);
        assert_eq!(packed_meta[1], w0 as u32);
        assert_eq!(packed_meta[2], w0 as u32);
        assert_eq!(packed_meta[3], w1 as u32);
        assert_eq!(packed_meta[4], 16);

        // Verify un-pruned `verify_estimates` is preserved read-only across all 16 nodes per lane,
        // and that pooled `(w0, w1)` beats static `(8, 8)` in expected tokens/ms!
        let mut sorted0 = raw_estimates[1..16].to_vec();
        let mut sorted1 = raw_estimates[17..32].to_vec();
        sorted0.sort_by(|a, b| b.total_cmp(a));
        sorted1.sort_by(|a, b| b.total_cmp(a));
        let pooled_expected: f32 =
            2.0 + sorted0[..(w0 - 1)].iter().sum::<f32>() + sorted1[..(w1 - 1)].iter().sum::<f32>();
        let static_expected: f32 =
            2.0 + sorted0[..7].iter().sum::<f32>() + sorted1[..7].iter().sum::<f32>();
        let pooled_tok_per_ms = pooled_expected / step_cost_ms[16];
        let static_tok_per_ms = static_expected / step_cost_ms[16];
        assert!(
            pooled_tok_per_ms > static_tok_per_ms,
            "pooled ({w0},{w1}) yield {pooled_tok_per_ms:.4} tok/ms must strictly exceed static (8,8) {static_tok_per_ms:.4} tok/ms"
        );

        // Verify compacted tree structure, packed tokens, and lossless remapped `SpecTreeRejectMeta`.
        for lane in 0..lanes {
            let w = widths[lane] as usize;
            let base = lane * DRAFT_SELECT_MAX_WIDTH;
            let p_off = packed_meta[lane * 2] as usize;
            assert_eq!(&packed_tokens[p_off..p_off + w], &tokens[base..base + w]);
            assert_eq!(parents[base], -1);
            assert_eq!(depths[base], 0);
            assert_eq!(masks[base], 1);
            for r in 1..w {
                let p = parents[base + r];
                assert!(p >= 0 && (p as usize) < r);
                assert_eq!(depths[base + r], depths[base + p as usize] + 1);
                assert_eq!(masks[base + r], masks[base + p as usize] | (1u32 << r));
            }
            let meta = SpecTreeRejectMeta::from_bytes(
                &meta_bytes[SpecTreeRejectMeta::lane_byte_offset(lane)
                    ..SpecTreeRejectMeta::lane_byte_offset(lane) + SPEC_TREE_REJECT_META_BYTES],
            )
            .unwrap();
            let mut total_edges = 0usize;
            for r in 0..w {
                let [n_cands, n_ch, e_off, dep] = meta.row_meta[r];
                assert_eq!(dep, depths[base + r]);
                assert_eq!(meta.row_steps[r], descs[lane].step_base + u64::from(dep));
                total_edges += n_ch as usize;
                for j in 0..(n_ch as usize) {
                    let e = e_off as usize + j;
                    let child_row = meta.edge_meta[e][0] as usize;
                    let cand_slot = meta.edge_meta[e][1] as usize;
                    assert!(
                        child_row < w && parents[base + child_row] == r as i32,
                        "lane {lane} row {r} edge {e} child_row {child_row} invalid for w={w}"
                    );
                    assert_eq!(meta.cand_ids[r][cand_slot], tokens[base + child_row]);
                    let psum: f32 = meta.cand_probs[e][..(n_cands as usize)].iter().sum();
                    assert!((psum - 1.0).abs() <= 1e-4);
                }
            }
            assert_eq!(
                total_edges,
                w - 1,
                "lane {lane} compacted tree of width {w} must have exactly {} edges",
                w - 1
            );
        }
    }
}
