#![forbid(unsafe_code)]

//! Metal GPU forward pass, self-speculative `BD-GDN` draft/verify/rollback,
//! multi-lane continuous batching, and NVMe `MoeSlotPool` expert streaming for
//! `clover_moe` (`CloverMoeModelLM`).

use std::cell::{Cell, RefCell};
use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

use blocks::{
    ExpertHotsetProfile, ExpertResidencyPolicy, MoeCacheError, MoeLayerCache, StepPhase,
    UmaResidencyPlan, SLOT_ABSENT,
};
use metal::io::{
    AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, IoSubmission, ShardReadSpan,
};
use metal::kv_pool::{
    encode_attention_gqa_paged, encode_attention_multirow_paged,
    encode_attention_multirow_paged_batch_tree, encode_attention_paged,
    encode_attention_paged_batch_decode, encode_attention_split_online_paged,
    encode_cache_write_v_paged, encode_rope_k_paged, encode_rope_qkv_paged_batch_tree,
    multirow_attn_plan, supports_attention_multirow_paged, KvFormat, KvPagePool, KvPoolLayout,
    PagedBatchDecodeConfig, PagedBatchLaneDesc, PagedBatchMultirowConfig, PagedBatchQkvConfig,
    PhysicalPage, DEFAULT_KV_PAGE_SIZE, MULTIROW_MAX_Q_LEN, PAGED_KV_KERNELS,
};
use metal::metallib::{MOE_GROUPED_KERNEL_FUNCTIONS, MOE_SPLIT_GROUPED_KERNELS};
use metal::nn::bd_gdn::{
    encode_bd_gdn_conv1d_silu, encode_bd_gdn_conv1d_silu_batched, encode_bd_gdn_local_memory,
    encode_bd_gdn_local_memory_batched, BdGdnConv1dLaunch, BdGdnLocalMemoryLaunch,
    BdGdnLocalMemoryShape, BdGdnWeightDtype, BD_GDN_KERNELS, MAX_BD_GDN_BLOCK_TOKENS,
    MAX_BD_GDN_LANES,
};
use metal::nn::gated_hc::{
    encode_bf16_router_shared_gate_f16x_into, encode_gdn_decode_prep_f32,
    encode_gdn_deferred_prep_f32_batched8, encode_gdn_deferred_prep_tree_f32_batched8,
    encode_gdn_step_batched8_r1_f32, encode_gdn_step_deferred_batched8,
    encode_gdn_step_tree_wy_deferred_batched8, encode_scalar_sigmoid_gate_add,
    gdn_deferred_slab_bytes, GdnDecodePrepShape, GdnDeferredLaneArg, GdnDeferredTreeLaneArg,
    BF16_ROUTER_SHARED_GATE_F16X_KERNEL, BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL,
    BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL, GDN_DECODE_PREP_KERNEL,
    GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL, GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL,
    GDN_STEP_BATCHED8_R1_KERNEL, GDN_STEP_DEFERRED_BATCHED8_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL, MAX_GDN_BATCHED_DECODE_LANES,
    SCALAR_SIGMOID_GATE_ADD_KERNEL,
};
use metal::nn::linear_dispatch::{
    encode_embed_gather, encode_linear, encode_linear_typed, required_embed_kernels,
    required_linear_kernels, required_moe_kernels, EmbedWeight, EmbedWeightFormat, HardwareTier,
    LinearParams, LinearScratch, LinearWeight, MoeWeightFormat, WeightFormat,
};
use metal::nn::loop_ops::{
    encode_bf16_matmul_f32_mma, encode_bf16_matmul_row_f32, encode_moe_route_topk,
    MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace, MoeScoringKind,
    BF16_MATMUL_F32_MMA_KERNEL, MAX_MOE_INDIRECT_GEMV_TOKENS, MOE_SCATTER_WAVE_Y_BF16_KERNEL,
    MOE_SCATTER_WAVE_Y_F32_KERNEL,
};
use metal::nn::moe::{
    can_piggyback_moe_shared_q4_r1, encode_moe_block_coreset_mask,
    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue, encode_moe_bucketed_gemm_w13_wave,
    encode_moe_bucketed_gemm_w13_with_epilogue, encode_moe_combine_canonical,
    encode_moe_indirect_gemv_w13_wave, encode_moe_indirect_gemv_w13_with_epilogue,
    encode_moe_preplanned_indirect_gemv_w13_with_shared_r1,
    encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue,
    encode_moe_route_and_indirect_gemv_w13_with_epilogue,
    encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained,
    encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue,
    encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
    encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into, encode_rmsnorm_f16_padded_into,
    moe_chained_r8_counters_bytes, MoeBlockCoresetLaunch, MoeCombineEpilogue, MoeSharedQ4Weights,
    MoeW13Weights, DEFAULT_MOE_CORESET_EPS, EXTRA_SMALL_M_KERNELS,
    MOE_BLOCK_CORESET_MASK_F32_KERNEL, MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_F32_KERNEL,
    MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_R1_F32_KERNEL,
    MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_E512_F32_KERNEL,
    MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL, MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL,
    MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL, MOE_SPLIT_Q5_P4_KERNELS,
    MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL, Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL, RMSNORM_BATCHED_F16_PADDED_KERNEL,
};
use metal::nn::moe_pool::{
    MoeLayerSlotPool, MoeSlotPool, MoeSlotPrecision, MoeSlotWriteTarget, MoeStreamWorkspace,
};
use metal::nn::quant_tensor::{
    encode_gdn_wy_tensor_prefill_ext, encode_q6_repack_planar_g64, encode_q8_repack_planar_g64,
    encode_qgate_split_qknorm_any_rows_f32, planar_q6_layout, planar_q8_layout,
    supports_gdn_wy_tensor_prefill, PlanarQ6Weight, PlanarQ8Weight,
    GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL, GDN_WY_PREP_TENSOR_C64_KERNEL,
    GDN_WY_SCAN_TENSOR_C64_KERNEL, PLANAR_W8A8_TENSOR_KERNELS, Q6_REPACK_PLANAR_G64_KERNEL,
    Q8_REPACK_PLANAR_G64_KERNEL, QGATE_SPLIT_QKNORM_F32_KERNEL, QUANT_TENSOR_KERNELS,
};
use metal::nn::relpos_prefill::{MoeTensorPrefillScratch, MOE_TENSOR_KERNELS};
use metal::nn::response_verify::{
    encode_sample_response_penalties, encode_sample_verify_entropy,
    verify_entropy_partial_scratch_bytes, ResponsePenaltyConfig, ResponsePenaltyLaunch,
    VerifyAcceptMode, VerifyEntropyLaunch, DEFAULT_VERIFY_ENTROPY_DELTA,
    DEFAULT_VERIFY_ENTROPY_RATIO, RESPONSE_VERIFY_KERNELS,
};
use metal::nn::state_codec::STATE_CODEC_KERNELS;
use metal::nn::{
    encode_add, encode_attention_combine, encode_attention_multirow_paged_tree,
    encode_attention_paged_tree, encode_attention_prefill_mma_paged,
    encode_attention_prefill_tensor_paged_bf16, encode_bf16_matmul_row, encode_conv1d_silu,
    encode_conv1d_silu_tree_deferred, encode_gdn_copy_f32_offsets, encode_gdn_norm_gate_to_f16,
    encode_gdn_scan_prefill_f32_d128, encode_gdn_step, encode_gdn_step_tree_deferred,
    encode_gdn_wy_prefill, encode_mul_sigmoid_to_f16, encode_rmsnorm, encode_rope_k_paged_tree,
    encode_rope_q_tree, encode_skinny_f32_to_f16_rowsums_into, gdn_wy_workspace_bytes,
    q4_tensor_padded_rows, skinny_padded_rows, skinny_row_sums_bytes,
    supports_attention_prefill_mma_paged, supports_attention_prefill_tensor_paged_bf16,
    ActivationFormat, AttentionShape, AttentionSplitShape, Buffer, Device, Encoder, F32Act,
    GdnStepShape, GdnTreeDeferredShape, GpuError, LinearInput, RawF16Act, SkinnyF16Act,
    BF16_ROW_KERNEL, CONV1D_SILU_TREE_DEFERRED_KERNEL, GDN_COPY_F32_KERNEL,
    GDN_NORM_GATE_TO_F16_KERNEL, GDN_SCAN_PREFILL_F32_D128_KERNEL, GDN_SCAN_PREFILL_MAX_ROWS,
    GDN_STEP_TREE_DEFERRED_KERNEL, GDN_STEP_TREE_DEFERRED_W16_KERNEL, GDN_WY_KERNELS,
    MUL_SIGMOID_TO_F16_KERNEL, PAGED_TREE_ATTN_KERNELS, SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
};

use crate::config::{
    CloverConfigError, CloverGenerationConfig, CloverLayerType, CloverMoeConfig,
    DEFAULT_CORESET_TOP_P, QUANT_GROUP_128, QUANT_GROUP_64,
};
use crate::penalty::CloverPenaltyState;
use crate::weights::{
    cast_metadata_to_bf16, expand_g128_metadata_to_g64_bf16, CloverLayerAttnSpec,
    CloverLoadOptions, CloverMoeExpertLayout, CloverMoeLayerStreamSpec, CloverUploadContext,
    CloverWeights, CloverWeightsError, DiskByteSpan, Dtype, GateUpSplitMode, GpuAffineWeight,
    GpuLinearWeight, LinearFormat, LinearTensorSpec, NormWeightCentering, QuantBits,
    StackedLinearSpec, TensorMeta, SCALE_BUFFER_ALIGNMENT, WEIGHT_BUFFER_ALIGNMENT,
};

/// Maximum self-speculative block width (`1` pending anchor + `15` draft proposals).
pub const MAX_SPEC_WIDTH: usize = 16;

/// Maximum concurrent lanes supported by batched AR and self-speculative calls.
pub const MAX_BATCH_LANES: usize = MAX_BD_GDN_LANES;

/// Minimum byte size for routing copied weights into `StorageModePrivate`.
const PRIVATE_WEIGHT_MIN_BYTES: usize = 2 * 1024 * 1024;

/// Minimum UMA headroom reserved for OS stability before allocating planar `Q6`/`Q8` trunk copies.
const DEFAULT_PLANAR_UMA_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Default initial workspace row capacity.
const DEFAULT_WORKSPACE_ROWS: usize = 64;

/// Reference block size `B_ref` for `BD-GDN` local memory history-logit calibration.
const BD_GDN_REFERENCE_BLOCK_SIZE: f32 = 32.0;

/// L2-normalization epsilon for GDN / BD-GDN queries and keys.
const GDN_QK_NORM_EPS: f32 = 1e-6;

/// Errors returned by [`CloverModel`] and [`CloverSession`] operations.
#[derive(Debug)]
pub enum CloverModelError {
    Config(CloverConfigError),
    Weights(CloverWeightsError),
    Gpu(GpuError),
    MoeCache(MoeCacheError),
    Io(IoError),
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    InvalidSession(String),
    InvalidState(String),
}

impl fmt::Display for CloverModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "{err}"),
            Self::Weights(err) => write!(f, "{err}"),
            Self::Gpu(err) => write!(f, "Metal GPU error: {err}"),
            Self::MoeCache(err) => write!(f, "MoE cache error: {err}"),
            Self::Io(err) => write!(f, "NVMe I/O error: {err}"),
            Self::InvalidShape { context, detail } => {
                write!(f, "clover invalid shape in {context}: {detail}")
            }
            Self::InvalidSession(msg) => write!(f, "clover invalid session: {msg}"),
            Self::InvalidState(msg) => write!(f, "clover invalid state: {msg}"),
        }
    }
}

impl std::error::Error for CloverModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            Self::Weights(err) => Some(err),
            Self::Gpu(err) => Some(err),
            Self::MoeCache(err) => Some(err),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CloverConfigError> for CloverModelError {
    fn from(err: CloverConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<CloverWeightsError> for CloverModelError {
    fn from(err: CloverWeightsError) -> Self {
        Self::Weights(err)
    }
}

impl From<GpuError> for CloverModelError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl From<MoeCacheError> for CloverModelError {
    fn from(err: MoeCacheError) -> Self {
        Self::MoeCache(err)
    }
}

impl From<IoError> for CloverModelError {
    fn from(err: IoError) -> Self {
        Self::Io(err)
    }
}

/// Controls which rows run through final RMSNorm and `lm_head`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloverLogitMode {
    /// Compute `lm_head` only on the last row of each lane (`[num_lanes, vocab_size]`).
    LastRowPerLane,
    /// Compute `lm_head` on every row (`[total_rows, vocab_size]`).
    AllRows,
    /// Skip final norm and `lm_head` completely (intermediate prefill chunks).
    None,
}

/// Self-speculative decoding configuration for Clover.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloverSpecConfig {
    /// Block width `W` (`2..=16`, default `16`: 1 pending anchor + 15 mask proposals).
    pub width: usize,
    /// Acceptance policy (`VerifyAcceptMode::Entropy` default, or `VerifyAcceptMode::Exact`).
    pub accept_mode: VerifyAcceptMode,
    /// Entropy acceptance probability cap (`min(ratio, delta * exp(-H))`, default `0.9`).
    pub entropy_ratio: f32,
    /// Entropy acceptance multiplier (`min(ratio, delta * exp(-H))`, default `0.6`).
    pub entropy_delta: f32,
    /// Verifier routed experts per token (`config.num_experts_per_tok` default; e.g. `8` or opt-in `6`).
    pub verify_top_k: usize,
    /// Enable block-level MoE coreset masking during draft preview.
    pub coreset_enabled: bool,
    /// Cumulative routing mass `top_p` during draft preview (`0.9` default).
    pub coreset_top_p: f32,
}

impl Default for CloverSpecConfig {
    fn default() -> Self {
        Self {
            width: MAX_SPEC_WIDTH,
            accept_mode: VerifyAcceptMode::Entropy,
            entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
            entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
            verify_top_k: 8,
            coreset_enabled: true,
            coreset_top_p: DEFAULT_CORESET_TOP_P,
        }
    }
}

impl CloverSpecConfig {
    /// Build default self-speculative parameters matching `config`.
    pub const fn for_config(config: &CloverMoeConfig) -> Self {
        Self {
            width: if config.block_size < MAX_SPEC_WIDTH {
                config.block_size
            } else {
                MAX_SPEC_WIDTH
            },
            accept_mode: VerifyAcceptMode::Entropy,
            entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
            entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
            verify_top_k: config.num_experts_per_tok,
            coreset_enabled: config.moe_block_coreset_enabled,
            coreset_top_p: config.moe_block_coreset_top_p,
        }
    }

    /// Validate against `config`.
    pub fn validate(&self, config: &CloverMoeConfig) -> Result<(), CloverModelError> {
        if !(2..=MAX_SPEC_WIDTH).contains(&self.width) {
            return Err(CloverModelError::InvalidShape {
                context: "CloverSpecConfig.width",
                detail: format!("width {} must be in 2..={MAX_SPEC_WIDTH}", self.width),
            });
        }
        if !self.entropy_ratio.is_finite()
            || self.entropy_ratio < 0.0
            || !self.entropy_delta.is_finite()
            || self.entropy_delta < 0.0
        {
            return Err(CloverModelError::InvalidShape {
                context: "CloverSpecConfig.entropy",
                detail: format!(
                    "entropy_ratio ({}) and entropy_delta ({}) must be finite and >= 0",
                    self.entropy_ratio, self.entropy_delta
                ),
            });
        }
        if self.verify_top_k == 0 || self.verify_top_k > config.num_experts {
            return Err(CloverModelError::InvalidShape {
                context: "CloverSpecConfig.verify_top_k",
                detail: format!(
                    "verify_top_k {} must be in 1..={}",
                    self.verify_top_k, config.num_experts
                ),
            });
        }
        if !self.coreset_top_p.is_finite() || self.coreset_top_p <= 0.0 || self.coreset_top_p > 1.0
        {
            return Err(CloverModelError::InvalidShape {
                context: "CloverSpecConfig.coreset_top_p",
                detail: format!(
                    "coreset_top_p {} must be finite in (0.0, 1.0]",
                    self.coreset_top_p
                ),
            });
        }
        Ok(())
    }
}

/// Token sampling mode for causal verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CloverVerifySampling {
    /// Deterministic greedy (`T = 0`).
    Greedy,
    /// Stochastic sampling (`T > 0`) with deterministic PRNG seed.
    Stochastic {
        temperature: f32,
        top_k: usize,
        top_p: f32,
        rng_seed: u64,
    },
}

/// Outcome of one self-speculative verification round.
#[derive(Debug, Clone, PartialEq)]
pub struct CloverVerifyOutcome {
    /// Number of draft proposals accepted (`0..=draft_len`).
    pub accepted_count: usize,
    /// Newly emitted response tokens (`k = accepted_count + 1`: accepted drafts + bonus/corrected token).
    pub emitted_tokens: Vec<u32>,
    /// Last emitted token, serving as `pending_token` for the next round.
    pub next_pending_token: u32,
    /// Per-draft raw pass bitmask (`bit r == 1` iff draft `r` passed acceptance).
    pub raw_pass_mask: u32,
    /// Per-row `(p_cand, entropy_h, threshold, max_logit)` diagnostics.
    pub row_stats: Vec<[f32; 4]>,
}

/// Runtime options for opening [`CloverModel`].
#[derive(Debug, Clone)]
pub struct CloverRuntimeOptions {
    pub kv_format: KvFormat,
    pub page_size: usize,
    /// Maximum context length (`0` uses `config.max_position_embeddings`).
    pub max_context: usize,
    /// Explicit `KvPagePool` page capacity (`None` derives from `max_context`).
    pub pool_pages: Option<usize>,
    pub activation_format: ActivationFormat,
    pub expert_residency: ExpertResidencyPolicy,
    pub disable_private_weights: bool,
    pub extra_kernels: &'static [&'static str],
}

impl Default for CloverRuntimeOptions {
    fn default() -> Self {
        Self {
            kv_format: KvFormat::Bf16,
            page_size: DEFAULT_KV_PAGE_SIZE,
            max_context: 0,
            pool_pages: None,
            activation_format: ActivationFormat::Bf16,
            expert_residency: ExpertResidencyPolicy::Auto,
            disable_private_weights: false,
            extra_kernels: &[],
        }
    }
}

/// Per-layer GDN state and per-lane self-speculative staging byte geometry used
/// by both `genie plan` and auto-context budgeting, matching `CloverSession::ensure_staging_allocated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CloverPlanningBytes {
    pub full_attention_layers: usize,
    pub gdn_layers: usize,
    pub live_gdn_bytes_per_layer: u64,
    pub staging_bytes_per_gdn_layer: u64,
    pub counts_buf_bytes_per_lane: u64,
    pub self_spec_staging_bytes_per_lane: u64,
    pub combined_gdn_bytes_per_layer: u64,
}

/// Compute exact Clover GDN live state and self-speculative staging budgets from `config`.
///
/// Always sizes staging for `MAX_SPEC_WIDTH` ping-pong deferred slabs (`gdn_deferred_slab_bytes`)
/// matching `CloverSession::ensure_staging_allocated` so planner budgets never underestimate GPU
/// residency even when `config.block_size < MAX_SPEC_WIDTH`.
pub fn planning_bytes(config: &CloverMoeConfig) -> CloverPlanningBytes {
    let full_attention_layers = config
        .layer_types
        .iter()
        .filter(|&&t| t == CloverLayerType::FullAttention)
        .count();
    let gdn_layers = config
        .num_hidden_layers
        .saturating_sub(full_attention_layers);
    let conv_elems = config
        .gdn_conv_dim()
        .saturating_mul(config.linear_conv_kernel_dim.saturating_sub(1));
    let ssm_elems = config
        .linear_num_value_heads
        .saturating_mul(config.linear_key_head_dim)
        .saturating_mul(config.linear_value_head_dim);
    let live_gdn_bytes_per_layer =
        (conv_elems.saturating_add(ssm_elems) as u64).saturating_mul(size_of::<f32>() as u64);

    // Ping-pong batched8 slab is the upper bound across both batched8 and legacy staging paths.
    let staging_bytes_per_gdn_layer = gdn_deferred_slab_bytes(
        MAX_SPEC_WIDTH,
        config.gdn_conv_dim(),
        config.linear_num_value_heads,
    ) as u64;
    let counts_buf_bytes_per_lane =
        (config.vocab_size as u64).saturating_mul(size_of::<u32>() as u64);
    let self_spec_staging_bytes_per_lane = (gdn_layers as u64)
        .saturating_mul(staging_bytes_per_gdn_layer)
        .saturating_add(counts_buf_bytes_per_lane);
    let counts_share = if gdn_layers > 0 {
        counts_buf_bytes_per_lane.div_ceil(gdn_layers as u64)
    } else {
        0
    };
    let combined_gdn_bytes_per_layer = live_gdn_bytes_per_layer
        .saturating_add(staging_bytes_per_gdn_layer)
        .saturating_add(counts_share);

    CloverPlanningBytes {
        full_attention_layers,
        gdn_layers,
        live_gdn_bytes_per_layer,
        staging_bytes_per_gdn_layer,
        counts_buf_bytes_per_lane,
        self_spec_staging_bytes_per_lane,
        combined_gdn_bytes_per_layer,
    }
}

/// Resident device memory accounting for [`CloverModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CloverResidentBytes {
    pub gpu_weight_bytes: u64,
    pub moe_pool_bytes: u64,
    pub kv_pool_bytes: u64,
    pub scratch_bytes: u64,
}

/// Physical DRAM byte geometry of a loaded [`CloverModel`] used for
/// hardware-sensed concurrency scheduling (zero magic constants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CloverModelGeometry {
    pub dense_bytes_per_forward: u64,
    pub expert_bytes_per_layer_sum: u64,
    pub num_experts: usize,
    pub verifier_top_k: usize,
    pub hardware_tier: HardwareTier,
    pub planar_trunk_resident: bool,
    pub is_moe_streamed: bool,
}

/// Single lane input for [`CloverModel::forward_prefill_lanes`].
pub struct CloverPrefillLane<'a> {
    pub session: &'a mut CloverSession,
    pub tokens: &'a [u32],
}

/// Single lane input for [`CloverModel::forward_ar_batch`].
pub struct CloverArLane<'a> {
    pub session: &'a mut CloverSession,
    pub token: u32,
}

/// Single lane input for [`CloverModel::self_spec_round_batch`].
pub struct CloverSpecLane<'a> {
    pub session: &'a mut CloverSession,
    pub pending_token: u32,
    pub penalty: &'a mut CloverPenaltyState,
    pub sampling: CloverVerifySampling,
}

// ---------------------------------------------------------------------------
// Kernel registration
// ---------------------------------------------------------------------------

/// Collect the deduplicated Metal kernel list required to run [`CloverModel`].
pub fn required_clover_kernels(
    embed_format: EmbedWeightFormat,
    tier: HardwareTier,
    enable_w4a8: bool,
    streamed_moe: bool,
    extra_kernels: &[&'static str],
) -> Vec<&'static str> {
    let mut list: Vec<&'static str> = Vec::with_capacity(256);
    let mut push = |k: &'static str| {
        if !list.contains(&k) {
            list.push(k);
        }
    };

    for k in required_embed_kernels(&[embed_format]) {
        push(k);
    }
    for k in required_linear_kernels(
        &[
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
            WeightFormat::Bf16,
            WeightFormat::F32,
        ],
        tier,
        enable_w4a8,
    ) {
        push(k);
    }
    if tier == HardwareTier::TensorOps {
        // Include HalfMma + BaselineMma fallback kernels so `ActivationFormat::Fp32` (no MXU/W4A8 staging)
        // never hits `MissingKernel` on Apple10 devices.
        for fallback_tier in [HardwareTier::HalfMma, HardwareTier::BaselineMma] {
            for k in required_linear_kernels(
                &[
                    WeightFormat::Q4G64,
                    WeightFormat::Q5G64,
                    WeightFormat::Q6G64,
                    WeightFormat::Q8G64,
                    WeightFormat::Bf16,
                    WeightFormat::F32,
                ],
                fallback_tier,
                false,
            ) {
                push(k);
            }
        }
    }
    for &k in PAGED_KV_KERNELS {
        push(k);
    }
    for &k in PAGED_TREE_ATTN_KERNELS {
        push(k);
    }
    for &k in &[
        "attention_prefill_mma_paged_fp32",
        "attention_prefill_mma_paged_bf16",
        "attention_prefill_mma_paged_int8",
    ] {
        push(k);
    }
    if tier == HardwareTier::TensorOps {
        push("attention_prefill_tensor_paged_bf16_d128_bq16");
        push("attention_prefill_tensor_paged_bf16_d256_bq16");
    }

    // Core glue & attention helpers.
    for &k in &[
        BF16_ROW_KERNEL,
        "bf16_matmul_row_f32",
        BF16_MATMUL_F32_MMA_KERNEL,
        BF16_ROUTER_SHARED_GATE_F16X_KERNEL,
        BF16_ROUTER_SHARED_GATE_F16X_R16_KERNEL,
        BF16_ROUTER_SHARED_GATE_MMA_F32_KERNEL,
        "rmsnorm",
        "add",
        "add_vec4",
        "split_qgate",
        "mul_sigmoid",
        "swiglu_mul",
        "rope_q",
        "attention_combine",
        SCALAR_SIGMOID_GATE_ADD_KERNEL,
        SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
        GDN_COPY_F32_KERNEL,
    ] {
        push(k);
    }
    if tier == HardwareTier::TensorOps {
        push(QGATE_SPLIT_QKNORM_F32_KERNEL);
        push(RMSNORM_BATCHED_F16_PADDED_KERNEL);
        push(MUL_SIGMOID_TO_F16_KERNEL);
        push(GDN_NORM_GATE_TO_F16_KERNEL);
    }

    // Causal GDN + Deferred Tree GDN + WY Prefill + BD-GDN Preview.
    for &k in &[
        "conv1d_silu",
        "conv1d_silu_prefill",
        "conv1d_state_update",
        CONV1D_SILU_TREE_DEFERRED_KERNEL,
        "gdn_gates",
        "normalize_qk",
        "gdn_step",
        GDN_STEP_TREE_DEFERRED_KERNEL,
        GDN_STEP_TREE_DEFERRED_W16_KERNEL,
        "gdn_norm_gate",
        GDN_SCAN_PREFILL_F32_D128_KERNEL,
        GDN_STEP_BATCHED8_R1_KERNEL,
        GDN_DECODE_PREP_KERNEL,
        GDN_DEFERRED_PREP_F32_BATCHED8_KERNEL,
        GDN_STEP_DEFERRED_BATCHED8_KERNEL,
        GDN_DEFERRED_PREP_TREE_F32_BATCHED8_KERNEL,
        GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL,
    ] {
        push(k);
    }
    if tier == HardwareTier::TensorOps {
        push(GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL);
        push(GDN_WY_PREP_TENSOR_C64_KERNEL);
        push(GDN_WY_SCAN_TENSOR_C64_KERNEL);
    }
    for &k in GDN_WY_KERNELS {
        push(k);
    }
    for &k in BD_GDN_KERNELS {
        push(k);
    }

    // MoE grouped + split + coreset + optional TensorOps + streaming scatter/interleave.
    for &k in MOE_GROUPED_KERNEL_FUNCTIONS {
        push(k);
    }
    for &k in MOE_SPLIT_GROUPED_KERNELS {
        push(k);
    }
    for &k in MOE_SPLIT_Q5_P4_KERNELS {
        push(k);
    }
    push(MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_R1_F32_KERNEL);
    push(MOE_ROUTE_TOPK_PLAN_INDIRECT_GEMV_F32_KERNEL);
    push(MOE_BLOCK_CORESET_MASK_F32_KERNEL);
    for k in required_moe_kernels(
        &[
            MoeWeightFormat::Q4G64,
            MoeWeightFormat::Q5G64,
            MoeWeightFormat::Q6G64,
            MoeWeightFormat::Q8G64,
            MoeWeightFormat::Bf16,
            MoeWeightFormat::F32,
        ],
        tier,
    ) {
        push(k);
    }
    if tier == HardwareTier::TensorOps {
        for &k in QUANT_TENSOR_KERNELS {
            push(k);
        }
        for &k in PLANAR_W8A8_TENSOR_KERNELS {
            push(k);
        }
        for &k in MOE_TENSOR_KERNELS {
            push(k);
        }
        for &k in EXTRA_SMALL_M_KERNELS {
            push(k);
        }
        for &k in &[
            "moe_gemm_w2_q4_tensor_bf16_m128",
            "moe_gemm_w2_q4_tensor_bf16_m64",
            "moe_gemm_w2_q4_tensor_bf16_m32",
            "moe_gemm_w2_q4_tensor_bf16_m16",
            MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_F32_KERNEL,
            MOE_ROUTE_TOPK_PLAN_TENSOR_4B_SMALL_E512_F32_KERNEL,
            MOE_SPLIT_Q4_IDX_TENSOR_SK4_R8_KERNEL,
            MOE_SPLIT_Q4_CHAINED_TENSOR_SK4_R8_KERNEL,
            MOE_W2_Q4_TENSOR_BF16_SK4_R8_KERNEL,
        ] {
            push(k);
        }
    }
    if streamed_moe {
        push(MOE_SCATTER_WAVE_Y_F32_KERNEL);
        push(MOE_SCATTER_WAVE_Y_BF16_KERNEL);
    }

    // Response penalties, entropy verify, and state codec.
    for &k in RESPONSE_VERIFY_KERNELS {
        push(k);
    }
    for &k in STATE_CODEC_KERNELS {
        push(k);
    }
    for &k in extra_kernels {
        push(k);
    }
    list
}

// ---------------------------------------------------------------------------
// Internal GPU weight & workspace structures
// ---------------------------------------------------------------------------

enum GpuPlanarWeight {
    Q6(PlanarQ6Weight),
    Q8(PlanarQ8Weight),
}

impl GpuPlanarWeight {
    const fn in_features(&self) -> usize {
        match self {
            Self::Q6(w) => w.in_features,
            Self::Q8(w) => w.in_features,
        }
    }

    fn as_linear_weight(&self) -> LinearWeight<'_> {
        match self {
            Self::Q6(w) => LinearWeight::Q6G64Planar(w),
            Self::Q8(w) => LinearWeight::Q8G64Planar(w),
        }
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Q6(w) => w.storage.len() as u64,
            Self::Q8(w) => w.storage.len() as u64,
        }
    }
}

struct TrunkLinear {
    weight: GpuLinearWeight,
    planar: Option<GpuPlanarWeight>,
}

impl TrunkLinear {
    const fn plain(weight: GpuLinearWeight) -> Self {
        Self {
            weight,
            planar: None,
        }
    }

    fn resident_bytes(&self) -> u64 {
        linear_weight_bytes(&self.weight)
            + self
                .planar
                .as_ref()
                .map_or(0, GpuPlanarWeight::resident_bytes)
    }

    fn accepts_skinny_f16(&self, device: &Device, rows: usize) -> bool {
        if !(2..=16).contains(&rows) {
            return false;
        }
        match &self.weight {
            GpuLinearWeight::AffineG64(a) if a.in_features.is_multiple_of(QUANT_GROUP_64) => {
                match a.bits {
                    QuantBits::Q8 => device.supports_q8_skinny_f16(),
                    QuantBits::Q4 => device.supports_skinny_qmm(),
                    QuantBits::Q5 | QuantBits::Q6 => false,
                }
            }
            _ => false,
        }
    }
}

#[derive(Clone)]
enum CachedNormAct {
    F32Only,
    RawF16(RawF16Act),
    SkinnyF16(SkinnyF16Act),
}

struct CloverPlanarBudget {
    remaining_bytes: u64,
    allocated_bytes: u64,
    reserve_bytes: u64,
}

impl CloverPlanarBudget {
    fn from_device(device: &Device) -> Self {
        let remaining_bytes = device
            .uma_headroom_bytes()
            .saturating_sub(DEFAULT_PLANAR_UMA_RESERVE_BYTES);
        Self {
            remaining_bytes,
            allocated_bytes: 0,
            reserve_bytes: DEFAULT_PLANAR_UMA_RESERVE_BYTES,
        }
    }

    fn try_reserve(&mut self, device: &Device, bytes: usize) -> bool {
        let needed = bytes as u64;
        let live_cap = self.remaining_bytes.min(
            device
                .uma_headroom_bytes()
                .saturating_sub(self.reserve_bytes),
        );
        if needed > live_cap {
            return false;
        }
        self.remaining_bytes = self.remaining_bytes.saturating_sub(needed);
        self.allocated_bytes = self.allocated_bytes.saturating_add(needed);
        true
    }
}

struct GpuLinearAttnWeights {
    in_proj_qkv: TrunkLinear,
    in_proj_z: TrunkLinear,
    /// Stacked `[conv_dim + value_dim, hidden_size]` weight (`[in_proj_qkv; in_proj_z]`) for `M == 1`.
    in_proj_qkvz: Option<GpuAffineWeight>,
    in_proj_a: GpuLinearWeight,
    in_proj_b: GpuLinearWeight,
    /// Stacked `[2 * value_heads, hidden_size]` BF16 weight (`[in_proj_a; in_proj_b]`) for `M == 1`.
    in_proj_ab_bf16: Option<Buffer>,
    out_proj: TrunkLinear,
    /// `[conv_dim, 4]` BF16
    conv1d_weight_bf16: Buffer,
    /// `[conv_dim, 3]` F32
    conv_right_weight_f32: Buffer,
    /// `[value_heads]` F32
    a_log: Buffer,
    /// `[value_heads]` F32
    dt_bias: Buffer,
    /// `[value_heads]` F32
    bd_softmax_logit_scale: Buffer,
    /// `[value_heads]` F32
    bd_softmax_history_bias: Buffer,
    /// `[value_heads]` F32
    bd_softmax_history_c: Buffer,
    /// `[value_head_dim]` F32 (always one-centered)
    norm_weight_1c: Buffer,
}

impl GpuLinearAttnWeights {
    fn has_skinny_f16_sibling(&self, device: &Device, rows: usize) -> bool {
        self.in_proj_qkv.accepts_skinny_f16(device, rows)
            || self.in_proj_z.accepts_skinny_f16(device, rows)
    }
}

struct GpuFullAttnWeights {
    q_proj: TrunkLinear,
    k_proj: TrunkLinear,
    v_proj: TrunkLinear,
    /// Stacked `[qg_width + 2 * kv_width, hidden_size]` weight (`[q_proj; k_proj; v_proj]`) for `M == 1`.
    qkv_stacked: Option<GpuAffineWeight>,
    o_proj: TrunkLinear,
    /// `[head_dim]` F32 (one-centered)
    q_norm_1c: Buffer,
    /// `[head_dim]` F32 (one-centered)
    k_norm_1c: Buffer,
}

impl GpuFullAttnWeights {
    fn has_skinny_f16_sibling(&self, device: &Device, rows: usize) -> bool {
        self.q_proj.accepts_skinny_f16(device, rows)
            || self.k_proj.accepts_skinny_f16(device, rows)
            || self.v_proj.accepts_skinny_f16(device, rows)
    }
}

enum GpuLayerAttnWeights {
    Linear {
        delta_idx: usize,
        weights: Box<GpuLinearAttnWeights>,
    },
    Full {
        attn_idx: usize,
        weights: Box<GpuFullAttnWeights>,
    },
}

enum GpuStackedWeight {
    Bf16 {
        weight: Buffer,
    },
    F32 {
        weight: Buffer,
    },
    AffineG64 {
        bits: u32,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
}

impl GpuStackedWeight {
    fn as_moe_expert_weights(&self) -> MoeExpertWeights<'_> {
        match self {
            Self::Bf16 { weight } => MoeExpertWeights::Bf16 { weight },
            Self::F32 { weight } => MoeExpertWeights::F32 { weight },
            Self::AffineG64 {
                bits,
                packed,
                scales,
                biases,
            } => MoeExpertWeights::Affine {
                bits: *bits,
                packed,
                scales,
                biases,
            },
        }
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { weight } | Self::F32 { weight } => weight.len() as u64,
            Self::AffineG64 {
                packed,
                scales,
                biases,
                ..
            } => (packed.len() + scales.len() + biases.len()) as u64,
        }
    }
}

enum GpuRoutedExperts {
    ResidentSplit {
        gate: GpuStackedWeight,
        up: GpuStackedWeight,
        down: GpuStackedWeight,
    },
    ResidentInterleaved {
        gate_up: GpuStackedWeight,
        down: GpuStackedWeight,
    },
    Streamed {
        pool_layer_idx: usize,
    },
}

impl GpuRoutedExperts {
    fn resident_bytes(&self) -> u64 {
        match self {
            Self::ResidentSplit { gate, up, down } => {
                gate.resident_bytes() + up.resident_bytes() + down.resident_bytes()
            }
            Self::ResidentInterleaved { gate_up, down } => {
                gate_up.resident_bytes() + down.resident_bytes()
            }
            Self::Streamed { .. } => 0,
        }
    }
}

struct GpuSharedExpert {
    gate_proj: TrunkLinear,
    up_proj: TrunkLinear,
    /// Stacked `[2 * shared_inter, hidden_size]` weight (`[gate_proj; up_proj]`) for `M == 1`.
    gate_up_stacked: Option<GpuAffineWeight>,
    down_proj: TrunkLinear,
    gate_scalar_proj: GpuLinearWeight,
}

struct GpuMoeWeights {
    router_gate: GpuLinearWeight,
    /// Stacked `[num_experts + 1, hidden_size]` BF16 weight (`[router_gate; shared_gate_scalar]`).
    router_shared_gate_bf16: Option<Buffer>,
    experts: GpuRoutedExperts,
    shared: Option<GpuSharedExpert>,
}

impl GpuMoeWeights {
    fn has_skinny_f16_sibling(&self, device: &Device, rows: usize) -> bool {
        self.shared.as_ref().is_some_and(|s| {
            s.gate_proj.accepts_skinny_f16(device, rows)
                || s.up_proj.accepts_skinny_f16(device, rows)
        })
    }
}

struct GpuDecoderLayer {
    input_layernorm_1c: Buffer,
    post_attention_layernorm_1c: Buffer,
    attn: GpuLayerAttnWeights,
    moe: GpuMoeWeights,
}

#[derive(Clone, Copy)]
enum StreamSpanSet {
    Affine {
        bits: u32,
        packed: DiskByteSpan,
        scales: DiskByteSpan,
        biases: DiskByteSpan,
    },
    Dense {
        weight: DiskByteSpan,
    },
}

struct CloverLayerDiskIndex {
    w13_is_split: bool,
    bytes_per_expert: usize,
    w13_gate_or_fused: Vec<StreamSpanSet>,
    w13_up: Vec<Option<StreamSpanSet>>,
    w2: Vec<StreamSpanSet>,
}

impl CloverLayerDiskIndex {
    fn primary_disk_offset(&self, eid: usize) -> (usize, u64) {
        match self.w13_gate_or_fused.get(eid) {
            Some(StreamSpanSet::Affine { packed, .. }) => (packed.shard_index, packed.file_offset),
            Some(StreamSpanSet::Dense { weight }) => (weight.shard_index, weight.file_offset),
            None => (usize::MAX, u64::MAX),
        }
    }
}

struct CloverPendingPrefetch {
    layer_idx: usize,
    submission: IoSubmission,
    loads: Vec<(u32, u32)>,
}

const PREFILL_LOOKAHEAD_ENV: &str = "GENIE_MOE_PREFILL_LOOKAHEAD";

fn prefill_lookahead_enabled() -> bool {
    match std::env::var(PREFILL_LOOKAHEAD_ENV) {
        Ok(val) => {
            let trimmed = val.trim();
            !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

struct CloverMoeStreamState {
    disk_index: Vec<CloverLayerDiskIndex>,
    transport: AnyIoTransport,
    is_pread: bool,
    pool: MoeSlotPool,
    caches: Vec<MoeLayerCache>,
    promoted_resident: Vec<bool>,
    stream_ws: MoeStreamWorkspace,
    topk_scratch: Vec<u32>,
    lookahead_topk_scratch: Vec<u32>,
    pending_prefetch: Option<CloverPendingPrefetch>,
    gpu_wave_ewma_secs: f64,
    poisoned: bool,
    fault_countdown: Option<usize>,
}

impl CloverMoeStreamState {
    fn release_all_pins_after_drain(&mut self) {
        let done = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(done);
            cache.release_all_pins();
        }
    }

    fn drain_pending_prefetch(&mut self) -> Result<(), CloverModelError> {
        let Some(pending) = self.pending_prefetch.take() else {
            return Ok(());
        };
        if let Err(err) = pending.submission.wait_until_completed() {
            if let Some(cache) = self.caches.get_mut(pending.layer_idx) {
                cache.rollback_unverified_pairs(&pending.loads);
            }
            return Err(err.into());
        }
        Ok(())
    }

    fn drain_and_rollback_pending_prefetch_on_error(&mut self) {
        if let Some(pending) = self.pending_prefetch.take() {
            let res = pending.submission.wait_until_completed();
            if res.is_err() {
                if let Some(cache) = self.caches.get_mut(pending.layer_idx) {
                    cache.rollback_unverified_pairs(&pending.loads);
                }
            }
        }
    }

    fn try_promote_layer(&mut self, device: &Device, layer_idx: usize) {
        if self
            .promoted_resident
            .get(layer_idx)
            .copied()
            .unwrap_or(false)
        {
            return;
        }
        if let Some(cache) = self.caches.get(layer_idx) {
            if cache.is_identity_mode() && cache.is_fully_resident() {
                if let Some(layer_pool) = self.pool.layer(layer_idx) {
                    layer_pool.include_in_residency(device);
                    self.promoted_resident[layer_idx] = true;
                }
            }
        }
    }

    fn reset_layer_cache_on_io_error(&mut self, layer_idx: usize) {
        let done = self.pool.fence().completed_epoch();
        if let Some(promoted) = self.promoted_resident.get_mut(layer_idx) {
            *promoted = false;
        }
        if let Some(cache) = self.caches.get_mut(layer_idx) {
            if let Ok(mut fresh) = MoeLayerCache::new(cache.num_experts(), cache.slot_count()) {
                fresh.advance_completed_epoch(done);
                *cache = fresh;
            } else {
                cache.advance_completed_epoch(done);
                cache.release_all_pins();
            }
        }
    }

    fn maybe_inject_io_fault(&mut self) -> Result<(), IoError> {
        if let Some(rem) = self.fault_countdown.as_mut() {
            if *rem == 0 {
                self.fault_countdown = None;
                return Err(IoError::InvalidConfig(
                    "injected_clover_io_fault".to_owned(),
                ));
            }
            *rem -= 1;
        }
        Ok(())
    }
}

struct CloverStreamCleanupGuard<'a> {
    model: &'a CloverModel,
    enc: &'a Encoder<'a>,
    active: bool,
}

impl<'a> CloverStreamCleanupGuard<'a> {
    fn new(model: &'a CloverModel, enc: &'a Encoder<'a>) -> Self {
        Self {
            model,
            enc,
            active: model.moe_stream.is_some(),
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for CloverStreamCleanupGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let gpu_ok = self.enc.flush_and_wait().is_ok();
        if let Some(cell) = &self.model.moe_stream {
            if let Ok(mut st) = cell.try_borrow_mut() {
                st.drain_and_rollback_pending_prefetch_on_error();
                if gpu_ok {
                    st.release_all_pins_after_drain();
                } else {
                    st.poisoned = true;
                }
            }
        }
    }
}

struct CloverWorkspace {
    max_rows: usize,
    tokens_buf: Buffer,
    hidden: Buffer,
    norm_x: Buffer,
    // Linear attention scratch.
    qkv_raw: Buffer,
    conv_out: Buffer,
    z_buf: Buffer,
    /// Contiguous `[conv_dim + value_dim]` F32 output for `M == 1` stacked `(in_proj_qkv, in_proj_z)`.
    gdn_qkvz_buf: Buffer,
    gate_a: Buffer,
    gate_b: Buffer,
    /// Contiguous `[2 * value_heads]` F32 output for stacked `M == 1` `(in_proj_a, in_proj_b)`.
    gate_ab: Buffer,
    g_buf: Buffer,
    beta_buf: Buffer,
    gdn_y: Buffer,
    gdn_gated: Buffer,
    gdn_wy_ws: Buffer,
    // Full attention scratch.
    qg_buf: Buffer,
    q_buf: Buffer,
    q_rot_buf: Buffer,
    attn_gate_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    /// Contiguous `[qg_width + 2 * kv_width]` F32 output for `M == 1` stacked `(q_proj, k_proj, v_proj)`.
    attn_qkv_buf: Buffer,
    attn_y: Buffer,
    attn_partial: Buffer,
    attn_meta: Buffer,
    batch_page_tables: Buffer,
    batch_lanes_buf: Buffer,
    // Residual / MLP / MoE scratch.
    proj_out: Buffer,
    router_logits: Buffer,
    /// Contiguous `[num_experts + 1]` F32 output for stacked `M == 1` router+shared scalar gate.
    router_shared_logits: Buffer,
    moe_out: Buffer,
    shared_gate: Buffer,
    shared_up: Buffer,
    /// Contiguous `[2 * s_inter]` F32 output for `M == 1` stacked `(shared.gate_proj, shared.up_proj)`.
    shared_gate_up: Buffer,
    /// Unpadded `[<= 32, s_inter]` FP16 intermediate written by fused `Q6/Q8` shared `gate+up+swiglu`.
    shared_inter_f16: Buffer,
    shared_down: Buffer,
    shared_scalar: Buffer,
    moe_ws: MoeGroupedWorkspace,
    moe_tensor_scratch: Option<MoeTensorPrefillScratch>,
    moe_chained_counters: Option<Buffer>,
    // Linear activation / W4A8 scratch.
    /// Dedicated FP16 activation staging (`RawF16Act` & `SkinnyF16Act`), strictly disjoint from `act_scratch`.
    norm_f16: Buffer,
    act_scratch: Buffer,
    skinny_row_sums: Buffer,
    w4a8_codes: Buffer,
    w4a8_scales: Buffer,
    // Final norm & logits.
    final_norm_in: Buffer,
    final_norm_out: Buffer,
    logits_buf: Buffer,
    // Verify / penalty scratch.
    verify_partial: Buffer,
    verify_best: Buffer,
    verify_summary: Buffer,
    verify_row_stats: Buffer,
    verify_partial_stride: usize,
    verify_best_stride: usize,
    verify_summary_stride: usize,
    verify_row_stats_stride: usize,
    // Static chain metadata for deferred-commit tree GDN.
    chain_conv_idx: Buffer,
    chain_parent: Buffer,
}

impl CloverWorkspace {
    fn allocate(
        device: &Device,
        config: &CloverMoeConfig,
        max_rows: usize,
        max_pages_per_lane: usize,
    ) -> Result<Self, CloverModelError> {
        let h = config.hidden_size;
        let conv_dim = config.gdn_conv_dim();
        let val_dim = config.gdn_value_dim();
        let kh = config.linear_num_key_heads;
        let vh = config.linear_num_value_heads;
        let kd = config.linear_key_head_dim;
        let vd = config.linear_value_head_dim;
        let qh = config.num_attention_heads;
        let kvh = config.num_key_value_heads;
        let hd = config.head_dim;
        let q_width = qh * hd;
        let kv_width = kvh * hd;
        let qg_width = if config.attn_output_gate {
            2 * q_width
        } else {
            q_width
        };
        let e = config.num_experts;
        let top_k = config.num_experts_per_tok;
        let inter = config.moe_intermediate_size;
        let s_inter = config.shared_expert_intermediate_size.max(1);
        let vocab = config.vocab_size;

        let max_in_features = h.max(val_dim).max(q_width).max(s_inter).max(inter);
        let max_f32_rows = max_rows.max(MAX_SPEC_WIDTH * MAX_BATCH_LANES);

        let wy_bytes = gdn_wy_workspace_bytes(max_f32_rows, vh, vd, kd, kh, kh * kd)?
            .max(gdn_wy_tensor_c64_workspace_bytes(max_f32_rows, kh, vh))
            .max(4096);
        let max_splits = 64usize;
        let attn_partial_bytes =
            (MAX_BATCH_LANES * MULTIROW_MAX_Q_LEN * qh * max_splits * hd * size_of::<f32>())
                .max(max_f32_rows * qh * max_splits * hd * size_of::<f32>());
        let attn_meta_bytes =
            (MAX_BATCH_LANES * MULTIROW_MAX_Q_LEN * qh * max_splits * 2 * size_of::<f32>())
                .max(max_f32_rows * qh * max_splits * 2 * size_of::<f32>());

        let mut chain_conv_idx_vals = Vec::with_capacity(MAX_SPEC_WIDTH * 4);
        for t in 0..MAX_SPEC_WIDTH as i32 {
            chain_conv_idx_vals.extend_from_slice(&[t, t + 1, t + 2, t + 3]);
        }
        let mut chain_conv_bytes = Vec::with_capacity(chain_conv_idx_vals.len() * 4);
        for v in chain_conv_idx_vals {
            chain_conv_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let chain_conv_idx = device.buffer_from_bytes(&chain_conv_bytes)?;

        let mut chain_parent_bytes = Vec::with_capacity(MAX_SPEC_WIDTH * 4);
        for t in 0..MAX_SPEC_WIDTH as i32 {
            chain_parent_bytes.extend_from_slice(&(t - 1).to_le_bytes());
        }
        let chain_parent = device.buffer_from_bytes(&chain_parent_bytes)?;

        let logits_rows = max_f32_rows.max(MAX_BD_GDN_BLOCK_TOKENS);
        let verify_partial_stride = verify_entropy_partial_scratch_bytes(MAX_SPEC_WIDTH, vocab)
            .max(256)
            .next_multiple_of(size_of::<[f32; 4]>());
        let verify_best_stride = MAX_SPEC_WIDTH * size_of::<u32>();
        let verify_summary_stride = 4 * size_of::<u32>();
        let verify_row_stats_stride = MAX_SPEC_WIDTH * size_of::<[f32; 4]>();

        let moe_tensor_scratch = if device.supports_moe_tensor_gemm() {
            Some(MoeTensorPrefillScratch::allocate_with_inter(
                device,
                max_f32_rows,
                top_k,
                h,
                inter,
            )?)
        } else {
            None
        };
        let moe_chained_counters = if moe_tensor_scratch.is_some() {
            let max_live_tiles = e.min(8usize.saturating_mul(top_k));
            moe_chained_r8_counters_bytes(max_live_tiles, h)
                .map(|bytes| {
                    let mut buf = device.buffer(bytes)?;
                    buf.zero();
                    Ok::<Buffer, CloverModelError>(buf)
                })
                .transpose()?
        } else {
            None
        };
        let groups_64 = max_in_features.div_ceil(64).max(1);
        let page_table_stride = max_pages_per_lane.max(1);
        let norm_f16_rows = q4_tensor_padded_rows(max_f32_rows)
            .max(skinny_padded_rows(MAX_SPEC_WIDTH))
            .max(max_f32_rows);

        Ok(Self {
            max_rows: max_f32_rows,
            tokens_buf: device.buffer(max_f32_rows * size_of::<u32>())?,
            hidden: device.buffer(max_f32_rows * h * size_of::<f32>())?,
            norm_x: device.buffer(max_f32_rows * h * size_of::<f32>())?,
            qkv_raw: device.buffer(max_f32_rows * conv_dim * size_of::<f32>())?,
            conv_out: device.buffer(max_f32_rows * conv_dim * size_of::<f32>())?,
            z_buf: device.buffer(max_f32_rows * val_dim * size_of::<f32>())?,
            gdn_qkvz_buf: device.buffer((conv_dim + val_dim) * size_of::<f32>())?,
            gate_a: device.buffer(max_f32_rows * vh * size_of::<f32>())?,
            gate_b: device.buffer(max_f32_rows * vh * size_of::<f32>())?,
            gate_ab: device.buffer(2 * vh * size_of::<f32>())?,
            g_buf: device.buffer(max_f32_rows * vh * size_of::<f32>())?,
            beta_buf: device.buffer(max_f32_rows * vh * size_of::<f32>())?,
            gdn_y: device.buffer(max_f32_rows * val_dim * size_of::<f32>())?,
            gdn_gated: device.buffer(max_f32_rows * val_dim * size_of::<f32>())?,
            gdn_wy_ws: device.buffer(wy_bytes)?,
            qg_buf: device.buffer(max_f32_rows * qg_width * size_of::<f32>())?,
            q_buf: device.buffer(max_f32_rows * q_width * size_of::<f32>())?,
            q_rot_buf: device.buffer(max_f32_rows * q_width * size_of::<f32>())?,
            attn_gate_buf: device.buffer(max_f32_rows * q_width * size_of::<f32>())?,
            k_buf: device.buffer(max_f32_rows * kv_width * size_of::<f32>())?,
            v_buf: device.buffer(max_f32_rows * kv_width * size_of::<f32>())?,
            attn_qkv_buf: device.buffer((qg_width + 2 * kv_width) * size_of::<f32>())?,
            attn_y: device.buffer(max_f32_rows * q_width * size_of::<f32>())?,
            attn_partial: device.buffer(attn_partial_bytes)?,
            attn_meta: device.buffer(attn_meta_bytes)?,
            batch_page_tables: device
                .buffer(MAX_BATCH_LANES * page_table_stride * size_of::<u32>())?,
            batch_lanes_buf: device.buffer(MAX_BATCH_LANES * PagedBatchLaneDesc::BYTES)?,
            proj_out: device.buffer(max_f32_rows * h * size_of::<f32>())?,
            router_logits: device.buffer(max_f32_rows * e * size_of::<f32>())?,
            router_shared_logits: device.buffer((e + 1) * size_of::<f32>())?,
            moe_out: device.buffer(max_f32_rows * h * size_of::<f32>())?,
            shared_gate: device.buffer(max_f32_rows * s_inter * size_of::<f32>())?,
            shared_up: device.buffer(max_f32_rows * s_inter * size_of::<f32>())?,
            shared_gate_up: device.buffer(2 * s_inter * size_of::<f32>())?,
            shared_inter_f16: device.buffer(max_f32_rows * s_inter * size_of::<u16>())?,
            shared_down: device.buffer(max_f32_rows * h * size_of::<f32>())?,
            shared_scalar: device.buffer(max_f32_rows * size_of::<f32>())?,
            moe_ws: MoeGroupedWorkspace::allocate(device, max_f32_rows, e, top_k, h, inter)?,
            moe_tensor_scratch,
            moe_chained_counters,
            norm_f16: device.buffer(norm_f16_rows * max_in_features * size_of::<u16>())?,
            act_scratch: device.buffer(max_f32_rows * max_in_features * size_of::<f32>())?,
            skinny_row_sums: device.buffer(max_f32_rows * groups_64 * size_of::<f32>())?,
            w4a8_codes: device.buffer(max_f32_rows * max_in_features)?,
            w4a8_scales: device.buffer(max_f32_rows * groups_64 * 2 * size_of::<f32>())?,
            final_norm_in: device.buffer(logits_rows * h * size_of::<f32>())?,
            final_norm_out: device.buffer(logits_rows * h * size_of::<f32>())?,
            logits_buf: device.buffer(logits_rows * vocab * size_of::<f32>())?,
            verify_partial: device.buffer(verify_partial_stride * MAX_BATCH_LANES)?,
            verify_best: device.buffer(verify_best_stride * MAX_BATCH_LANES)?,
            verify_summary: device.buffer(verify_summary_stride * MAX_BATCH_LANES)?,
            verify_row_stats: device.buffer(verify_row_stats_stride * MAX_BATCH_LANES)?,
            verify_partial_stride,
            verify_best_stride,
            verify_summary_stride,
            verify_row_stats_stride,
            chain_conv_idx,
            chain_parent,
        })
    }

    fn linear_scratch(&self, activation_format: ActivationFormat) -> LinearScratch<'_> {
        match activation_format {
            ActivationFormat::Fp32 => LinearScratch::new(),
            ActivationFormat::Bf16 => LinearScratch::new()
                .with_activation(Some(&self.act_scratch))
                .with_skinny_row_sums(Some(&self.skinny_row_sums)),
            ActivationFormat::Auto | ActivationFormat::Int8 => LinearScratch::new()
                .with_activation(Some(&self.act_scratch))
                .with_skinny_row_sums(Some(&self.skinny_row_sums))
                .with_w4a8_codes(Some(&self.w4a8_codes))
                .with_mxu_or_w4a8_scales(Some(&self.w4a8_scales)),
        }
    }

    fn total_bytes(&self) -> u64 {
        let bufs = [
            &self.tokens_buf,
            &self.hidden,
            &self.norm_x,
            &self.qkv_raw,
            &self.conv_out,
            &self.z_buf,
            &self.gdn_qkvz_buf,
            &self.gate_a,
            &self.gate_b,
            &self.gate_ab,
            &self.g_buf,
            &self.beta_buf,
            &self.gdn_y,
            &self.gdn_gated,
            &self.gdn_wy_ws,
            &self.qg_buf,
            &self.q_buf,
            &self.q_rot_buf,
            &self.attn_gate_buf,
            &self.k_buf,
            &self.v_buf,
            &self.attn_qkv_buf,
            &self.attn_y,
            &self.attn_partial,
            &self.attn_meta,
            &self.batch_page_tables,
            &self.batch_lanes_buf,
            &self.proj_out,
            &self.router_logits,
            &self.router_shared_logits,
            &self.moe_out,
            &self.shared_gate,
            &self.shared_up,
            &self.shared_gate_up,
            &self.shared_inter_f16,
            &self.shared_down,
            &self.shared_scalar,
            &self.norm_f16,
            &self.act_scratch,
            &self.skinny_row_sums,
            &self.w4a8_codes,
            &self.w4a8_scales,
            &self.final_norm_in,
            &self.final_norm_out,
            &self.logits_buf,
            &self.verify_partial,
            &self.verify_best,
            &self.verify_summary,
            &self.verify_row_stats,
            &self.chain_conv_idx,
            &self.chain_parent,
        ];
        let mut total: u64 = bufs.iter().map(|b| b.len() as u64).sum();
        if let Some(ts) = &self.moe_tensor_scratch {
            total += (ts.x_grouped_half.len()
                + ts.inter_padded_half.len()
                + ts.tiles_128.len()
                + ts.indirect_args_128.len()
                + ts.x_codes.len()
                + ts.x_scales.len()
                + ts.inter_codes.len()
                + ts.inter_scales.len()) as u64;
        }
        if let Some(counters) = &self.moe_chained_counters {
            total += counters.len() as u64;
        }
        total
    }
}

// ---------------------------------------------------------------------------
// Per-session GPU state (`CloverSession`)
// ---------------------------------------------------------------------------

struct CloverGdnStaging {
    /// `[MAX_SPEC_WIDTH, conv_dim]` F32 pre-conv QKV rows.
    staged_raw_qkv: Buffer,
    /// `[MAX_SPEC_WIDTH, conv_dim]` F32 post-conv + normalized QKV rows.
    staged_norm_conv_qkv: Buffer,
    /// `[MAX_SPEC_WIDTH, value_heads]` F32.
    staged_g: Buffer,
    /// `[MAX_SPEC_WIDTH, value_heads]` F32.
    staged_beta: Buffer,
}

struct CloverGdnLayerState {
    /// `[3, conv_dim]` F32 clean committed conv history.
    conv_state: Buffer,
    /// `[value_heads, value_dim, key_dim]` F32 clean committed SSM state.
    ssm_state: Buffer,
    /// Ping-pong deferred slab sized by `gdn_deferred_slab_bytes` for batched8 GDN verify/flush.
    pending_slab: Option<Buffer>,
    /// Lazily allocated fallback staging for tiny shapes that bypass `batched8` constraints.
    staging: Option<CloverGdnStaging>,
}

/// Per-request mutable GPU state for [`CloverModel`], owning paged KV handles,
/// clean GDN recurrent/conv states, deferred-commit staging buffers, and a GPU
/// penalty count buffer.
pub struct CloverSession {
    device: Arc<Device>,
    kv_pool: Arc<KvPagePool>,
    max_context: usize,
    page_size: usize,
    committed_len: usize,
    pages: Vec<Arc<PhysicalPage>>,
    page_table_buf: Buffer,
    page_table_dirty: bool,
    gdn: Vec<CloverGdnLayerState>,
    conv_dim: usize,
    value_heads: usize,
    batched8_deferred: bool,
    pending_commit_count: usize,
    gdn_pending_slot: usize,
    vocab_size: usize,
    counts_buf: Option<Buffer>,
    counts_sync_id: u64,
}

impl CloverSession {
    fn new(
        device: Arc<Device>,
        kv_pool: Arc<KvPagePool>,
        config: &CloverMoeConfig,
        max_context: usize,
    ) -> Result<Self, CloverModelError> {
        let page_size = kv_pool.layout().page_size;
        let max_pages = max_context.div_ceil(page_size).max(1) + 2;
        let page_table_buf = device.buffer(max_pages * size_of::<u32>())?;

        let conv_dim = config.gdn_conv_dim();
        let value_heads = config.linear_num_value_heads;
        let value_dim = config.linear_value_head_dim;
        let key_heads = config.linear_num_key_heads;
        let key_dim = config.linear_key_head_dim;
        let batched8_deferred = key_dim == 128
            && value_dim.is_multiple_of(32)
            && conv_dim.is_multiple_of(4)
            && key_heads > 0
            && value_heads.is_multiple_of(key_heads);
        let delta_count = config
            .layer_types
            .iter()
            .filter(|&&t| t == CloverLayerType::LinearAttention)
            .count();

        let conv_bytes = (config.linear_conv_kernel_dim - 1) * conv_dim * size_of::<f32>();
        let ssm_bytes = value_heads * value_dim * key_dim * size_of::<f32>();
        let mut gdn = Vec::with_capacity(delta_count);
        for _ in 0..delta_count {
            let mut conv_state = device.buffer(conv_bytes)?;
            let mut ssm_state = device.buffer(ssm_bytes)?;
            conv_state.zero();
            ssm_state.zero();
            gdn.push(CloverGdnLayerState {
                conv_state,
                ssm_state,
                pending_slab: None,
                staging: None,
            });
        }

        Ok(Self {
            device,
            kv_pool,
            max_context,
            page_size,
            committed_len: 0,
            pages: Vec::new(),
            page_table_buf,
            page_table_dirty: true,
            gdn,
            conv_dim,
            value_heads,
            batched8_deferred,
            pending_commit_count: 0,
            gdn_pending_slot: 0,
            vocab_size: config.vocab_size,
            counts_buf: None,
            counts_sync_id: 0,
        })
    }

    /// Number of committed causal tokens currently held in this session.
    pub const fn committed_len(&self) -> usize {
        self.committed_len
    }

    /// Maximum sequence length supported by this session.
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Number of accepted causal verify rows awaiting deferred fold into GDN/conv state.
    pub const fn pending_commit_count(&self) -> usize {
        self.pending_commit_count
    }

    /// Number of physical KV pages currently held by this session.
    pub fn allocated_pages(&self) -> usize {
        self.pages.len()
    }

    /// Reset this session back to empty state, returning all physical KV pages to [`KvPagePool`].
    pub fn reset(&mut self) {
        self.pages.clear();
        self.committed_len = 0;
        self.pending_commit_count = 0;
        self.gdn_pending_slot = 0;
        self.page_table_dirty = true;
        for layer in &mut self.gdn {
            layer.conv_state.zero();
            layer.ssm_state.zero();
        }
        if let Some(buf) = &mut self.counts_buf {
            buf.zero();
        }
        self.counts_sync_id = 0;
    }

    /// Read all committed GDN `(conv_state, ssm_state)` FP32 tensors from GPU memory.
    ///
    /// Callers must call [`CloverModel::flush_pending_commit`] first if
    /// `self.pending_commit_count() > 0`.
    #[allow(clippy::type_complexity)]
    pub fn read_gdn_states_f32(&self) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), CloverModelError> {
        if self.pending_commit_count > 0 {
            return Err(CloverModelError::InvalidState(format!(
                "cannot read GDN states with {} pending deferred rows; call flush_pending_commit first",
                self.pending_commit_count
            )));
        }
        let mut convs = Vec::with_capacity(self.gdn.len());
        let mut ssms = Vec::with_capacity(self.gdn.len());
        for layer in &self.gdn {
            convs.push(layer.conv_state.read_f32()?);
            ssms.push(layer.ssm_state.read_f32()?);
        }
        Ok((convs, ssms))
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    pub(crate) fn pages(&self) -> &[Arc<PhysicalPage>] {
        &self.pages
    }

    pub(crate) fn gdn_layer_count(&self) -> usize {
        self.gdn.len()
    }

    pub(crate) fn gdn_state(&self, delta_idx: usize) -> Option<(&Buffer, &Buffer)> {
        self.gdn
            .get(delta_idx)
            .map(|l| (&l.conv_state, &l.ssm_state))
    }

    pub(crate) fn gdn_state_mut(&mut self, delta_idx: usize) -> Option<(&mut Buffer, &mut Buffer)> {
        self.gdn
            .get_mut(delta_idx)
            .map(|l| (&mut l.conv_state, &mut l.ssm_state))
    }

    pub(crate) fn clear_pending_commit(&mut self) {
        self.pending_commit_count = 0;
        self.gdn_pending_slot = 0;
    }

    pub(crate) fn attach_pages_raw(
        &mut self,
        pages: Vec<Arc<PhysicalPage>>,
        committed_len: usize,
    ) -> Result<(), CloverModelError> {
        if committed_len > self.max_context {
            return Err(CloverModelError::InvalidSession(format!(
                "committed_len {committed_len} exceeds session max_context {}",
                self.max_context
            )));
        }
        let expected_pages = committed_len.div_ceil(self.page_size);
        if pages.len() != expected_pages {
            return Err(CloverModelError::InvalidSession(format!(
                "attached page count {} does not match expected {expected_pages} for committed_len {committed_len}",
                pages.len()
            )));
        }
        for page in &pages {
            if !page.belongs_to(&self.kv_pool) {
                return Err(CloverModelError::InvalidSession(
                    "attached physical page belongs to a different KvPagePool".to_owned(),
                ));
            }
        }
        self.pages = pages;
        self.committed_len = committed_len;
        self.pending_commit_count = 0;
        self.gdn_pending_slot = 0;
        self.page_table_dirty = true;
        self.sync_page_table()?;
        Ok(())
    }

    pub(crate) fn set_page_at(
        &mut self,
        page_index: usize,
        page: Arc<PhysicalPage>,
    ) -> Result<(), CloverModelError> {
        if !page.belongs_to(&self.kv_pool) {
            return Err(CloverModelError::InvalidSession(
                "physical page belongs to a different KvPagePool".to_owned(),
            ));
        }
        let max_pages = self.max_context.div_ceil(self.page_size);
        if page_index >= max_pages {
            return Err(CloverModelError::InvalidSession(format!(
                "page_index {page_index} out of range for max_pages {max_pages}"
            )));
        }
        while self.pages.len() < page_index {
            self.pages.push(Arc::new(self.kv_pool.allocate()?));
        }
        if page_index == self.pages.len() {
            self.pages.push(page);
        } else {
            self.pages[page_index] = page;
        }
        self.page_table_dirty = true;
        self.sync_page_table()?;
        Ok(())
    }

    fn ensure_staging_allocated(&mut self) -> Result<(), CloverModelError> {
        if self.batched8_deferred {
            let slab_bytes =
                gdn_deferred_slab_bytes(MAX_SPEC_WIDTH, self.conv_dim, self.value_heads);
            for layer in &mut self.gdn {
                if layer.pending_slab.is_none() {
                    layer.pending_slab = Some(self.device.buffer(slab_bytes)?);
                }
            }
        } else {
            let qkv_bytes = MAX_SPEC_WIDTH * self.conv_dim * size_of::<f32>();
            let gate_bytes = MAX_SPEC_WIDTH * self.value_heads * size_of::<f32>();
            for layer in &mut self.gdn {
                if layer.staging.is_none() {
                    layer.staging = Some(CloverGdnStaging {
                        staged_raw_qkv: self.device.buffer(qkv_bytes)?,
                        staged_norm_conv_qkv: self.device.buffer(qkv_bytes)?,
                        staged_g: self.device.buffer(gate_bytes)?,
                        staged_beta: self.device.buffer(gate_bytes)?,
                    });
                }
            }
        }
        Ok(())
    }

    fn sync_counts_buf(
        &mut self,
        penalty: &mut CloverPenaltyState,
    ) -> Result<(), CloverModelError> {
        if !penalty.params().is_active() {
            return Ok(());
        }
        let allocated_now = self.counts_buf.is_none();
        if allocated_now {
            let mut buf = self.device.buffer(self.vocab_size * size_of::<u32>())?;
            buf.zero();
            self.counts_buf = Some(buf);
            self.counts_sync_id = 0;
        }
        let full_sync =
            self.counts_sync_id != penalty.instance_id() || penalty.needs_full_counts_sync();
        let buf = self.counts_buf.as_mut().expect("initialized above");
        if full_sync {
            if self.counts_sync_id != 0 {
                buf.zero();
            }
            let sparse_limit = (self.vocab_size / 4).max(1);
            let mut sparse_count = 0usize;
            for (tok_id, count) in penalty.iter_counts() {
                if count == 0 {
                    continue;
                }
                sparse_count += 1;
                if sparse_count > sparse_limit {
                    let dense = penalty.counts_snapshot_for_gpu();
                    buf.write_u32(&dense)?;
                    break;
                }
                buf.write_range((tok_id as usize) * size_of::<u32>(), &count.to_le_bytes())?;
            }
            self.counts_sync_id = penalty.instance_id();
            penalty.mark_counts_synced();
        } else {
            let mut dirty = Vec::with_capacity(MAX_SPEC_WIDTH);
            penalty.take_dirty_counts_into(&mut dirty);
            for (tok_id, count) in dirty {
                buf.write_range((tok_id as usize) * size_of::<u32>(), &count.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn counts_buf_if_active(&self, penalty: &CloverPenaltyState) -> Option<&Buffer> {
        if penalty.params().is_active() {
            self.counts_buf.as_ref()
        } else {
            None
        }
    }

    /// Copy-on-Write page guard: ensures `[start_pos .. start_pos + count)` is backed
    /// by uniquely owned writable [`PhysicalPage`]s so preview/verify writes never
    /// mutate pages shared with a `RadixCache`.
    fn ensure_writable_pages_for(
        &mut self,
        start_pos: usize,
        count: usize,
    ) -> Result<(), CloverModelError> {
        let end_pos = start_pos
            .checked_add(count)
            .ok_or_else(|| CloverModelError::InvalidSession("KV position overflow".to_owned()))?;
        if end_pos > self.max_context {
            return Err(CloverModelError::InvalidSession(format!(
                "token range {start_pos}..{end_pos} exceeds session max_context {}",
                self.max_context
            )));
        }
        if count == 0 {
            return Ok(());
        }

        // CoW split partial tail page if shared (`Arc::strong_count > 1`).
        if !start_pos.is_multiple_of(self.page_size) {
            let tail_idx = start_pos / self.page_size;
            if let Some(existing) = self.pages.get(tail_idx) {
                if Arc::strong_count(existing) > 1 {
                    let fresh = Arc::new(self.kv_pool.allocate()?);
                    fresh.write_bytes(existing.as_bytes())?;
                    self.pages[tail_idx] = fresh;
                    self.page_table_dirty = true;
                }
            }
        }

        // Also CoW-split any existing page strictly inside `[start_pos .. end_pos)` if shared.
        let first_write_page = start_pos / self.page_size;
        let needed_pages = end_pos.div_ceil(self.page_size);
        for page_idx in first_write_page..self.pages.len().min(needed_pages) {
            if Arc::strong_count(&self.pages[page_idx]) > 1 {
                let fresh = Arc::new(self.kv_pool.allocate()?);
                fresh.write_bytes(self.pages[page_idx].as_bytes())?;
                self.pages[page_idx] = fresh;
                self.page_table_dirty = true;
            }
        }

        while self.pages.len() < needed_pages {
            self.pages.push(Arc::new(self.kv_pool.allocate()?));
            self.page_table_dirty = true;
        }
        self.sync_page_table()
    }

    fn sync_page_table(&mut self) -> Result<(), CloverModelError> {
        if !self.page_table_dirty {
            return Ok(());
        }
        let needed_bytes = self.pages.len().max(1) * size_of::<u32>();
        if self.page_table_buf.len() < needed_bytes {
            self.page_table_buf = self.device.buffer(needed_bytes)?;
        }
        if !self.pages.is_empty() {
            let slots: Vec<u32> = self.pages.iter().map(|p| p.slot_id()).collect();
            self.page_table_buf.write_u32(&slots)?;
        }
        self.page_table_dirty = false;
        Ok(())
    }

    fn truncate_unused_tail_pages(&mut self) -> Result<(), CloverModelError> {
        let needed_pages = self.committed_len.div_ceil(self.page_size);
        if self.pages.len() > needed_pages {
            self.pages.truncate(needed_pages);
            self.page_table_dirty = true;
            self.sync_page_table()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// `CloverModel`
// ---------------------------------------------------------------------------

/// Loaded Clover Metal GPU model supporting causal `AR`, chunked prefill,
/// `BD-GDN` block preview with coreset routing, self-speculative verification
/// with clean deferred-commit rollback, and NVMe `MoeSlotPool` expert streaming.
pub struct CloverModel {
    device: Arc<Device>,
    config: CloverMoeConfig,
    generation_config: Option<CloverGenerationConfig>,
    weight_identity: String,
    kv_pool: Arc<KvPagePool>,
    kv_format: KvFormat,
    page_size: usize,
    max_context: usize,
    activation_format: ActivationFormat,
    residency_plan: UmaResidencyPlan,
    resident_bytes: CloverResidentBytes,
    geometry: CloverModelGeometry,
    embed_tokens: GpuLinearWeight,
    layers: Vec<GpuDecoderLayer>,
    final_norm_1c: Buffer,
    lm_head: GpuLinearWeight,
    moe_stream: Option<RefCell<CloverMoeStreamState>>,
    workspace: RefCell<CloverWorkspace>,
}

impl CloverModel {
    /// Open a Clover checkpoint directory and upload it onto Metal.
    pub fn open(dir: &Path, options: CloverRuntimeOptions) -> Result<Self, CloverModelError> {
        Self::open_with_auto_pool_cap(dir, options, None)
    }

    /// Open a Clover checkpoint directory with an optional
    /// [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap.
    pub fn open_with_auto_pool_cap(
        dir: &Path,
        options: CloverRuntimeOptions,
        auto_expert_pool_cap_bytes: Option<usize>,
    ) -> Result<Self, CloverModelError> {
        Self::open_with_residency(dir, options, auto_expert_pool_cap_bytes, None)
    }

    /// Open a Clover checkpoint directory with an optional
    /// [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap and optional v2
    /// [`ExpertHotsetProfile`] for concave marginal-miss-bytes slot allocation.
    pub fn open_with_residency(
        dir: &Path,
        options: CloverRuntimeOptions,
        auto_expert_pool_cap_bytes: Option<usize>,
        hotset_profile: Option<&ExpertHotsetProfile>,
    ) -> Result<Self, CloverModelError> {
        let streaming_hint = !matches!(
            options.expert_residency,
            ExpertResidencyPolicy::ForceResident
        );
        let weights = CloverWeights::open_with_options(
            dir,
            CloverLoadOptions {
                streaming_experts: streaming_hint,
            },
        )?;
        Self::from_weights_with_residency(
            &weights,
            options,
            auto_expert_pool_cap_bytes,
            hotset_profile,
        )
    }

    /// Build a [`CloverModel`] from an already-opened [`CloverWeights`] checkpoint.
    pub fn from_weights(
        weights: &CloverWeights,
        options: CloverRuntimeOptions,
    ) -> Result<Self, CloverModelError> {
        Self::from_weights_with_residency(weights, options, None, None)
    }

    /// Build a [`CloverModel`] from an already-opened [`CloverWeights`] checkpoint
    /// with an optional [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap.
    pub fn from_weights_with_auto_pool_cap(
        weights: &CloverWeights,
        options: CloverRuntimeOptions,
        auto_expert_pool_cap_bytes: Option<usize>,
    ) -> Result<Self, CloverModelError> {
        Self::from_weights_with_residency(weights, options, auto_expert_pool_cap_bytes, None)
    }

    /// Build a [`CloverModel`] from an already-opened [`CloverWeights`] checkpoint
    /// with an optional [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap
    /// and optional v2 [`ExpertHotsetProfile`] for concave slot allocation.
    pub fn from_weights_with_residency(
        weights: &CloverWeights,
        options: CloverRuntimeOptions,
        auto_expert_pool_cap_bytes: Option<usize>,
        hotset_profile: Option<&ExpertHotsetProfile>,
    ) -> Result<Self, CloverModelError> {
        let config = weights.config().clone();
        let page_size = if options.page_size == 0 {
            DEFAULT_KV_PAGE_SIZE
        } else {
            options.page_size
        };
        let max_context = if options.max_context == 0 {
            config.max_position_embeddings
        } else {
            options.max_context.min(config.max_position_embeddings)
        };

        let embed_spec = weights.resolve_embed_tokens()?;
        let embed_fmt = linear_format_to_embed_format(embed_spec.format);

        let probe = Device::open(&[])?;
        let tier = HardwareTier::from_device(&probe);
        let recommended_ws = probe.recommended_max_working_set_bytes();
        let total_uma = metal::os::total_memory_bytes().unwrap_or(recommended_ws);

        let num_attn_layers = config
            .layer_types
            .iter()
            .filter(|&&t| t == CloverLayerType::FullAttention)
            .count();
        let kv_layout = KvPoolLayout::new(
            options.kv_format,
            num_attn_layers,
            page_size,
            config.num_key_value_heads,
            config.head_dim,
        )?;
        let pool_pages = options
            .pool_pages
            .unwrap_or_else(|| max_context.div_ceil(page_size).max(4) + 2)
            .max(1);
        let kv_pool_bytes_est = kv_layout.slot_bytes().saturating_mul(pool_pages);

        let stream_specs = weights.moe_stream_specs()?;
        let total_expert_bytes: usize = stream_specs
            .iter()
            .map(|s| s.total_expert_bytes)
            .fold(0usize, usize::saturating_add);
        let non_expert_bytes = (weights.gpu_weight_bytes() as usize)
            .saturating_sub(total_expert_bytes)
            .saturating_add(kv_pool_bytes_est);

        // Native SplitAffine/SplitBf16/SplitF32 pools require zero split-interleave staging.
        let shared_staging_bytes = 0usize;

        let residency_plan = weights.plan_expert_residency_context_first(
            recommended_ws,
            total_uma,
            non_expert_bytes,
            shared_staging_bytes,
            options.expert_residency,
            auto_expert_pool_cap_bytes,
            hotset_profile,
        )?;
        let is_streamed = residency_plan.is_streamed();
        let enable_w4a8 = options.activation_format.uses_w4a8_prefill();

        let kernels = required_clover_kernels(
            embed_fmt,
            tier,
            enable_w4a8,
            is_streamed,
            options.extra_kernels,
        );
        let device = Arc::new(Device::open(&kernels)?);

        let mut upload_ctx = weights.upload_context(&device);
        if !options.disable_private_weights {
            upload_ctx = upload_ctx.with_private_weights(PRIVATE_WEIGHT_MIN_BYTES);
        }

        let embed_tokens = upload_ctx.upload_linear(&embed_spec)?;
        let lm_head_spec = weights.resolve_lm_head()?;
        let lm_head = upload_ctx.upload_linear(&lm_head_spec)?;
        let final_norm_meta = weights.resolve_final_norm()?;
        let final_norm_1c = upload_norm_1c(&device, weights, &final_norm_meta)?;

        let mut gpu_weight_bytes = linear_weight_bytes(&embed_tokens)
            + linear_weight_bytes(&lm_head)
            + final_norm_1c.len() as u64;
        let mut dense_trunk_bytes = final_norm_1c.len() as u64 + linear_weight_bytes(&lm_head);
        let mut expert_bytes_total = 0u64;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut delta_idx = 0usize;
        let mut attn_idx = 0usize;
        let mut layer_split_modes = Vec::with_capacity(config.num_hidden_layers);

        for layer_idx in 0..config.num_hidden_layers {
            let spec = weights.resolve_layer(layer_idx)?;
            let input_layernorm_1c = upload_norm_1c(&device, weights, &spec.input_layernorm)?;
            let post_attention_layernorm_1c =
                upload_norm_1c(&device, weights, &spec.post_attention_layernorm)?;
            let norm_pair_bytes =
                (input_layernorm_1c.len() + post_attention_layernorm_1c.len()) as u64;
            gpu_weight_bytes += norm_pair_bytes;
            dense_trunk_bytes += norm_pair_bytes;

            let attn = match spec.attn {
                CloverLayerAttnSpec::Linear(lin) => {
                    let (mut qkv_children, in_proj_qkvz) = upload_affine_group_stacked(
                        &upload_ctx,
                        &[&lin.in_proj_qkv, &lin.in_proj_z],
                    )?;
                    let in_proj_qkv = TrunkLinear::plain(qkv_children.remove(0));
                    let in_proj_z = TrunkLinear::plain(qkv_children.remove(0));
                    let (in_proj_a, in_proj_b, in_proj_ab_bf16) = upload_bf16_pair_stacked(
                        &upload_ctx,
                        &lin.in_proj_a,
                        &lin.in_proj_b,
                        WEIGHT_BUFFER_ALIGNMENT,
                    )?;
                    let out_proj = TrunkLinear::plain(upload_ctx.upload_linear(&lin.out_proj)?);
                    let conv1d_weight_bf16 =
                        upload_conv1d_bf16(&device, &upload_ctx, &lin.conv1d_weight)?;
                    let conv_right_weight_f32 =
                        upload_ctx.upload_bd_gdn_conv_right(&lin.conv_right_weight)?;
                    let a_log = upload_ctx.upload_float_as_f32(&lin.a_log)?;
                    let dt_bias = upload_ctx.upload_float_as_f32(&lin.dt_bias)?;
                    let bd_softmax_logit_scale =
                        upload_ctx.upload_float_as_f32(&lin.bd_softmax_logit_scale)?;
                    let bd_softmax_history_bias =
                        upload_ctx.upload_float_as_f32(&lin.bd_softmax_history_bias)?;
                    let bd_softmax_history_c =
                        upload_ctx.upload_float_as_f32(&lin.bd_softmax_history_c)?;
                    let norm_weight_1c = upload_norm_1c(&device, weights, &lin.norm_weight)?;

                    let attn_bytes = in_proj_qkv.resident_bytes()
                        + in_proj_z.resident_bytes()
                        + linear_weight_bytes(&in_proj_a)
                        + linear_weight_bytes(&in_proj_b)
                        + out_proj.resident_bytes()
                        + (conv1d_weight_bf16.len()
                            + conv_right_weight_f32.len()
                            + a_log.len()
                            + dt_bias.len()
                            + bd_softmax_logit_scale.len()
                            + bd_softmax_history_bias.len()
                            + bd_softmax_history_c.len()
                            + norm_weight_1c.len()) as u64;
                    gpu_weight_bytes += attn_bytes;
                    dense_trunk_bytes += attn_bytes;

                    let d_idx = delta_idx;
                    delta_idx += 1;
                    GpuLayerAttnWeights::Linear {
                        delta_idx: d_idx,
                        weights: Box::new(GpuLinearAttnWeights {
                            in_proj_qkv,
                            in_proj_z,
                            in_proj_qkvz,
                            in_proj_a,
                            in_proj_b,
                            in_proj_ab_bf16,
                            out_proj,
                            conv1d_weight_bf16,
                            conv_right_weight_f32,
                            a_log,
                            dt_bias,
                            bd_softmax_logit_scale,
                            bd_softmax_history_bias,
                            bd_softmax_history_c,
                            norm_weight_1c,
                        }),
                    }
                }
                CloverLayerAttnSpec::Full(full) => {
                    let (mut qkv_children, qkv_stacked) = upload_affine_group_stacked(
                        &upload_ctx,
                        &[&full.q_proj, &full.k_proj, &full.v_proj],
                    )?;
                    let q_proj = TrunkLinear::plain(qkv_children.remove(0));
                    let k_proj = TrunkLinear::plain(qkv_children.remove(0));
                    let v_proj = TrunkLinear::plain(qkv_children.remove(0));
                    let o_proj = TrunkLinear::plain(upload_ctx.upload_linear(&full.o_proj)?);
                    let q_norm_1c = upload_norm_1c(&device, weights, &full.q_norm)?;
                    let k_norm_1c = upload_norm_1c(&device, weights, &full.k_norm)?;

                    let attn_bytes = q_proj.resident_bytes()
                        + k_proj.resident_bytes()
                        + v_proj.resident_bytes()
                        + o_proj.resident_bytes()
                        + (q_norm_1c.len() + k_norm_1c.len()) as u64;
                    gpu_weight_bytes += attn_bytes;
                    dense_trunk_bytes += attn_bytes;

                    let a_idx = attn_idx;
                    attn_idx += 1;
                    GpuLayerAttnWeights::Full {
                        attn_idx: a_idx,
                        weights: Box::new(GpuFullAttnWeights {
                            q_proj,
                            k_proj,
                            v_proj,
                            qkv_stacked,
                            o_proj,
                            q_norm_1c,
                            k_norm_1c,
                        }),
                    }
                }
            };

            let (mut router_gate, mut router_shared_gate_bf16) = (None, None);

            let is_w13_split = match &spec.moe.experts {
                CloverMoeExpertLayout::SwitchMlp { .. }
                | CloverMoeExpertLayout::PerExpert { .. } => true,
                CloverMoeExpertLayout::FusedGateUp { split_mode, .. } => {
                    *split_mode == GateUpSplitMode::SplitHalves
                }
            };
            layer_split_modes.push(is_w13_split);

            let experts = if is_streamed {
                GpuRoutedExperts::Streamed {
                    pool_layer_idx: layer_idx,
                }
            } else {
                upload_resident_experts(&device, weights, &upload_ctx, &spec.moe.experts, &config)?
            };
            let exp_bytes = experts.resident_bytes();
            gpu_weight_bytes += exp_bytes;
            expert_bytes_total += exp_bytes;

            let shared = match (
                &spec.moe.shared_expert_gate_proj,
                &spec.moe.shared_expert_up_proj,
                &spec.moe.shared_expert_down_proj,
                &spec.moe.shared_expert_gate,
            ) {
                (Some(sg), Some(su), Some(sd), Some(sgate)) => {
                    let (mut gu_children, gate_up_stacked) =
                        upload_affine_group_stacked(&upload_ctx, &[sg, su])?;
                    let gate_proj = TrunkLinear::plain(gu_children.remove(0));
                    let up_proj = TrunkLinear::plain(gu_children.remove(0));
                    let down_proj = TrunkLinear::plain(upload_ctx.upload_linear(sd)?);
                    let gate_scalar_out_align_ok = (spec.moe.gate.out_features * size_of::<f32>())
                        .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT);
                    let gate_scalar_proj = if gate_scalar_out_align_ok {
                        let (r_w, s_w, stacked) = upload_bf16_pair_stacked(
                            &upload_ctx,
                            &spec.moe.gate,
                            sgate,
                            WEIGHT_BUFFER_ALIGNMENT,
                        )?;
                        router_gate = Some(r_w);
                        router_shared_gate_bf16 = stacked;
                        s_w
                    } else {
                        upload_ctx.upload_linear(sgate)?
                    };
                    let shared_bytes = gate_proj.resident_bytes()
                        + up_proj.resident_bytes()
                        + down_proj.resident_bytes()
                        + linear_weight_bytes(&gate_scalar_proj);
                    gpu_weight_bytes += shared_bytes;
                    dense_trunk_bytes += shared_bytes;
                    Some(GpuSharedExpert {
                        gate_proj,
                        up_proj,
                        gate_up_stacked,
                        down_proj,
                        gate_scalar_proj,
                    })
                }
                _ => None,
            };
            let router_gate = match router_gate {
                Some(r_w) => r_w,
                None => upload_ctx.upload_linear(&spec.moe.gate)?,
            };
            let router_bytes = linear_weight_bytes(&router_gate);
            gpu_weight_bytes += router_bytes;
            dense_trunk_bytes += router_bytes;

            layers.push(GpuDecoderLayer {
                input_layernorm_1c,
                post_attention_layernorm_1c,
                attn,
                moe: GpuMoeWeights {
                    router_gate,
                    router_shared_gate_bf16,
                    experts,
                    shared,
                },
            });
        }

        let kv_pool = KvPagePool::new(&device, kv_layout, pool_pages)?;
        let max_pages_per_lane = max_context.div_ceil(page_size).max(1) + 2;
        let workspace = CloverWorkspace::allocate(
            &device,
            &config,
            DEFAULT_WORKSPACE_ROWS,
            max_pages_per_lane,
        )?;

        let (moe_stream, moe_pool_bytes) = if is_streamed {
            let transport = AnyIoTransport::open_auto(&device, weights.shard_paths())?;
            let is_pread = matches!(transport, AnyIoTransport::Pread(_));
            let mut layer_pools = Vec::with_capacity(stream_specs.len());
            let mut caches = Vec::with_capacity(stream_specs.len());
            let mut disk_index = Vec::with_capacity(stream_specs.len());

            for (l, spec) in stream_specs.iter().enumerate() {
                let slots = residency_plan.layer_slots[l];
                let layer_pool = if layer_split_modes[l] {
                    MoeLayerSlotPool::allocate_split(&device, slots, spec.precision)?
                } else {
                    MoeLayerSlotPool::allocate(&device, slots, spec.precision)?
                };
                layer_pools.push(layer_pool);
                caches.push(MoeLayerCache::new(spec.num_experts, slots)?);
                disk_index.push(build_layer_disk_index(spec, layer_split_modes[l])?);
            }

            let pool = MoeSlotPool::new(&device, layer_pools, None)?;
            let stream_ws = MoeStreamWorkspace::allocate(
                &device,
                workspace.max_rows,
                config.num_experts_per_tok,
                config.hidden_size,
            )?;
            let pool_bytes = (pool.resident_bytes() + stream_ws.resident_bytes()) as u64;
            let promoted_resident = vec![false; stream_specs.len()];
            (
                Some(RefCell::new(CloverMoeStreamState {
                    disk_index,
                    transport,
                    is_pread,
                    pool,
                    caches,
                    promoted_resident,
                    stream_ws,
                    topk_scratch: Vec::with_capacity(
                        workspace.max_rows * config.num_experts_per_tok,
                    ),
                    lookahead_topk_scratch: Vec::new(),
                    pending_prefetch: None,
                    gpu_wave_ewma_secs: 0.001,
                    poisoned: false,
                    fault_countdown: None,
                })),
                pool_bytes,
            )
        } else {
            (None, 0u64)
        };

        let planar_repack_bytes = if device.supports_w4a8_mxu()
            && options.activation_format != ActivationFormat::Fp32
            && !is_streamed
        {
            repack_trunk_linears_planar(&device, &mut layers)?
        } else {
            (0, false)
        };
        gpu_weight_bytes += planar_repack_bytes.0;

        let gdn_state_elems_per_layer = config.linear_num_value_heads
            * config.linear_value_head_dim
            * config.linear_key_head_dim
            + config.gdn_conv_dim() * 3;
        let gdn_state_bytes = (delta_idx * gdn_state_elems_per_layer * size_of::<f32>()) as u64;
        let expert_bytes_denominator = config.num_experts.max(1) as u64;
        let expert_bytes_per_layer_sum = if is_streamed {
            (total_expert_bytes as u64) / expert_bytes_denominator
        } else {
            expert_bytes_total / expert_bytes_denominator
        };
        let geometry = CloverModelGeometry {
            dense_bytes_per_forward: dense_trunk_bytes + gdn_state_bytes,
            expert_bytes_per_layer_sum,
            num_experts: config.num_experts,
            verifier_top_k: config.num_experts_per_tok,
            hardware_tier: tier,
            planar_trunk_resident: planar_repack_bytes.1,
            is_moe_streamed: is_streamed,
        };

        let resident_bytes = CloverResidentBytes {
            gpu_weight_bytes,
            moe_pool_bytes,
            kv_pool_bytes: kv_pool.total_bytes(),
            scratch_bytes: workspace.total_bytes(),
        };

        Ok(Self {
            device,
            config,
            generation_config: weights.generation_config().cloned(),
            weight_identity: weights.weight_identity().to_owned(),
            kv_pool,
            kv_format: options.kv_format,
            page_size,
            max_context,
            activation_format: options.activation_format,
            residency_plan,
            resident_bytes,
            geometry,
            embed_tokens,
            layers,
            final_norm_1c,
            lm_head,
            moe_stream,
            workspace: RefCell::new(workspace),
        })
    }

    /// Model architecture configuration.
    pub const fn config(&self) -> &CloverMoeConfig {
        &self.config
    }

    /// Optional `generation_config.json` defaults.
    pub fn generation_config(&self) -> Option<&CloverGenerationConfig> {
        self.generation_config.as_ref()
    }

    /// Metal device backing this model.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Deterministic SHA-256 weight identity from [`CloverWeights`].
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    /// Shared paged KV cache pool.
    pub fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    /// KV cache storage format (`Bf16`, `Int8`, or `Fp32`).
    pub const fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Tokens per physical KV page.
    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    /// Whether routed MoE experts stream from NVMe via [`MoeSlotPool`].
    pub const fn is_moe_streamed(&self) -> bool {
        self.moe_stream.is_some()
    }

    /// Whether every MoE layer is either eagerly `FullResident` or has completed
    /// verified Identity-Slot in-place `FullResident` promotion.
    pub fn is_fully_promoted_resident(&self) -> bool {
        match &self.moe_stream {
            None => true,
            Some(cell) => {
                let st = cell.borrow();
                !st.poisoned && st.promoted_resident.iter().all(|&p| p)
            }
        }
    }

    /// Total cold expert bytes read from NVMe/storage by the streaming transport
    /// (`0` when eagerly resident or before any expert miss is faulted).
    pub fn stream_bytes_read(&self) -> u64 {
        self.moe_stream
            .as_ref()
            .map_or(0, |cell| cell.borrow().transport.total_bytes_read())
    }

    /// Total routed tokens observed across streamed MoE layers (minimum across
    /// layers, matching `ExpertHotsetTracker` gating).
    pub fn streamed_routed_tokens(&self) -> u64 {
        let Some(cell) = &self.moe_stream else {
            return 0;
        };
        let st = cell.borrow();
        st.caches
            .iter()
            .map(MoeLayerCache::routed_tokens)
            .min()
            .unwrap_or(0)
    }

    /// Snapshot ranked hot experts and `sorted_mass` (v2) from all streamed MoE
    /// layers when streamed and at least `min_tokens` routed tokens have been observed.
    pub fn export_expert_hotset(
        &self,
        weights_digest: impl Into<String>,
        min_tokens: u64,
    ) -> Option<ExpertHotsetProfile> {
        let st = self.moe_stream.as_ref()?.borrow();
        let observed = st
            .caches
            .iter()
            .map(MoeLayerCache::routed_tokens)
            .min()
            .unwrap_or(0);
        if observed < min_tokens {
            return None;
        }
        let top_ks = vec![self.config.num_experts_per_tok; st.caches.len()];
        Some(ExpertHotsetProfile::from_caches_with_top_k(
            weights_digest,
            &st.caches,
            &top_ks,
        ))
    }

    /// Prewarm free `Probation` slots in `MoeSlotPool` from a validated
    /// [`ExpertHotsetProfile`] (v1 or v2), sorting per-layer reads ascending by
    /// `(shard_index, file_offset)` for sequential NVMe I/O. Returns the total
    /// number of experts loaded; fails open per layer by rolling back unverified
    /// slot metadata and logging a warning on I/O error.
    pub fn prewarm_expert_hotset(
        &mut self,
        profile: &ExpertHotsetProfile,
    ) -> Result<usize, CloverModelError> {
        let Some(cell) = &self.moe_stream else {
            return Ok(0);
        };
        let mut st = cell.borrow_mut();
        if st.poisoned
            || !(1..=blocks::EXPERT_HOTSET_VERSION).contains(&profile.version)
            || profile.num_layers != st.caches.len()
            || profile.num_experts != self.config.num_experts
        {
            return Ok(0);
        }
        let done_epoch = st.pool.fence().completed_epoch();
        for cache in &mut st.caches {
            cache.advance_completed_epoch(done_epoch);
        }
        let mut total_loaded = 0usize;
        for lh in &profile.layers {
            let l = lh.layer;
            if l >= st.caches.len() || l >= st.disk_index.len() || st.promoted_resident[l] {
                continue;
            }
            let num_experts = st.caches[l].num_experts();
            let slot_count = st.caches[l].slot_count();
            let free_slots = slot_count.saturating_sub(st.caches[l].resident_count());
            if free_slots == 0 {
                continue;
            }
            let mut candidates = Vec::with_capacity(free_slots);
            for &eid in &lh.hot_experts {
                if (eid as usize) >= num_experts
                    || st.caches[l].slot_of(eid).is_some()
                    || candidates.contains(&eid)
                {
                    continue;
                }
                candidates.push(eid);
                if candidates.len() >= free_slots {
                    break;
                }
            }
            if candidates.is_empty() {
                continue;
            }
            let saved_cache = st.caches[l].clone();
            let mut loads = Vec::with_capacity(candidates.len());
            // Seed in reverse rank order so the hottest experts hold the newest
            // Probation timestamps if partial eviction occurs before first hit.
            for &eid in candidates.iter().rev() {
                match st.caches[l].seed_probation(eid) {
                    Ok(Some(slot)) => loads.push((eid, slot)),
                    Ok(None) => {
                        if st.caches[l].resident_count() >= slot_count {
                            break;
                        }
                    }
                    Err(_) => continue,
                }
            }
            if loads.is_empty() {
                continue;
            }
            {
                let idx_meta = &st.disk_index[l];
                loads.sort_by_key(|&(eid, _)| idx_meta.primary_disk_offset(eid as usize));
            }
            let load_result: Result<(), CloverModelError> = (|| {
                let layer_pool = st.pool.layer(l).ok_or_else(|| {
                    CloverModelError::InvalidState(format!(
                        "missing MoeLayerSlotPool for layer {l}"
                    ))
                })?;
                let ops = build_clover_layer_batch_ops(&st.disk_index[l], layer_pool, &loads)?;
                st.transport.load_batch_sync(&ops, None)?;
                Ok(())
            })();
            if let Err(err) = load_result {
                metal::log_warn!(
                    metal::log::LogDomain::Metal,
                    model = crate::MODEL_TYPE,
                    "expert-hotset prewarm failed on layer {l} ({err}); rolling back layer slots"
                );
                st.caches[l] = saved_cache;
                continue;
            }
            st.try_promote_layer(&self.device, l);
            total_loaded += loads.len();
        }
        Ok(total_loaded)
    }

    fn open_forward_encoder(&self) -> Result<Encoder<'_>, CloverModelError> {
        if self.is_fully_promoted_resident() {
            Ok(self.device.encode()?)
        } else {
            Ok(self.device.encode_plain()?)
        }
    }

    fn drain_pending_prefetch_before_finish(&self) -> Result<(), CloverModelError> {
        if let Some(cell) = &self.moe_stream {
            cell.borrow_mut().drain_pending_prefetch()?;
        }
        Ok(())
    }

    fn finish_streamed_encoder(&self, enc: Encoder<'_>) -> Result<(), CloverModelError> {
        if let Err(err) = enc.finish() {
            if let Some(cell) = &self.moe_stream {
                let mut st = cell.borrow_mut();
                st.drain_and_rollback_pending_prefetch_on_error();
                st.poisoned = true;
            }
            return Err(err.into());
        }
        if let Some(cell) = &self.moe_stream {
            cell.borrow_mut().release_all_pins_after_drain();
        }
        Ok(())
    }

    /// Total currently pinned streaming slots across all MoE layers (`0` when idle or `FullResident`).
    pub fn total_pinned_stream_slots(&self) -> usize {
        self.moe_stream.as_ref().map_or(0, |cell| {
            let mut st = cell.borrow_mut();
            let done = st.pool.fence().completed_epoch();
            for cache in &mut st.caches {
                cache.advance_completed_epoch(done);
            }
            st.caches.iter().map(MoeLayerCache::pinned_slot_count).sum()
        })
    }

    /// Fault-injection hook for integration tests verifying mid-forward `IoError` rollback.
    #[doc(hidden)]
    pub fn inject_stream_io_fault_after(&self, successes_before_fault: usize) {
        if let Some(cell) = &self.moe_stream {
            cell.borrow_mut().fault_countdown = Some(successes_before_fault);
        }
    }

    /// Computed UMA / NVMe expert residency plan.
    pub const fn residency_plan(&self) -> &UmaResidencyPlan {
        &self.residency_plan
    }

    /// Resident GPU memory breakdown.
    pub const fn resident_bytes(&self) -> CloverResidentBytes {
        self.resident_bytes
    }

    /// Physical DRAM geometry for concurrency-aware Roofline scheduling.
    pub const fn geometry(&self) -> CloverModelGeometry {
        self.geometry
    }

    /// Allocate a fresh [`CloverSession`] bounded to `max_context` tokens.
    pub fn create_session(&self, max_context: usize) -> Result<CloverSession, CloverModelError> {
        let clamped = if max_context == 0 {
            self.max_context
        } else {
            max_context.min(self.max_context)
        };
        CloverSession::new(
            Arc::clone(&self.device),
            Arc::clone(&self.kv_pool),
            &self.config,
            clamped,
        )
    }

    /// Flush any deferred accepted GDN/conv rows into clean `conv_state` / `ssm_state`.
    pub fn flush_pending_commit(
        &self,
        session: &mut CloverSession,
    ) -> Result<(), CloverModelError> {
        if session.pending_commit_count == 0 {
            return Ok(());
        }
        let enc = self.device.encode()?;
        self.encode_flush_pending_commit(&enc, session)?;
        enc.finish()?;
        session.pending_commit_count = 0;
        Ok(())
    }

    /// Chunked or full causal prefill for one session (`preview = false`).
    pub fn forward_prefill(
        &self,
        session: &mut CloverSession,
        tokens: &[u32],
        logit_mode: CloverLogitMode,
    ) -> Result<Vec<f32>, CloverModelError> {
        let mut lanes = [CloverPrefillLane { session, tokens }];
        self.forward_prefill_lanes(&mut lanes, logit_mode)
    }

    /// Multi-lane causal prefill (`preview = false`) sharing all linear & MoE dispatches.
    pub fn forward_prefill_lanes(
        &self,
        lanes: &mut [CloverPrefillLane<'_>],
        logit_mode: CloverLogitMode,
    ) -> Result<Vec<f32>, CloverModelError> {
        if lanes.is_empty() {
            return Err(CloverModelError::InvalidShape {
                context: "forward_prefill_lanes",
                detail: "at least 1 lane required".to_owned(),
            });
        }
        let mut total_rows = 0usize;
        let mut flat_tokens = Vec::new();
        let mut lane_offsets = Vec::with_capacity(lanes.len());
        let mut lane_start_pos = Vec::with_capacity(lanes.len());
        for lane in lanes.iter_mut() {
            if lane.tokens.is_empty() {
                return Err(CloverModelError::InvalidShape {
                    context: "forward_prefill_lanes",
                    detail: "empty token slice in prefill lane".to_owned(),
                });
            }
            validate_tokens(lane.tokens, self.config.vocab_size)?;
            lane_offsets.push(total_rows);
            lane_start_pos.push(lane.session.committed_len);
            lane.session
                .ensure_writable_pages_for(lane.session.committed_len, lane.tokens.len())?;
            flat_tokens.extend_from_slice(lane.tokens);
            total_rows += lane.tokens.len();
        }

        self.ensure_workspace_capacity(total_rows)?;
        let mut ws = self.workspace.borrow_mut();
        ws.tokens_buf.write_u32(&flat_tokens)?;

        let enc = self.open_forward_encoder()?;
        let mut stream_guard = CloverStreamCleanupGuard::new(self, &enc);
        {
            let mut sessions_refs: Vec<&mut CloverSession> =
                lanes.iter_mut().map(|l| &mut *l.session).collect();
            self.encode_flush_sessions_batched(&enc, &ws, &mut sessions_refs)?;
        }

        encode_embed_gather(
            &enc,
            total_rows,
            self.config.vocab_size,
            self.config.hidden_size,
            as_embed_weight(&self.embed_tokens),
            &ws.tokens_buf,
            &ws.hidden,
        )?;

        let h = self.config.hidden_size;
        let top_k = self.config.num_experts_per_tok;
        let step_phase = if matches!(logit_mode, CloverLogitMode::None) {
            StepPhase::IntermediatePrefillScan
        } else {
            StepPhase::FinalPrefillChunk
        };

        for layer in &self.layers {
            let attn_skinny = match &layer.attn {
                GpuLayerAttnWeights::Linear { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, total_rows)
                }
                GpuLayerAttnWeights::Full { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, total_rows)
                }
            };
            let attn_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.hidden,
                &layer.input_layernorm_1c,
                &ws.norm_x,
                total_rows,
                h,
                attn_skinny,
            )?;
            match &layer.attn {
                GpuLayerAttnWeights::Linear { delta_idx, weights } => {
                    self.encode_linear_attn_causal_lanes(
                        &enc,
                        &ws,
                        *delta_idx,
                        weights,
                        total_rows,
                        lanes,
                        &lane_offsets,
                        &attn_act,
                    )?;
                }
                GpuLayerAttnWeights::Full { attn_idx, weights } => {
                    self.encode_full_attn_causal_lanes(
                        &enc,
                        &ws,
                        *attn_idx,
                        weights,
                        total_rows,
                        lanes,
                        &lane_offsets,
                        &lane_start_pos,
                        &attn_act,
                    )?;
                }
            }
            encode_add(&enc, &ws.hidden, &ws.proj_out, &ws.hidden, total_rows * h)?;
            let moe_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.hidden,
                &layer.post_attention_layernorm_1c,
                &ws.norm_x,
                total_rows,
                h,
                layer.moe.has_skinny_f16_sibling(&self.device, total_rows),
            )?;
            let wrote_residual = self.encode_moe_block(
                &enc, &mut ws, &layer.moe, total_rows, None, top_k, step_phase, &moe_act,
            )?;
            if !wrote_residual {
                encode_add(&enc, &ws.hidden, &ws.moe_out, &ws.hidden, total_rows * h)?;
            }
        }

        self.drain_pending_prefetch_before_finish()?;

        let logits_rows = self.encode_final_logits(
            &enc,
            &ws,
            total_rows,
            logit_mode,
            &lanes
                .iter()
                .enumerate()
                .map(|(i, l)| lane_offsets[i] + l.tokens.len() - 1)
                .collect::<Vec<_>>(),
        )?;
        stream_guard.disarm();
        drop(stream_guard);
        self.finish_streamed_encoder(enc)?;

        for lane in lanes.iter_mut() {
            lane.session.pending_commit_count = 0;
            lane.session.committed_len += lane.tokens.len();
        }

        if logits_rows == 0 {
            Ok(Vec::new())
        } else {
            read_f32_prefix(&ws.logits_buf, logits_rows * self.config.vocab_size)
        }
    }

    /// Exact single-token (`M = 1`) causal autoregressive step (`preview = false`).
    pub fn forward_ar(
        &self,
        session: &mut CloverSession,
        token: u32,
    ) -> Result<Vec<f32>, CloverModelError> {
        let mut lanes = [CloverArLane { session, token }];
        self.forward_ar_batch(&mut lanes)
    }

    /// Multi-lane (`1..=8`) single-token causal autoregressive batch in one command buffer.
    pub fn forward_ar_batch(
        &self,
        lanes: &mut [CloverArLane<'_>],
    ) -> Result<Vec<f32>, CloverModelError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 || num_lanes > MAX_BATCH_LANES {
            return Err(CloverModelError::InvalidShape {
                context: "forward_ar_batch",
                detail: format!("lanes ({num_lanes}) must be in 1..={MAX_BATCH_LANES}"),
            });
        }
        let mut tokens = Vec::with_capacity(num_lanes);
        let mut start_positions = Vec::with_capacity(num_lanes);
        for lane in lanes.iter_mut() {
            validate_tokens(&[lane.token], self.config.vocab_size)?;
            start_positions.push(lane.session.committed_len);
            lane.session
                .ensure_writable_pages_for(lane.session.committed_len, 1)?;
            tokens.push(lane.token);
        }

        self.ensure_workspace_capacity(num_lanes)?;
        let mut ws = self.workspace.borrow_mut();
        ws.tokens_buf.write_u32(&tokens)?;

        let enc = self.open_forward_encoder()?;
        let mut stream_guard = CloverStreamCleanupGuard::new(self, &enc);
        {
            let mut sessions_refs: Vec<&mut CloverSession> =
                lanes.iter_mut().map(|l| &mut *l.session).collect();
            self.encode_flush_sessions_batched(&enc, &ws, &mut sessions_refs)?;
        }

        // Prepare batch page tables + lane descriptors when `num_lanes > 1`.
        let page_table_stride = if num_lanes > 1 {
            self.populate_ar_batch_descriptors(&mut ws, lanes, &start_positions)?
        } else {
            0
        };

        encode_embed_gather(
            &enc,
            num_lanes,
            self.config.vocab_size,
            self.config.hidden_size,
            as_embed_weight(&self.embed_tokens),
            &ws.tokens_buf,
            &ws.hidden,
        )?;

        let h = self.config.hidden_size;
        let top_k = self.config.num_experts_per_tok;

        for layer in &self.layers {
            let attn_skinny = match &layer.attn {
                GpuLayerAttnWeights::Linear { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, num_lanes)
                }
                GpuLayerAttnWeights::Full { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, num_lanes)
                }
            };
            let attn_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.hidden,
                &layer.input_layernorm_1c,
                &ws.norm_x,
                num_lanes,
                h,
                attn_skinny,
            )?;
            match &layer.attn {
                GpuLayerAttnWeights::Linear { delta_idx, weights } => {
                    self.encode_linear_attn_ar_batch(
                        &enc, &ws, *delta_idx, weights, lanes, &attn_act,
                    )?;
                }
                GpuLayerAttnWeights::Full { attn_idx, weights } => {
                    self.encode_full_attn_ar_batch(
                        &enc,
                        &ws,
                        *attn_idx,
                        weights,
                        lanes,
                        &start_positions,
                        page_table_stride,
                        &attn_act,
                    )?;
                }
            }
            encode_add(&enc, &ws.hidden, &ws.proj_out, &ws.hidden, num_lanes * h)?;
            let moe_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.hidden,
                &layer.post_attention_layernorm_1c,
                &ws.norm_x,
                num_lanes,
                h,
                layer.moe.has_skinny_f16_sibling(&self.device, num_lanes),
            )?;
            let wrote_residual = self.encode_moe_block(
                &enc,
                &mut ws,
                &layer.moe,
                num_lanes,
                None,
                top_k,
                StepPhase::DecodeOrVerify,
                &moe_act,
            )?;
            if !wrote_residual {
                encode_add(&enc, &ws.hidden, &ws.moe_out, &ws.hidden, num_lanes * h)?;
            }
        }

        let lm_act = self.encode_trunk_norm_and_cache(
            &enc,
            &ws,
            &ws.hidden,
            &self.final_norm_1c,
            &ws.final_norm_out,
            num_lanes,
            h,
            self.lm_head_accepts_skinny(num_lanes),
        )?;
        self.encode_linear_op_cached(
            &enc,
            &ws,
            &ws.final_norm_out,
            &self.lm_head,
            &ws.logits_buf,
            num_lanes,
            &lm_act,
        )?;
        self.drain_pending_prefetch_before_finish()?;
        stream_guard.disarm();
        drop(stream_guard);
        self.finish_streamed_encoder(enc)?;

        for lane in lanes.iter_mut() {
            lane.session.pending_commit_count = 0;
            lane.session.committed_len += 1;
        }
        read_f32_prefix(&ws.logits_buf, num_lanes * self.config.vocab_size)
    }

    /// Read-only `BD-GDN` block preview (`preview = true`, `1 <= block_tokens.len() <= 32`)
    /// returning flattened `[block_tokens.len(), vocab_size]` logits without mutating
    /// `session.committed_len`, `conv_state`, or `ssm_state`.
    pub fn forward_draft_preview(
        &self,
        session: &mut CloverSession,
        block_tokens: &[u32],
        spec: &CloverSpecConfig,
    ) -> Result<Vec<f32>, CloverModelError> {
        let (_, logits) = self.forward_draft_preview_with_hidden(session, block_tokens, spec)?;
        Ok(logits)
    }

    /// Same as [`Self::forward_draft_preview`], also returning the post-final-norm
    /// hidden state `[block_tokens.len() * hidden_size]` for hidden-state parity tests.
    pub fn forward_draft_preview_with_hidden(
        &self,
        session: &mut CloverSession,
        block_tokens: &[u32],
        spec: &CloverSpecConfig,
    ) -> Result<(Vec<f32>, Vec<f32>), CloverModelError> {
        let block_len = block_tokens.len();
        if block_len == 0 || block_len > MAX_BD_GDN_BLOCK_TOKENS {
            return Err(CloverModelError::InvalidShape {
                context: "forward_draft_preview",
                detail: format!(
                    "block_tokens len ({block_len}) must be in 1..={MAX_BD_GDN_BLOCK_TOKENS}"
                ),
            });
        }
        validate_tokens(block_tokens, self.config.vocab_size)?;
        session.ensure_writable_pages_for(session.committed_len, block_len)?;

        self.ensure_workspace_capacity(block_len)?;
        let mut ws = self.workspace.borrow_mut();
        ws.tokens_buf.write_u32(block_tokens)?;

        let enc = self.open_forward_encoder()?;
        let mut stream_guard = CloverStreamCleanupGuard::new(self, &enc);
        self.encode_flush_pending_commit_with_ws(&enc, &ws, session)?;

        let valid_mask = if block_len == 32 {
            u32::MAX
        } else {
            (1u32 << block_len) - 1
        };
        let valid_masks = [valid_mask];
        let mut sessions_arr = [session];

        self.encode_preview_trunk(
            &enc,
            &mut ws,
            &mut sessions_arr,
            block_len,
            &valid_masks,
            spec,
        )?;

        let h = self.config.hidden_size;
        encode_rmsnorm(
            &enc,
            &ws.hidden,
            &self.final_norm_1c,
            &ws.final_norm_out,
            h,
            block_len,
            self.config.rms_norm_eps,
        )?;
        self.encode_linear_op(
            &enc,
            &ws,
            &ws.final_norm_out,
            &self.lm_head,
            &ws.logits_buf,
            block_len,
        )?;
        self.drain_pending_prefetch_before_finish()?;
        stream_guard.disarm();
        drop(stream_guard);
        self.finish_streamed_encoder(enc)?;
        sessions_arr[0].pending_commit_count = 0;

        // Release any temporary scratch tail pages allocated strictly beyond committed_len.
        sessions_arr[0].truncate_unused_tail_pages()?;

        let final_hidden = read_f32_prefix(&ws.final_norm_out, block_len * h)?;
        let logits = read_f32_prefix(&ws.logits_buf, block_len * self.config.vocab_size)?;
        Ok((final_hidden, logits))
    }

    /// Execute one end-to-end self-speculative round (`BD-GDN` Draft -> Causal Verify ->
    /// Clean Rollback / Deferred Commit) for a single session.
    pub fn self_spec_round(
        &self,
        session: &mut CloverSession,
        pending_token: u32,
        penalty: &mut CloverPenaltyState,
        spec: &CloverSpecConfig,
        sampling: &CloverVerifySampling,
    ) -> Result<CloverVerifyOutcome, CloverModelError> {
        let mut lanes = [CloverSpecLane {
            session,
            pending_token,
            penalty,
            sampling: *sampling,
        }];
        let mut outcomes = self.self_spec_round_batch(&mut lanes, spec)?;
        Ok(outcomes.remove(0))
    }

    /// Execute one concurrent multi-lane (`1..=8`) self-speculative round:
    /// 1. Inline deferred-commit flush + batched `BD-GDN` preview with coreset masking.
    /// 2. Batched causal verify over `[pending_token, d_0..d_{W-2}]` (no coreset, `verify_top_k`).
    /// 3. Exact or entropy acceptance, KV tail truncation, deferred GDN commit (`pending = k`),
    ///    and penalty commit of strictly the `k` accepted+next response tokens.
    pub fn self_spec_round_batch(
        &self,
        lanes: &mut [CloverSpecLane<'_>],
        spec: &CloverSpecConfig,
    ) -> Result<Vec<CloverVerifyOutcome>, CloverModelError> {
        spec.validate(&self.config)?;
        let num_lanes = lanes.len();
        if num_lanes == 0 || num_lanes > MAX_BATCH_LANES {
            return Err(CloverModelError::InvalidShape {
                context: "self_spec_round_batch",
                detail: format!("lanes ({num_lanes}) must be in 1..={MAX_BATCH_LANES}"),
            });
        }
        let width = spec.width;
        let draft_len = width - 1;
        let mask_id = self.config.mask_token_id;
        let vocab = self.config.vocab_size;

        for lane in lanes.iter_mut() {
            validate_tokens(&[lane.pending_token], vocab)?;
            lane.session.ensure_staging_allocated()?;
            lane.session
                .ensure_writable_pages_for(lane.session.committed_len, width)?;
        }

        // ---- Phase 1: Batched BD-GDN Draft Preview (`[pending_token, MASK, ..., MASK]`) ----
        let total_rows = num_lanes * width;
        self.ensure_workspace_capacity(total_rows)?;

        let mut draft_blocks = Vec::with_capacity(total_rows);
        let mut valid_masks = Vec::with_capacity(num_lanes);
        let lane_mask = (1u32 << width) - 1;
        for lane in lanes.iter() {
            draft_blocks.push(lane.pending_token);
            for _ in 0..draft_len {
                draft_blocks.push(mask_id);
            }
            valid_masks.push(lane_mask);
        }

        // Draft tokens & optional draft probabilities (for Exact stochastic rejection sampling).
        let mut per_lane_drafts: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
        let mut per_lane_draft_probs: Vec<Option<Vec<Vec<f32>>>> = Vec::with_capacity(num_lanes);

        {
            let mut ws = self.workspace.borrow_mut();
            ws.tokens_buf.write_u32(&draft_blocks)?;
            let enc = self.open_forward_encoder()?;
            let mut stream_guard = CloverStreamCleanupGuard::new(self, &enc);

            // Step 0: inline batched deferred commit into clean GDN/conv state (zero copy).
            {
                let mut sessions_refs: Vec<&mut CloverSession> =
                    lanes.iter_mut().map(|l| &mut *l.session).collect();
                self.encode_flush_sessions_batched(&enc, &ws, &mut sessions_refs)?;
                self.encode_preview_trunk(
                    &enc,
                    &mut ws,
                    &mut sessions_refs,
                    width,
                    &valid_masks,
                    spec,
                )?;
            }

            // Compute final norm & lm_head only on rows `1..width` of each lane (skipping row 0).
            let h = self.config.hidden_size;
            let draft_total_rows = num_lanes * draft_len;
            for l in 0..num_lanes {
                encode_gdn_copy_f32_offsets(
                    &enc,
                    &ws.hidden,
                    (l * width + 1) * h * size_of::<f32>(),
                    &ws.final_norm_in,
                    (l * draft_len) * h * size_of::<f32>(),
                    draft_len * h,
                )?;
            }
            let lm_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.final_norm_in,
                &self.final_norm_1c,
                &ws.final_norm_out,
                draft_total_rows,
                h,
                self.lm_head_accepts_skinny(draft_total_rows),
            )?;
            self.encode_linear_op_cached(
                &enc,
                &ws,
                &ws.final_norm_out,
                &self.lm_head,
                &ws.logits_buf,
                draft_total_rows,
                &lm_act,
            )?;

            let all_greedy = lanes
                .iter()
                .all(|l| matches!(l.sampling, CloverVerifySampling::Greedy));
            if all_greedy {
                // Fast GPU-resident draft extraction across 1..=MAX_BATCH_LANES (zero full-logit readback!).
                for lane in lanes.iter_mut() {
                    lane.session.sync_counts_buf(lane.penalty)?;
                }
                let lane_logits_bytes = draft_len * vocab * size_of::<f32>();
                for (l, lane) in lanes.iter().enumerate() {
                    let (stop_bias, think_bias) =
                        build_draft_row_biases(lane.penalty, lane.pending_token, draft_len);
                    let counts_buf = lane.session.counts_buf_if_active(lane.penalty);
                    let pen_cfg = build_response_penalty_config(
                        lane.penalty,
                        vocab,
                        draft_len,
                        &stop_bias,
                        &think_bias,
                        Some(mask_id),
                    );
                    let logits_l = ws
                        .logits_buf
                        .byte_slice(l * lane_logits_bytes, lane_logits_bytes)?;
                    let partial_l = ws
                        .verify_partial
                        .byte_slice(l * ws.verify_partial_stride, ws.verify_partial_stride)?;
                    let best_l = ws
                        .verify_best
                        .byte_slice(l * ws.verify_best_stride, ws.verify_best_stride)?;
                    let summary_l = ws
                        .verify_summary
                        .byte_slice(l * ws.verify_summary_stride, ws.verify_summary_stride)?;
                    let row_stats_l = ws
                        .verify_row_stats
                        .byte_slice(l * ws.verify_row_stats_stride, ws.verify_row_stats_stride)?;
                    encode_sample_verify_entropy(
                        &enc,
                        &VerifyEntropyLaunch {
                            config: pen_cfg,
                            mode: VerifyAcceptMode::Exact,
                            entropy_ratio: spec.entropy_ratio,
                            entropy_delta: spec.entropy_delta,
                            draft_tokens: &[],
                            logits: &logits_l,
                            counts: counts_buf,
                            partial_scratch: &partial_l,
                            best_tokens_out: &best_l,
                            summary_out: &summary_l,
                            row_stats_out: &row_stats_l,
                        },
                    )?;
                }
                self.drain_pending_prefetch_before_finish()?;
                stream_guard.disarm();
                drop(stream_guard);
                self.finish_streamed_encoder(enc)?;
                for lane in lanes.iter_mut() {
                    lane.session.pending_commit_count = 0;
                }
                let all_best = read_u32_prefix(&ws.verify_best, num_lanes * MAX_SPEC_WIDTH);
                for l in 0..num_lanes {
                    let start = l * MAX_SPEC_WIDTH;
                    per_lane_drafts.push(all_best[start..start + draft_len].to_vec());
                    per_lane_draft_probs.push(None);
                }
            } else {
                self.drain_pending_prefetch_before_finish()?;
                stream_guard.disarm();
                drop(stream_guard);
                self.finish_streamed_encoder(enc)?;
                for lane in lanes.iter_mut() {
                    lane.session.pending_commit_count = 0;
                }
                let all_logits = read_f32_prefix(&ws.logits_buf, draft_total_rows * vocab)?;
                let mut row_scratch = vec![0.0f32; vocab];
                for (l, lane) in lanes.iter().enumerate() {
                    let vis_close = lane
                        .penalty
                        .params()
                        .dllm_think_end_token_id
                        .is_some_and(|id| id == lane.pending_token);
                    let mut drafts = Vec::with_capacity(draft_len);
                    let mut probs_opt = match (lane.sampling, spec.accept_mode) {
                        (CloverVerifySampling::Stochastic { .. }, VerifyAcceptMode::Exact) => {
                            Some(Vec::with_capacity(draft_len))
                        }
                        _ => None,
                    };
                    let mut rng = match lane.sampling {
                        CloverVerifySampling::Greedy => SplitMix64::new(0),
                        CloverVerifySampling::Stochastic { rng_seed, .. } => {
                            SplitMix64::new(rng_seed ^ 0x9E37_79B9_7F4A_7C15)
                        }
                    };
                    for r in 0..draft_len {
                        let base = (l * draft_len + r) * vocab;
                        row_scratch.copy_from_slice(&all_logits[base..base + vocab]);
                        lane.penalty.apply_to_row(&mut row_scratch, r, vis_close)?;
                        row_scratch[mask_id as usize] = f32::NEG_INFINITY;
                        match lane.sampling {
                            CloverVerifySampling::Greedy => {
                                drafts.push(
                                    CloverPenaltyState::greedy_argmax(&row_scratch).unwrap_or(0),
                                );
                            }
                            CloverVerifySampling::Stochastic {
                                temperature,
                                top_k,
                                top_p,
                                ..
                            } => {
                                let dist =
                                    filtered_softmax(&row_scratch, temperature, top_k, top_p);
                                let tok = sample_categorical(&dist, rng.next_f32());
                                drafts.push(tok);
                                if let Some(ref mut ps) = probs_opt {
                                    ps.push(dist);
                                }
                            }
                        }
                    }
                    per_lane_drafts.push(drafts);
                    per_lane_draft_probs.push(probs_opt);
                }
            }
        }

        // ---- Phase 2: Batched Causal Verify + Clean Rollback/Commit ----
        let mut verify_seqs: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
        for (l, lane) in lanes.iter().enumerate() {
            let mut seq = Vec::with_capacity(width);
            seq.push(lane.pending_token);
            seq.extend_from_slice(&per_lane_drafts[l]);
            verify_seqs.push(seq);
        }

        self.verify_batch_inner(lanes, &verify_seqs, &per_lane_draft_probs, spec)
    }

    /// Run causal verification + clean rollback/commit against an explicit
    /// `verify_tokens = [pending_token, d_0, ..., d_{draft_len - 1}]` slice.
    ///
    /// Useful for deterministic rollback / state-leak negative-control testing.
    pub fn forward_verify_explicit(
        &self,
        session: &mut CloverSession,
        verify_tokens: &[u32],
        penalty: &mut CloverPenaltyState,
        spec: &CloverSpecConfig,
        sampling: &CloverVerifySampling,
    ) -> Result<CloverVerifyOutcome, CloverModelError> {
        spec.validate(&self.config)?;
        if verify_tokens.is_empty() || verify_tokens.len() > MAX_SPEC_WIDTH {
            return Err(CloverModelError::InvalidShape {
                context: "forward_verify_explicit",
                detail: format!(
                    "verify_tokens len ({}) must be in 1..={MAX_SPEC_WIDTH}",
                    verify_tokens.len()
                ),
            });
        }
        validate_tokens(verify_tokens, self.config.vocab_size)?;
        session.ensure_staging_allocated()?;
        session.ensure_writable_pages_for(session.committed_len, verify_tokens.len())?;

        let mut lanes = [CloverSpecLane {
            session,
            pending_token: verify_tokens[0],
            penalty,
            sampling: *sampling,
        }];
        let verify_seqs = [verify_tokens.to_vec()];
        let draft_probs = [None];
        let mut outcomes = self.verify_batch_inner(&mut lanes, &verify_seqs, &draft_probs, spec)?;
        Ok(outcomes.remove(0))
    }

    // -----------------------------------------------------------------------
    // Core internal verification & trunk encoders
    // -----------------------------------------------------------------------

    fn verify_batch_inner(
        &self,
        lanes: &mut [CloverSpecLane<'_>],
        verify_seqs: &[Vec<u32>],
        per_lane_draft_probs: &[Option<Vec<Vec<f32>>>],
        spec: &CloverSpecConfig,
    ) -> Result<Vec<CloverVerifyOutcome>, CloverModelError> {
        let num_lanes = lanes.len();
        let vocab = self.config.vocab_size;
        let h = self.config.hidden_size;

        let mut flat_tokens = Vec::new();
        let mut lane_offsets = Vec::with_capacity(num_lanes);
        let mut lane_widths = Vec::with_capacity(num_lanes);
        let mut lane_start_pos = Vec::with_capacity(num_lanes);

        for (l, lane) in lanes.iter_mut().enumerate() {
            let w = verify_seqs[l].len();
            lane_offsets.push(flat_tokens.len());
            lane_widths.push(w);
            lane_start_pos.push(lane.session.committed_len);
            lane.session.ensure_staging_allocated()?;
            lane.session
                .ensure_writable_pages_for(lane.session.committed_len, w)?;
            flat_tokens.extend_from_slice(&verify_seqs[l]);
        }

        let total_rows = flat_tokens.len();
        self.ensure_workspace_capacity(total_rows)?;
        let mut ws = self.workspace.borrow_mut();
        ws.tokens_buf.write_u32(&flat_tokens)?;

        let enc = self.open_forward_encoder()?;
        let mut stream_guard = CloverStreamCleanupGuard::new(self, &enc);

        // Flush any stale pending commits before overwriting `pending_slab` / `staged_*`.
        {
            let mut sessions_refs: Vec<&mut CloverSession> =
                lanes.iter_mut().map(|l| &mut *l.session).collect();
            self.encode_flush_sessions_batched(&enc, &ws, &mut sessions_refs)?;
        }

        encode_embed_gather(
            &enc,
            total_rows,
            vocab,
            h,
            as_embed_weight(&self.embed_tokens),
            &ws.tokens_buf,
            &ws.hidden,
        )?;

        let use_batch_attn = num_lanes > 1 && lane_widths.iter().copied().max().unwrap_or(0) >= 2;
        let batch_attn_meta = if use_batch_attn {
            let mut sessions_refs: Vec<&CloverSession> =
                lanes.iter().map(|l| &*l.session).collect();
            Some(self.populate_tree_batch_descriptors(
                &mut ws,
                &mut sessions_refs,
                &lane_offsets,
                &lane_widths,
                &lane_start_pos,
                false, // causal
            )?)
        } else {
            None
        };

        for layer in &self.layers {
            let attn_skinny = match &layer.attn {
                GpuLayerAttnWeights::Linear { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, total_rows)
                }
                GpuLayerAttnWeights::Full { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, total_rows)
                }
            };
            let attn_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.hidden,
                &layer.input_layernorm_1c,
                &ws.norm_x,
                total_rows,
                h,
                attn_skinny,
            )?;
            match &layer.attn {
                GpuLayerAttnWeights::Linear { delta_idx, weights } => {
                    self.encode_linear_attn_verify_lanes(
                        &enc,
                        &ws,
                        *delta_idx,
                        weights,
                        total_rows,
                        lanes,
                        &lane_offsets,
                        &lane_widths,
                        &attn_act,
                    )?;
                }
                GpuLayerAttnWeights::Full { attn_idx, weights } => {
                    let sessions_refs: Vec<&CloverSession> =
                        lanes.iter().map(|l| &*l.session).collect();
                    self.encode_full_attn_tree_lanes(
                        &enc,
                        &ws,
                        *attn_idx,
                        weights,
                        total_rows,
                        &sessions_refs,
                        &lane_offsets,
                        &lane_widths,
                        &lane_start_pos,
                        false,
                        batch_attn_meta.as_ref(),
                        &attn_act,
                    )?;
                }
            }
            encode_add(&enc, &ws.hidden, &ws.proj_out, &ws.hidden, total_rows * h)?;
            let moe_act = self.encode_trunk_norm_and_cache(
                &enc,
                &ws,
                &ws.hidden,
                &layer.post_attention_layernorm_1c,
                &ws.norm_x,
                total_rows,
                h,
                layer.moe.has_skinny_f16_sibling(&self.device, total_rows),
            )?;
            // NEVER apply coreset on causal verify; use `spec.verify_top_k`.
            let wrote_residual = self.encode_moe_block(
                &enc,
                &mut ws,
                &layer.moe,
                total_rows,
                None,
                spec.verify_top_k,
                StepPhase::DecodeOrVerify,
                &moe_act,
            )?;
            if !wrote_residual {
                encode_add(&enc, &ws.hidden, &ws.moe_out, &ws.hidden, total_rows * h)?;
            }
        }

        let lm_act = self.encode_trunk_norm_and_cache(
            &enc,
            &ws,
            &ws.hidden,
            &self.final_norm_1c,
            &ws.final_norm_out,
            total_rows,
            h,
            self.lm_head_accepts_skinny(total_rows),
        )?;
        self.encode_linear_op_cached(
            &enc,
            &ws,
            &ws.final_norm_out,
            &self.lm_head,
            &ws.logits_buf,
            total_rows,
            &lm_act,
        )?;

        // GPU-resident multi-lane verify (`1..=MAX_BATCH_LANES`):
        // - All Entropy lanes (Greedy, Stochastic, or mixed): zero logit readback for Greedy rows,
        //   single bonus-row readback after GPU response penalties for Stochastic rows.
        // - Exact Greedy without count-dependent penalties: zero logit readback.
        let all_greedy = lanes
            .iter()
            .all(|l| matches!(l.sampling, CloverVerifySampling::Greedy));
        let gpu_entropy_verify = spec.accept_mode == VerifyAcceptMode::Entropy;
        let gpu_exact_greedy_verify = spec.accept_mode == VerifyAcceptMode::Exact
            && all_greedy
            && lanes
                .iter()
                .all(|l| !has_count_dependent_penalties(l.penalty));

        if gpu_entropy_verify || gpu_exact_greedy_verify {
            for lane in lanes.iter_mut() {
                lane.session.sync_counts_buf(lane.penalty)?;
            }
            for (l, lane) in lanes.iter().enumerate() {
                let width = lane_widths[l];
                let drafts = &verify_seqs[l][1..];
                let (stop_bias, think_bias) = build_verify_row_biases(lane.penalty, drafts, width);
                let counts_buf = lane.session.counts_buf_if_active(lane.penalty);
                let pen_cfg = build_response_penalty_config(
                    lane.penalty,
                    vocab,
                    width,
                    &stop_bias,
                    &think_bias,
                    None,
                );
                let lane_logits = ws.logits_buf.byte_slice(
                    lane_offsets[l] * vocab * size_of::<f32>(),
                    width * vocab * size_of::<f32>(),
                )?;
                let partial_l = ws
                    .verify_partial
                    .byte_slice(l * ws.verify_partial_stride, ws.verify_partial_stride)?;
                let best_l = ws
                    .verify_best
                    .byte_slice(l * ws.verify_best_stride, ws.verify_best_stride)?;
                let summary_l = ws
                    .verify_summary
                    .byte_slice(l * ws.verify_summary_stride, ws.verify_summary_stride)?;
                let row_stats_l = ws
                    .verify_row_stats
                    .byte_slice(l * ws.verify_row_stats_stride, ws.verify_row_stats_stride)?;
                encode_sample_verify_entropy(
                    &enc,
                    &VerifyEntropyLaunch {
                        config: pen_cfg,
                        mode: spec.accept_mode,
                        entropy_ratio: spec.entropy_ratio,
                        entropy_delta: spec.entropy_delta,
                        draft_tokens: drafts,
                        logits: &lane_logits,
                        counts: counts_buf,
                        partial_scratch: &partial_l,
                        best_tokens_out: &best_l,
                        summary_out: &summary_l,
                        row_stats_out: &row_stats_l,
                    },
                )?;
            }
            for (l, lane) in lanes.iter().enumerate() {
                if matches!(lane.sampling, CloverVerifySampling::Stochastic { .. }) {
                    let width = lane_widths[l];
                    let drafts = &verify_seqs[l][1..];
                    let (stop_bias, think_bias) =
                        build_verify_row_biases(lane.penalty, drafts, width);
                    let counts_buf = lane.session.counts_buf_if_active(lane.penalty);
                    let pen_cfg = build_response_penalty_config(
                        lane.penalty,
                        vocab,
                        width,
                        &stop_bias,
                        &think_bias,
                        None,
                    );
                    let lane_logits = ws.logits_buf.byte_slice(
                        lane_offsets[l] * vocab * size_of::<f32>(),
                        width * vocab * size_of::<f32>(),
                    )?;
                    encode_sample_response_penalties(
                        &enc,
                        &ResponsePenaltyLaunch {
                            config: pen_cfg,
                            in_logits: &lane_logits,
                            counts: counts_buf,
                            out_logits: &lane_logits,
                        },
                    )?;
                }
            }
            self.drain_pending_prefetch_before_finish()?;
            stream_guard.disarm();
            drop(stream_guard);
            self.finish_streamed_encoder(enc)?;
            for lane in lanes.iter_mut() {
                lane.session.pending_commit_count = 0;
            }

            let all_summaries = read_u32_prefix(&ws.verify_summary, num_lanes * 4);
            let all_row_stats =
                read_f32x4_prefix(&ws.verify_row_stats, num_lanes * MAX_SPEC_WIDTH)?;
            let mut outcomes = Vec::with_capacity(num_lanes);
            for (l, lane) in lanes.iter_mut().enumerate() {
                let width = lane_widths[l];
                let drafts = &verify_seqs[l][1..];
                let accepted_count = (all_summaries[l * 4] as usize).min(drafts.len());
                let raw_pass_mask = all_summaries[l * 4 + 2];
                let next_token = match lane.sampling {
                    CloverVerifySampling::Greedy => all_summaries[l * 4 + 1],
                    CloverVerifySampling::Stochastic {
                        temperature,
                        top_k,
                        top_p,
                        rng_seed,
                    } => {
                        let row_bytes_off =
                            (lane_offsets[l] + accepted_count) * vocab * size_of::<f32>();
                        let pen_row = read_f32_slice(&ws.logits_buf, row_bytes_off, vocab)?;
                        let dist = filtered_softmax(&pen_row, temperature, top_k, top_p);
                        let mut rng = SplitMix64::new(rng_seed);
                        sample_categorical(&dist, rng.next_f32())
                    }
                };
                let stats_start = l * MAX_SPEC_WIDTH;
                let row_stats = all_row_stats[stats_start..stats_start + width].to_vec();
                let outcome = commit_verify_lane(
                    lane.session,
                    lane.penalty,
                    drafts,
                    accepted_count,
                    next_token,
                    raw_pass_mask,
                    row_stats,
                )?;
                outcomes.push(outcome);
            }
            return Ok(outcomes);
        }

        // Exact mode with sequential count penalties OR Exact stochastic rejection sampling.
        self.drain_pending_prefetch_before_finish()?;
        stream_guard.disarm();
        drop(stream_guard);
        self.finish_streamed_encoder(enc)?;
        for lane in lanes.iter_mut() {
            lane.session.pending_commit_count = 0;
        }
        let all_logits = read_f32_prefix(&ws.logits_buf, total_rows * vocab)?;

        let mut outcomes = Vec::with_capacity(num_lanes);
        for (l, lane) in lanes.iter_mut().enumerate() {
            let offset = lane_offsets[l];
            let width = lane_widths[l];
            let drafts = &verify_seqs[l][1..];
            let lane_logits = &all_logits[offset * vocab..(offset + width) * vocab];

            let (accepted_count, next_token, raw_pass_mask, row_stats) = evaluate_verify_lane_host(
                lane_logits,
                vocab,
                width,
                drafts,
                lane.penalty,
                spec,
                lane.sampling,
                per_lane_draft_probs[l].as_deref(),
            )?;

            let outcome = commit_verify_lane(
                lane.session,
                lane.penalty,
                drafts,
                accepted_count,
                next_token,
                raw_pass_mask,
                row_stats,
            )?;
            outcomes.push(outcome);
        }
        Ok(outcomes)
    }

    fn encode_preview_trunk<'a>(
        &'a self,
        enc: &Encoder<'a>,
        ws: &mut CloverWorkspace,
        sessions: &mut [&mut CloverSession],
        block_len: usize,
        valid_masks: &[u32],
        spec: &CloverSpecConfig,
    ) -> Result<(), CloverModelError> {
        let num_lanes = sessions.len();
        let total_rows = num_lanes * block_len;
        let h = self.config.hidden_size;
        let top_k = self.config.num_experts_per_tok;

        encode_embed_gather(
            enc,
            total_rows,
            self.config.vocab_size,
            h,
            as_embed_weight(&self.embed_tokens),
            &ws.tokens_buf,
            &ws.hidden,
        )?;

        let lane_offsets: Vec<usize> = (0..num_lanes).map(|l| l * block_len).collect();
        let lane_widths = vec![block_len; num_lanes];
        let lane_start_pos: Vec<usize> = sessions.iter().map(|s| s.committed_len).collect();

        let use_batch_attn = num_lanes > 1 && (2..=MULTIROW_MAX_Q_LEN).contains(&block_len);
        let batch_attn_meta = if use_batch_attn {
            let mut s_refs: Vec<&CloverSession> = sessions.iter().map(|s| &**s).collect();
            Some(self.populate_tree_batch_descriptors(
                ws,
                &mut s_refs,
                &lane_offsets,
                &lane_widths,
                &lane_start_pos,
                true, // bidirectional preview
            )?)
        } else {
            None
        };

        let coreset_cfg = if spec.coreset_enabled {
            Some((valid_masks, block_len, spec.coreset_top_p))
        } else {
            None
        };

        for layer in &self.layers {
            let attn_skinny = match &layer.attn {
                GpuLayerAttnWeights::Linear { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, total_rows)
                }
                GpuLayerAttnWeights::Full { weights, .. } => {
                    weights.has_skinny_f16_sibling(&self.device, total_rows)
                }
            };
            let attn_act = self.encode_trunk_norm_and_cache(
                enc,
                ws,
                &ws.hidden,
                &layer.input_layernorm_1c,
                &ws.norm_x,
                total_rows,
                h,
                attn_skinny,
            )?;
            match &layer.attn {
                GpuLayerAttnWeights::Linear { delta_idx, weights } => {
                    self.encode_linear_attn_preview(
                        enc,
                        ws,
                        *delta_idx,
                        weights,
                        sessions,
                        block_len,
                        valid_masks,
                        &attn_act,
                    )?;
                }
                GpuLayerAttnWeights::Full { attn_idx, weights } => {
                    let s_refs: Vec<&CloverSession> = sessions.iter().map(|s| &**s).collect();
                    self.encode_full_attn_tree_lanes(
                        enc,
                        ws,
                        *attn_idx,
                        weights,
                        total_rows,
                        &s_refs,
                        &lane_offsets,
                        &lane_widths,
                        &lane_start_pos,
                        true,
                        batch_attn_meta.as_ref(),
                        &attn_act,
                    )?;
                }
            }
            encode_add(enc, &ws.hidden, &ws.proj_out, &ws.hidden, total_rows * h)?;
            let moe_act = self.encode_trunk_norm_and_cache(
                enc,
                ws,
                &ws.hidden,
                &layer.post_attention_layernorm_1c,
                &ws.norm_x,
                total_rows,
                h,
                layer.moe.has_skinny_f16_sibling(&self.device, total_rows),
            )?;
            let wrote_residual = self.encode_moe_block(
                enc,
                ws,
                &layer.moe,
                total_rows,
                coreset_cfg,
                top_k,
                StepPhase::DecodeOrVerify,
                &moe_act,
            )?;
            if !wrote_residual {
                encode_add(enc, &ws.hidden, &ws.moe_out, &ws.hidden, total_rows * h)?;
            }
        }
        Ok(())
    }

    fn supports_gdn_batched8_deferred(&self) -> bool {
        let conv_dim = self.config.gdn_conv_dim();
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        kd == 128
            && vd.is_multiple_of(32)
            && conv_dim.is_multiple_of(4)
            && kh > 0
            && vh.is_multiple_of(kh)
    }

    fn encode_flush_pending_commit(
        &self,
        enc: &Encoder<'_>,
        session: &mut CloverSession,
    ) -> Result<(), CloverModelError> {
        if session.pending_commit_count == 0 {
            return Ok(());
        }
        let ws = self.workspace.borrow();
        let mut sessions = [session];
        self.encode_flush_sessions_batched(enc, &ws, &mut sessions)
    }

    fn encode_flush_sessions_batched(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        sessions: &mut [&mut CloverSession],
    ) -> Result<(), CloverModelError> {
        let dirty_indices: Vec<usize> = sessions
            .iter()
            .enumerate()
            .filter(|(_, s)| s.pending_commit_count > 0)
            .map(|(i, _)| i)
            .collect();
        if dirty_indices.is_empty() {
            return Ok(());
        }
        if !self.supports_gdn_batched8_deferred() {
            for idx in dirty_indices {
                self.encode_flush_pending_commit_with_ws(enc, ws, sessions[idx])?;
            }
            return Ok(());
        }

        let conv_dim = self.config.gdn_conv_dim();
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;

        for chunk in dirty_indices.chunks(MAX_GDN_BATCHED_DECODE_LANES) {
            for layer in &self.layers {
                let GpuLayerAttnWeights::Linear { delta_idx, weights } = &layer.attn else {
                    continue;
                };
                let mut gdn_lanes = Vec::with_capacity(chunk.len());
                for &idx in chunk {
                    let sess = &*sessions[idx];
                    let gdn_st = &sess.gdn[*delta_idx];
                    let slab = gdn_st.pending_slab.as_ref().ok_or_else(|| {
                        CloverModelError::InvalidState(
                            "pending_commit_count > 0 without allocated GDN pending_slab"
                                .to_owned(),
                        )
                    })?;
                    gdn_lanes.push(GdnDeferredLaneArg {
                        row_offset: 0,
                        tokens: 0,
                        pending_tokens: sess.pending_commit_count,
                        cap_rows: MAX_SPEC_WIDTH,
                        cur_slot: sess.gdn_pending_slot,
                        conv_state: &gdn_st.conv_state,
                        recurrent_state: &gdn_st.ssm_state,
                        pending_slab: slab,
                    });
                }
                encode_gdn_deferred_prep_f32_batched8(
                    enc,
                    &gdn_lanes,
                    0,
                    conv_dim,
                    vh,
                    kh,
                    kd,
                    &ws.qkv_raw,
                    &ws.gate_a,
                    &ws.gate_b,
                    &weights.conv1d_weight_bf16,
                    &weights.a_log,
                    &weights.dt_bias,
                )?;
                encode_gdn_step_deferred_batched8(enc, &gdn_lanes, 0, vh, vd, kd, kh, &ws.gdn_y)?;
            }
        }
        Ok(())
    }

    fn encode_flush_pending_commit_with_ws(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        session: &mut CloverSession,
    ) -> Result<(), CloverModelError> {
        let pending = session.pending_commit_count;
        if pending == 0 {
            return Ok(());
        }
        let conv_dim = self.config.gdn_conv_dim();
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let key_total = kh * kd;

        for layer in &self.layers {
            let GpuLayerAttnWeights::Linear { delta_idx, weights } = &layer.attn else {
                continue;
            };
            let gdn_st = &session.gdn[*delta_idx];
            let staging = gdn_st.staging.as_ref().ok_or_else(|| {
                CloverModelError::InvalidState(
                    "pending_commit_count > 0 without allocated GDN staging buffers".to_owned(),
                )
            })?;
            encode_conv1d_silu_tree_deferred(
                enc,
                pending,
                0,
                conv_dim,
                &staging.staged_raw_qkv,
                &staging.staged_raw_qkv,
                &weights.conv1d_weight_bf16,
                &ws.chain_conv_idx,
                &staging.staged_norm_conv_qkv,
                &gdn_st.conv_state,
            )?;
            let shape = GdnTreeDeferredShape::new(pending, 0, vh, vd, kd, kh, key_total)?;
            encode_gdn_step_tree_deferred(
                enc,
                shape,
                &staging.staged_norm_conv_qkv,
                &staging.staged_g,
                &staging.staged_beta,
                &staging.staged_norm_conv_qkv,
                &staging.staged_g,
                &staging.staged_beta,
                &ws.chain_parent,
                &gdn_st.ssm_state,
                &ws.gdn_y,
            )?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Linear Attention (BD-GDN & Causal GDN) encoders
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_qkvz_proj(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        w: &GpuLinearAttnWeights,
        rows: usize,
        cached_act: &CachedNormAct,
    ) -> Result<(Buffer, Buffer), CloverModelError> {
        let conv_dim = self.config.gdn_conv_dim();
        let val_total = self.config.gdn_value_dim();
        if rows == 1 {
            if let Some(qkvz) = &w.in_proj_qkvz {
                if (conv_dim * size_of::<f32>()).is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                    && ws.gdn_qkvz_buf.len() >= (conv_dim + val_total) * size_of::<f32>()
                {
                    self.encode_affine_op(enc, ws, &ws.norm_x, qkvz, &ws.gdn_qkvz_buf, 1)?;
                    let qkv_v = ws.gdn_qkvz_buf.byte_slice(0, conv_dim * size_of::<f32>())?;
                    let z_v = ws
                        .gdn_qkvz_buf
                        .byte_slice(conv_dim * size_of::<f32>(), val_total * size_of::<f32>())?;
                    return Ok((qkv_v, z_v));
                }
            }
        }
        self.encode_trunk_linear(
            enc,
            ws,
            &ws.norm_x,
            &w.in_proj_qkv,
            &ws.qkv_raw,
            rows,
            cached_act,
        )?;
        self.encode_trunk_linear(
            enc,
            ws,
            &ws.norm_x,
            &w.in_proj_z,
            &ws.z_buf,
            rows,
            cached_act,
        )?;
        Ok((ws.qkv_raw.clone(), ws.z_buf.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_norm_gate_and_out_proj(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        w: &GpuLinearAttnWeights,
        z_buf: &Buffer,
        rows: usize,
    ) -> Result<(), CloverModelError> {
        let vh = self.config.linear_num_value_heads;
        let vd = self.config.linear_value_head_dim;
        let val_total = vh * vd;
        let eps = self.config.rms_norm_eps;
        let padded_rows = q4_tensor_padded_rows(rows);

        if self.activation_format != ActivationFormat::Fp32
            && rows >= 2
            && enc.supports_tensor_matmul()
            && val_total.is_multiple_of(QUANT_GROUP_64)
            && self
                .device
                .max_threads_per_threadgroup(GDN_NORM_GATE_TO_F16_KERNEL)
                .is_some()
            && ws.norm_f16.len() >= padded_rows * val_total * size_of::<u16>()
            && self.trunk_accepts_raw_f16(enc, &w.out_proj, rows, padded_rows)
        {
            encode_gdn_norm_gate_to_f16(
                enc,
                &ws.gdn_y,
                z_buf,
                &w.norm_weight_1c,
                &ws.norm_f16,
                rows,
                vh,
                vd,
                padded_rows,
                eps,
            )?;
            let raw = RawF16Act::new(ws.norm_f16.clone(), rows, padded_rows, val_total)?;
            return self.encode_trunk_linear(
                enc,
                ws,
                &ws.gdn_gated,
                &w.out_proj,
                &ws.proj_out,
                rows,
                &CachedNormAct::RawF16(raw),
            );
        }

        encode_gdn_norm_gate(
            enc,
            &ws.gdn_y,
            z_buf,
            &w.norm_weight_1c,
            &ws.gdn_gated,
            rows,
            vh,
            vd,
            eps,
        )?;
        self.encode_trunk_linear(
            enc,
            ws,
            &ws.gdn_gated,
            &w.out_proj,
            &ws.proj_out,
            rows,
            &CachedNormAct::F32Only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_attn_causal_lanes(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        delta_idx: usize,
        w: &GpuLinearAttnWeights,
        total_rows: usize,
        lanes: &[CloverPrefillLane<'_>],
        lane_offsets: &[usize],
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let key_total = kh * kd;
        let val_total = vh * vd;
        let conv_dim = self.config.gdn_conv_dim();

        let (qkv_buf, z_buf) = self.encode_gdn_qkvz_proj(enc, ws, w, total_rows, cached_act)?;
        let (a_buf, b_buf) = self.encode_gdn_ab_proj(enc, ws, w, total_rows)?;

        encode_gdn_gates(
            enc,
            &a_buf,
            &b_buf,
            &w.a_log,
            &w.dt_bias,
            &ws.g_buf,
            &ws.beta_buf,
            total_rows,
            vh,
        )?;

        for (l, lane) in lanes.iter().enumerate() {
            let rows = lane.tokens.len();
            let row_off = lane_offsets[l];
            let conv_off = row_off * conv_dim * size_of::<f32>();
            let gdn_st = &lane.session.gdn[delta_idx];
            encode_conv1d_silu(
                enc,
                &qkv_buf,
                conv_off,
                &w.conv1d_weight_bf16,
                &ws.conv_out,
                conv_off,
                &gdn_st.conv_state,
                rows,
                conv_dim,
            )?;
        }

        encode_normalize_qk_buf(enc, &ws.conv_out, total_rows, kh, kd, conv_dim, key_total)?;

        for (l, lane) in lanes.iter().enumerate() {
            let rows = lane.tokens.len();
            let row_off = lane_offsets[l];
            let gdn_st = &lane.session.gdn[delta_idx];
            let conv_view = self.device.buffer_view(
                &ws.conv_out,
                row_off * conv_dim * size_of::<f32>(),
                rows * conv_dim * size_of::<f32>(),
            )?;
            let g_view = self.device.buffer_view(
                &ws.g_buf,
                row_off * vh * size_of::<f32>(),
                rows * vh * size_of::<f32>(),
            )?;
            let beta_view = self.device.buffer_view(
                &ws.beta_buf,
                row_off * vh * size_of::<f32>(),
                rows * vh * size_of::<f32>(),
            )?;
            let out_view = self.device.buffer_view(
                &ws.gdn_y,
                row_off * val_total * size_of::<f32>(),
                rows * val_total * size_of::<f32>(),
            )?;
            let shape = GdnStepShape::new(rows, vh, vd, kd, kh, key_total)?;
            if rows >= 64
                && self.activation_format != ActivationFormat::Fp32
                && enc.supports_w4a8_mxu()
                && supports_gdn_wy_tensor_prefill(shape)
                && self
                    .device
                    .max_threads_per_threadgroup(GDN_WY_PREP_TENSOR_C64_KERNEL)
                    .is_some()
                && self
                    .device
                    .max_threads_per_threadgroup(GDN_WY_SCAN_TENSOR_C64_KERNEL)
                    .is_some()
            {
                encode_gdn_wy_tensor_prefill_ext(
                    enc,
                    shape,
                    &conv_view,
                    &g_view,
                    &beta_view,
                    &gdn_st.ssm_state,
                    &out_view,
                    false,
                    &ws.gdn_wy_ws,
                )?;
            } else if rows >= 2 && kd == 128 && vd == 128 && rows <= GDN_SCAN_PREFILL_MAX_ROWS {
                encode_gdn_scan_prefill_f32_d128(
                    enc,
                    shape,
                    &conv_view,
                    &g_view,
                    &beta_view,
                    &gdn_st.ssm_state,
                    &out_view,
                    None,
                )?;
            } else if shape.wy_serves() {
                encode_gdn_wy_prefill(
                    enc,
                    shape,
                    &conv_view,
                    &g_view,
                    &beta_view,
                    &gdn_st.ssm_state,
                    &out_view,
                    &ws.gdn_wy_ws,
                )?;
            } else {
                encode_gdn_step(
                    enc,
                    shape,
                    &conv_view,
                    &g_view,
                    &beta_view,
                    &gdn_st.ssm_state,
                    &out_view,
                )?;
            }
        }

        self.encode_gdn_norm_gate_and_out_proj(enc, ws, w, &z_buf, total_rows)
    }

    fn encode_linear_attn_ar_batch(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        delta_idx: usize,
        w: &GpuLinearAttnWeights,
        lanes: &[CloverArLane<'_>],
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let num_lanes = lanes.len();
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let key_total = kh * kd;
        let val_total = vh * vd;
        let conv_dim = self.config.gdn_conv_dim();

        let (qkv_buf, z_buf) = self.encode_gdn_qkvz_proj(enc, ws, w, num_lanes, cached_act)?;
        let (a_buf, b_buf) = self.encode_gdn_ab_proj(enc, ws, w, num_lanes)?;

        if num_lanes == 1 && kd == 128 && conv_dim.is_multiple_of(4) {
            let prep_shape = GdnDecodePrepShape::new(conv_dim, vh, kh, kd, GDN_QK_NORM_EPS)?;
            let gdn_st = &lanes[0].session.gdn[delta_idx];
            encode_gdn_decode_prep_f32(
                enc,
                prep_shape,
                &qkv_buf,
                &a_buf,
                &b_buf,
                &w.conv1d_weight_bf16,
                &w.a_log,
                &w.dt_bias,
                &ws.conv_out,
                &gdn_st.conv_state,
                &ws.g_buf,
                &ws.beta_buf,
            )?;
        } else {
            encode_gdn_gates(
                enc,
                &a_buf,
                &b_buf,
                &w.a_log,
                &w.dt_bias,
                &ws.g_buf,
                &ws.beta_buf,
                num_lanes,
                vh,
            )?;

            for (l, lane) in lanes.iter().enumerate() {
                let conv_off = l * conv_dim * size_of::<f32>();
                let gdn_st = &lane.session.gdn[delta_idx];
                encode_conv1d_silu(
                    enc,
                    &qkv_buf,
                    conv_off,
                    &w.conv1d_weight_bf16,
                    &ws.conv_out,
                    conv_off,
                    &gdn_st.conv_state,
                    1,
                    conv_dim,
                )?;
            }

            encode_normalize_qk_buf(enc, &ws.conv_out, num_lanes, kh, kd, conv_dim, key_total)?;
        }

        let shape = GdnStepShape::new(1, vh, vd, kd, kh, key_total)?;
        if kd == 128 && vd == 128 {
            let row_indices: Vec<usize> = (0..num_lanes).collect();
            let states: Vec<&Buffer> = lanes
                .iter()
                .map(|l| &l.session.gdn[delta_idx].ssm_state)
                .collect();
            encode_gdn_step_batched8_r1_f32(
                enc,
                shape,
                &row_indices,
                num_lanes,
                &ws.conv_out,
                &ws.g_buf,
                &ws.beta_buf,
                &states,
                &ws.gdn_y,
            )?;
        } else {
            for (l, lane) in lanes.iter().enumerate() {
                let gdn_st = &lane.session.gdn[delta_idx];
                let conv_view = self.device.buffer_view(
                    &ws.conv_out,
                    l * conv_dim * size_of::<f32>(),
                    conv_dim * size_of::<f32>(),
                )?;
                let g_view = self.device.buffer_view(
                    &ws.g_buf,
                    l * vh * size_of::<f32>(),
                    vh * size_of::<f32>(),
                )?;
                let beta_view = self.device.buffer_view(
                    &ws.beta_buf,
                    l * vh * size_of::<f32>(),
                    vh * size_of::<f32>(),
                )?;
                let out_view = self.device.buffer_view(
                    &ws.gdn_y,
                    l * val_total * size_of::<f32>(),
                    val_total * size_of::<f32>(),
                )?;
                encode_gdn_step(
                    enc,
                    shape,
                    &conv_view,
                    &g_view,
                    &beta_view,
                    &gdn_st.ssm_state,
                    &out_view,
                )?;
            }
        }

        self.encode_gdn_norm_gate_and_out_proj(enc, ws, w, &z_buf, num_lanes)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_attn_preview(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        delta_idx: usize,
        w: &GpuLinearAttnWeights,
        sessions: &[&mut CloverSession],
        block_len: usize,
        valid_masks: &[u32],
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let num_lanes = sessions.len();
        let total_rows = num_lanes * block_len;
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let conv_dim = self.config.gdn_conv_dim();

        // Preview runs ONLY `in_proj_qkv` and `in_proj_z` (skips `in_proj_a`, `in_proj_b`,
        // `gdn_gates`, and `normalize_qk` completely!).
        let (qkv_buf, z_buf) = self.encode_gdn_qkvz_proj(enc, ws, w, total_rows, cached_act)?;

        let conv_launch = BdGdnConv1dLaunch {
            channels: conv_dim,
            block_len,
            lane_valid_masks: valid_masks,
            left_weight_dtype: BdGdnWeightDtype::Bf16,
            right_weight_dtype: BdGdnWeightDtype::F32,
            x: &qkv_buf,
            conv_state: if num_lanes == 1 {
                Some(&sessions[0].gdn[delta_idx].conv_state)
            } else {
                None
            },
            conv_weight: &w.conv1d_weight_bf16,
            conv_right_weight: &w.conv_right_weight_f32,
            out: &ws.conv_out,
        };
        if num_lanes == 1 {
            encode_bd_gdn_conv1d_silu(enc, &conv_launch)?;
        } else {
            let conv_states: Vec<&Buffer> = sessions
                .iter()
                .map(|s| &s.gdn[delta_idx].conv_state)
                .collect();
            encode_bd_gdn_conv1d_silu_batched(enc, &conv_states, &conv_launch)?;
        }

        let lm_launch = BdGdnLocalMemoryLaunch {
            shape: BdGdnLocalMemoryShape {
                key_heads: kh,
                value_heads: vh,
                key_dim: kd,
                value_dim: vd,
                qkv_stride: conv_dim,
                block_len,
                rms_eps: GDN_QK_NORM_EPS,
                reference_block_size: BD_GDN_REFERENCE_BLOCK_SIZE,
            },
            lane_valid_masks: valid_masks,
            qkv: &ws.conv_out,
            state: if num_lanes == 1 {
                Some(&sessions[0].gdn[delta_idx].ssm_state)
            } else {
                None
            },
            logit_scale: &w.bd_softmax_logit_scale,
            history_bias: &w.bd_softmax_history_bias,
            history_c: &w.bd_softmax_history_c,
            out: &ws.gdn_y,
        };
        if num_lanes == 1 {
            encode_bd_gdn_local_memory(enc, &lm_launch)?;
        } else {
            let ssm_states: Vec<&Buffer> = sessions
                .iter()
                .map(|s| &s.gdn[delta_idx].ssm_state)
                .collect();
            encode_bd_gdn_local_memory_batched(enc, &ssm_states, &lm_launch)?;
        }

        self.encode_gdn_norm_gate_and_out_proj(enc, ws, w, &z_buf, total_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_attn_verify_lanes(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        delta_idx: usize,
        w: &GpuLinearAttnWeights,
        total_rows: usize,
        lanes: &[CloverSpecLane<'_>],
        lane_offsets: &[usize],
        lane_widths: &[usize],
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let key_total = kh * kd;
        let val_total = vh * vd;
        let conv_dim = self.config.gdn_conv_dim();

        let (qkv_buf, z_buf) = self.encode_gdn_qkvz_proj(enc, ws, w, total_rows, cached_act)?;
        let (a_buf, b_buf) = self.encode_gdn_ab_proj(enc, ws, w, total_rows)?;

        if self.supports_gdn_batched8_deferred() {
            let mut tree_lanes = Vec::with_capacity(lanes.len());
            for (l, lane) in lanes.iter().enumerate() {
                let gdn_st = &lane.session.gdn[delta_idx];
                let slab = gdn_st.pending_slab.as_ref().ok_or_else(|| {
                    CloverModelError::InvalidState(
                        "GDN pending_slab missing during batched8 verify".to_owned(),
                    )
                })?;
                tree_lanes.push(GdnDeferredTreeLaneArg {
                    lane: GdnDeferredLaneArg {
                        row_offset: lane_offsets[l],
                        tokens: lane_widths[l],
                        pending_tokens: 0,
                        cap_rows: MAX_SPEC_WIDTH,
                        cur_slot: lane.session.gdn_pending_slot,
                        conv_state: &gdn_st.conv_state,
                        recurrent_state: &gdn_st.ssm_state,
                        pending_slab: slab,
                    },
                    conv_idx: None,
                    parents: None,
                });
            }
            encode_gdn_deferred_prep_tree_f32_batched8(
                enc,
                &tree_lanes,
                total_rows,
                conv_dim,
                vh,
                kh,
                kd,
                &qkv_buf,
                &a_buf,
                &b_buf,
                &w.conv1d_weight_bf16,
                &w.a_log,
                &w.dt_bias,
            )?;
            encode_gdn_step_tree_wy_deferred_batched8(
                enc,
                &tree_lanes,
                total_rows,
                vh,
                vd,
                kd,
                kh,
                &ws.gdn_y,
            )?;
        } else {
            encode_gdn_gates(
                enc,
                &a_buf,
                &b_buf,
                &w.a_log,
                &w.dt_bias,
                &ws.g_buf,
                &ws.beta_buf,
                total_rows,
                vh,
            )?;

            for (l, lane) in lanes.iter().enumerate() {
                let width = lane_widths[l];
                let row_off = lane_offsets[l];
                let gdn_st = &lane.session.gdn[delta_idx];
                let staging = gdn_st.staging.as_ref().ok_or_else(|| {
                    CloverModelError::InvalidState(
                        "GDN staging buffer missing during verify".to_owned(),
                    )
                })?;

                // Stage pre-conv QKV, g, and beta for deferred commit on next Draft/flush.
                encode_gdn_copy_f32_offsets(
                    enc,
                    &qkv_buf,
                    row_off * conv_dim * size_of::<f32>(),
                    &staging.staged_raw_qkv,
                    0,
                    width * conv_dim,
                )?;
                encode_gdn_copy_f32_offsets(
                    enc,
                    &ws.g_buf,
                    row_off * vh * size_of::<f32>(),
                    &staging.staged_g,
                    0,
                    width * vh,
                )?;
                encode_gdn_copy_f32_offsets(
                    enc,
                    &ws.beta_buf,
                    row_off * vh * size_of::<f32>(),
                    &staging.staged_beta,
                    0,
                    width * vh,
                )?;

                // Read-only deferred causal conv1d + SiLU (clean `conv_state` untouched!).
                encode_conv1d_silu_tree_deferred(
                    enc,
                    0,
                    width,
                    conv_dim,
                    &staging.staged_raw_qkv,
                    &staging.staged_raw_qkv,
                    &w.conv1d_weight_bf16,
                    &ws.chain_conv_idx,
                    &staging.staged_norm_conv_qkv,
                    &gdn_st.conv_state,
                )?;
                encode_normalize_qk_buf(
                    enc,
                    &staging.staged_norm_conv_qkv,
                    width,
                    kh,
                    kd,
                    conv_dim,
                    key_total,
                )?;

                // Read-only deferred causal GDN recurrence (clean `ssm_state` untouched!).
                let out_view = self.device.buffer_view(
                    &ws.gdn_y,
                    row_off * val_total * size_of::<f32>(),
                    width * val_total * size_of::<f32>(),
                )?;
                let shape = GdnTreeDeferredShape::new(0, width, vh, vd, kd, kh, key_total)?;
                encode_gdn_step_tree_deferred(
                    enc,
                    shape,
                    &staging.staged_norm_conv_qkv,
                    &staging.staged_g,
                    &staging.staged_beta,
                    &staging.staged_norm_conv_qkv,
                    &staging.staged_g,
                    &staging.staged_beta,
                    &ws.chain_parent,
                    &gdn_st.ssm_state,
                    &out_view,
                )?;
            }
        }

        self.encode_gdn_norm_gate_and_out_proj(enc, ws, w, &z_buf, total_rows)
    }

    // -----------------------------------------------------------------------
    // Full Attention (GQA + output gate + paged KV) encoders
    // -----------------------------------------------------------------------

    fn trunk_accepts_raw_f16(
        &self,
        enc: &Encoder<'_>,
        proj: &TrunkLinear,
        rows: usize,
        zero_padded_rows: usize,
    ) -> bool {
        if rows > 32 && self.activation_format != ActivationFormat::Fp32 {
            if let Some(pl) = &proj.planar {
                if enc.supports_w4a8_mxu()
                    && pl.in_features().is_multiple_of(QUANT_GROUP_64)
                    && zero_padded_rows >= q4_tensor_padded_rows(rows)
                {
                    return true;
                }
            }
        }
        self.weight_accepts_raw_f16(enc, &proj.weight, rows, zero_padded_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_full_attn_gate_and_o_proj(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        w: &GpuFullAttnWeights,
        rows: usize,
    ) -> Result<(), CloverModelError> {
        let q_width = self.config.num_attention_heads * self.config.head_dim;
        if !self.config.attn_output_gate {
            return self.encode_trunk_linear(
                enc,
                ws,
                &ws.attn_y,
                &w.o_proj,
                &ws.proj_out,
                rows,
                &CachedNormAct::F32Only,
            );
        }

        let padded_rows = q4_tensor_padded_rows(rows);
        if self.activation_format != ActivationFormat::Fp32
            && rows >= 2
            && enc.supports_tensor_matmul()
            && q_width.is_multiple_of(QUANT_GROUP_64)
            && self
                .device
                .max_threads_per_threadgroup(MUL_SIGMOID_TO_F16_KERNEL)
                .is_some()
            && ws.norm_f16.len() >= padded_rows * q_width * size_of::<u16>()
            && self.trunk_accepts_raw_f16(enc, &w.o_proj, rows, padded_rows)
        {
            encode_mul_sigmoid_to_f16(
                enc,
                rows,
                q_width,
                padded_rows,
                &ws.attn_y,
                &ws.attn_gate_buf,
                &ws.norm_f16,
            )?;
            let raw = RawF16Act::new(ws.norm_f16.clone(), rows, padded_rows, q_width)?;
            return self.encode_trunk_linear(
                enc,
                ws,
                &ws.attn_y,
                &w.o_proj,
                &ws.proj_out,
                rows,
                &CachedNormAct::RawF16(raw),
            );
        }

        enc.bind(0, &ws.attn_y);
        enc.bind(1, &ws.attn_gate_buf);
        enc.bind(2, &ws.attn_y);
        enc.dispatch("mul_sigmoid", rows * q_width, 1, 1)?;
        self.encode_trunk_linear(
            enc,
            ws,
            &ws.attn_y,
            &w.o_proj,
            &ws.proj_out,
            rows,
            &CachedNormAct::F32Only,
        )
    }

    fn encode_qkv_and_qknorm(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        w: &GpuFullAttnWeights,
        total_rows: usize,
        cached_act: &CachedNormAct,
    ) -> Result<(Buffer, Buffer), CloverModelError> {
        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps;
        let q_width = qh * hd;
        let kv_width = kvh * hd;
        let qg_width = if self.config.attn_output_gate {
            2 * q_width
        } else {
            q_width
        };

        let (stacked_q_in, k_buf, v_buf) = if total_rows == 1 {
            if let Some(qkv_w) = &w.qkv_stacked {
                if (qg_width * size_of::<f32>()).is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                    && (kv_width * size_of::<f32>()).is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                    && ws.attn_qkv_buf.len() >= (qg_width + 2 * kv_width) * size_of::<f32>()
                {
                    self.encode_affine_op(enc, ws, &ws.norm_x, qkv_w, &ws.attn_qkv_buf, 1)?;
                    let qg_or_q_v = ws.attn_qkv_buf.byte_slice(0, qg_width * size_of::<f32>())?;
                    let k_v = ws
                        .attn_qkv_buf
                        .byte_slice(qg_width * size_of::<f32>(), kv_width * size_of::<f32>())?;
                    let v_v = ws.attn_qkv_buf.byte_slice(
                        (qg_width + kv_width) * size_of::<f32>(),
                        kv_width * size_of::<f32>(),
                    )?;
                    (Some(qg_or_q_v), k_v, v_v)
                } else {
                    (None, ws.k_buf.clone(), ws.v_buf.clone())
                }
            } else {
                (None, ws.k_buf.clone(), ws.v_buf.clone())
            }
        } else {
            (None, ws.k_buf.clone(), ws.v_buf.clone())
        };

        if stacked_q_in.is_none() {
            self.encode_trunk_linear(
                enc, ws, &ws.norm_x, &w.k_proj, &ws.k_buf, total_rows, cached_act,
            )?;
            self.encode_trunk_linear(
                enc, ws, &ws.norm_x, &w.v_proj, &ws.v_buf, total_rows, cached_act,
            )?;
        }

        if self.config.attn_output_gate {
            let qg_in = match stacked_q_in {
                Some(ref qg_v) => qg_v,
                None => {
                    self.encode_trunk_linear(
                        enc, ws, &ws.norm_x, &w.q_proj, &ws.qg_buf, total_rows, cached_act,
                    )?;
                    &ws.qg_buf
                }
            };
            let fused = encode_qgate_split_qknorm_any_rows_f32(
                enc,
                total_rows,
                qh,
                kvh,
                hd,
                eps,
                qg_in,
                &k_buf,
                &w.q_norm_1c,
                &w.k_norm_1c,
                &ws.q_buf,
                &ws.attn_gate_buf,
            )?;
            if !fused {
                enc.bind(0, qg_in);
                enc.bind(1, &ws.q_buf);
                enc.bind(2, &ws.attn_gate_buf);
                enc.set_u32x3(3, [total_rows as u32, qh as u32, hd as u32]);
                enc.dispatch("split_qgate", total_rows * qh * hd, 1, 1)?;
                encode_rmsnorm(
                    enc,
                    &ws.q_buf,
                    &w.q_norm_1c,
                    &ws.q_buf,
                    hd,
                    total_rows * qh,
                    eps,
                )?;
                encode_rmsnorm(enc, &k_buf, &w.k_norm_1c, &k_buf, hd, total_rows * kvh, eps)?;
            }
        } else {
            match stacked_q_in {
                Some(ref q_v) => {
                    encode_rmsnorm(enc, q_v, &w.q_norm_1c, &ws.q_buf, hd, total_rows * qh, eps)?;
                }
                None => {
                    self.encode_trunk_linear(
                        enc, ws, &ws.norm_x, &w.q_proj, &ws.q_buf, total_rows, cached_act,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &ws.q_buf,
                        &w.q_norm_1c,
                        &ws.q_buf,
                        hd,
                        total_rows * qh,
                        eps,
                    )?;
                }
            }
            encode_rmsnorm(enc, &k_buf, &w.k_norm_1c, &k_buf, hd, total_rows * kvh, eps)?;
        }
        Ok((k_buf, v_buf))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_full_attn_causal_lanes(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        attn_idx: usize,
        w: &GpuFullAttnWeights,
        total_rows: usize,
        lanes: &[CloverPrefillLane<'_>],
        lane_offsets: &[usize],
        lane_start_pos: &[usize],
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let rd = self.config.rotary_dim();
        let theta = self.config.rope_parameters.rope_theta as f32;
        let q_width = qh * hd;
        let kv_width = kvh * hd;
        let kv_layout = self.kv_pool.layout();
        let kv_buf = self.kv_pool.buffer();
        let is_tensor_ops = HardwareTier::from_device(&self.device) == HardwareTier::TensorOps;

        let (k_buf, v_buf) = self.encode_qkv_and_qknorm(enc, ws, w, total_rows, cached_act)?;

        for (l, lane) in lanes.iter().enumerate() {
            let rows = lane.tokens.len();
            let row_off = lane_offsets[l];
            let start_pos = lane_start_pos[l];
            let q_off = row_off * q_width * size_of::<f32>();
            let kv_off = row_off * kv_width * size_of::<f32>();

            enc.bind_at(0, &ws.q_buf, q_off);
            enc.bind_at(1, &ws.q_rot_buf, q_off);
            enc.set_u32x3(2, [qh as u32, hd as u32, rows as u32]);
            enc.set_u32x3(3, [rd as u32, start_pos as u32, 0]);
            enc.set_f32(4, theta);
            enc.dispatch("rope_q", rows * q_width, 1, 1)?;

            encode_rope_k_paged(
                enc,
                kv_layout,
                attn_idx,
                &k_buf,
                kv_off,
                kv_buf,
                &lane.session.page_table_buf,
                rows,
                start_pos,
                rd,
                start_pos,
                theta,
            )?;
            encode_cache_write_v_paged(
                enc,
                kv_layout,
                attn_idx,
                &v_buf,
                kv_off,
                kv_buf,
                &lane.session.page_table_buf,
                rows,
                start_pos,
            )?;

            let q_view =
                self.device
                    .buffer_view(&ws.q_rot_buf, q_off, rows * q_width * size_of::<f32>())?;
            let out_view =
                self.device
                    .buffer_view(&ws.attn_y, q_off, rows * q_width * size_of::<f32>())?;
            let scale = (hd as f32).powf(-0.5);
            let shape = AttentionShape::new(
                rows,
                qh,
                hd,
                kvh,
                start_pos,
                lane.session.max_context,
                scale,
            )?;

            if is_tensor_ops
                && self.activation_format != ActivationFormat::Fp32
                && supports_attention_prefill_tensor_paged_bf16(kv_layout, shape)
            {
                encode_attention_prefill_tensor_paged_bf16(
                    enc,
                    kv_layout,
                    attn_idx,
                    shape,
                    &q_view,
                    kv_buf,
                    &lane.session.page_table_buf,
                    &out_view,
                )?;
            } else if self.activation_format != ActivationFormat::Fp32
                && supports_attention_prefill_mma_paged(shape)
            {
                encode_attention_prefill_mma_paged(
                    enc,
                    kv_layout,
                    attn_idx,
                    shape,
                    &q_view,
                    kv_buf,
                    &lane.session.page_table_buf,
                    &out_view,
                )?;
            } else if self.activation_format != ActivationFormat::Fp32
                && supports_attention_multirow_paged(shape)
            {
                encode_attention_multirow_paged(
                    enc,
                    kv_layout,
                    attn_idx,
                    shape,
                    &q_view,
                    kv_buf,
                    &lane.session.page_table_buf,
                    &ws.attn_partial,
                    &ws.attn_meta,
                    &out_view,
                )?;
            } else {
                encode_attention_paged(
                    enc,
                    kv_layout,
                    attn_idx,
                    shape,
                    &q_view,
                    kv_buf,
                    &lane.session.page_table_buf,
                    &out_view,
                )?;
            }
        }

        self.encode_full_attn_gate_and_o_proj(enc, ws, w, total_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_full_attn_ar_batch(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        attn_idx: usize,
        w: &GpuFullAttnWeights,
        lanes: &[CloverArLane<'_>],
        start_positions: &[usize],
        page_table_stride: usize,
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let num_lanes = lanes.len();
        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let rd = self.config.rotary_dim();
        let theta = self.config.rope_parameters.rope_theta as f32;
        let q_width = qh * hd;
        let kv_layout = self.kv_pool.layout();
        let kv_buf = self.kv_pool.buffer();

        let (k_buf, v_buf) = self.encode_qkv_and_qknorm(enc, ws, w, num_lanes, cached_act)?;

        if num_lanes == 1 {
            let start_pos = start_positions[0];
            enc.bind(0, &ws.q_buf);
            enc.bind(1, &ws.q_rot_buf);
            enc.set_u32x3(2, [qh as u32, hd as u32, 1u32]);
            enc.set_u32x3(3, [rd as u32, start_pos as u32, 0]);
            enc.set_f32(4, theta);
            enc.dispatch("rope_q", q_width, 1, 1)?;

            encode_rope_k_paged(
                enc,
                kv_layout,
                attn_idx,
                &k_buf,
                0,
                kv_buf,
                &lanes[0].session.page_table_buf,
                1,
                start_pos,
                rd,
                start_pos,
                theta,
            )?;
            encode_cache_write_v_paged(
                enc,
                kv_layout,
                attn_idx,
                &v_buf,
                0,
                kv_buf,
                &lanes[0].session.page_table_buf,
                1,
                start_pos,
            )?;

            let scale = (hd as f32).powf(-0.5);
            let shape = AttentionShape::new(
                1,
                qh,
                hd,
                kvh,
                start_pos,
                lanes[0].session.max_context,
                scale,
            )?;
            let visible = start_pos + 1;
            if visible >= 256 && hd.is_multiple_of(128) {
                let splits = (visible / 128).clamp(2, 32);
                let split_shape = AttentionSplitShape::new(
                    1,
                    qh,
                    hd,
                    kvh,
                    start_pos,
                    lanes[0].session.max_context,
                    scale,
                    splits,
                )?;
                encode_attention_split_online_paged(
                    enc,
                    kv_layout,
                    attn_idx,
                    split_shape,
                    &ws.q_rot_buf,
                    kv_buf,
                    &lanes[0].session.page_table_buf,
                    &ws.attn_partial,
                    &ws.attn_meta,
                )?;
                encode_attention_combine(
                    enc,
                    split_shape,
                    &ws.attn_partial,
                    &ws.attn_meta,
                    &ws.attn_y,
                )?;
            } else if hd == 256 && qh >= kvh {
                encode_attention_gqa_paged(
                    enc,
                    kv_layout,
                    attn_idx,
                    shape,
                    &ws.q_rot_buf,
                    kv_buf,
                    &lanes[0].session.page_table_buf,
                    &ws.attn_y,
                )?;
            } else {
                encode_attention_paged(
                    enc,
                    kv_layout,
                    attn_idx,
                    shape,
                    &ws.q_rot_buf,
                    kv_buf,
                    &lanes[0].session.page_table_buf,
                    &ws.attn_y,
                )?;
            }

            if self.config.attn_output_gate {
                return self.encode_full_attn_gate_and_o_proj(enc, ws, w, num_lanes);
            }
        } else {
            encode_rope_qkv_paged_batch_tree(
                enc,
                kv_layout,
                attn_idx,
                PagedBatchQkvConfig {
                    page_table_stride,
                    num_lanes,
                    max_rows: 1,
                    num_q_heads: qh,
                    rotary_dim: rd,
                    theta_base: theta,
                },
                &ws.q_buf,
                &ws.q_rot_buf,
                &k_buf,
                &v_buf,
                kv_buf,
                &ws.batch_page_tables,
                &ws.batch_lanes_buf,
            )?;
            encode_attention_paged_batch_decode(
                enc,
                kv_layout,
                attn_idx,
                PagedBatchDecodeConfig {
                    page_table_stride,
                    num_lanes,
                    qheads: qh,
                    scale: (hd as f32).powf(-0.5),
                },
                &ws.q_rot_buf,
                kv_buf,
                &ws.batch_page_tables,
                &ws.attn_y,
                &ws.batch_lanes_buf,
                if self.config.attn_output_gate {
                    Some(&ws.attn_gate_buf)
                } else {
                    None
                },
            )?;
        }

        self.encode_trunk_linear(
            enc,
            ws,
            &ws.attn_y,
            &w.o_proj,
            &ws.proj_out,
            num_lanes,
            &CachedNormAct::F32Only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_full_attn_tree_lanes(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        attn_idx: usize,
        w: &GpuFullAttnWeights,
        total_rows: usize,
        sessions: &[&CloverSession],
        lane_offsets: &[usize],
        lane_widths: &[usize],
        lane_start_pos: &[usize],
        bidirectional: bool,
        batch_meta: Option<&BatchTreeAttnMeta>,
        cached_act: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        let num_lanes = sessions.len();
        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let rd = self.config.rotary_dim();
        let theta = self.config.rope_parameters.rope_theta as f32;
        let q_width = qh * hd;
        let kv_width = kvh * hd;
        let kv_layout = self.kv_pool.layout();
        let kv_buf = self.kv_pool.buffer();

        let (k_buf, v_buf) = self.encode_qkv_and_qknorm(enc, ws, w, total_rows, cached_act)?;

        if let Some(meta) = batch_meta {
            encode_rope_qkv_paged_batch_tree(
                enc,
                kv_layout,
                attn_idx,
                PagedBatchQkvConfig {
                    page_table_stride: meta.page_table_stride,
                    num_lanes,
                    max_rows: meta.max_rows,
                    num_q_heads: qh,
                    rotary_dim: rd,
                    theta_base: theta,
                },
                &ws.q_buf,
                &ws.q_rot_buf,
                &k_buf,
                &v_buf,
                kv_buf,
                &ws.batch_page_tables,
                &ws.batch_lanes_buf,
            )?;
            encode_attention_multirow_paged_batch_tree(
                enc,
                kv_layout,
                attn_idx,
                PagedBatchMultirowConfig {
                    page_table_stride: meta.page_table_stride,
                    num_lanes,
                    max_splits: meta.max_splits,
                    any_multi_split: meta.any_multi_split,
                    plan: meta.plan,
                    scale: (hd as f32).powf(-0.5),
                },
                &ws.q_rot_buf,
                kv_buf,
                &ws.batch_page_tables,
                &ws.attn_partial,
                &ws.attn_meta,
                &ws.attn_y,
                &ws.batch_lanes_buf,
            )?;
        } else {
            for l in 0..num_lanes {
                let width = lane_widths[l];
                let row_off = lane_offsets[l];
                let start_pos = lane_start_pos[l];
                let q_off = row_off * q_width * size_of::<f32>();
                let kv_off = row_off * kv_width * size_of::<f32>();

                if width <= MULTIROW_MAX_Q_LEN {
                    let depths: Vec<u32> = (0..width as u32).collect();
                    let anc_masks: Vec<u32> = if bidirectional {
                        let mask = (1u32 << width) - 1;
                        vec![mask; width]
                    } else {
                        (0..width).map(|t| (1u32 << (t + 1)) - 1).collect()
                    };

                    encode_rope_q_tree(
                        enc,
                        &ws.q_buf,
                        q_off,
                        &ws.q_rot_buf,
                        q_off,
                        qh,
                        hd,
                        width,
                        rd,
                        start_pos as u32,
                        theta,
                        &depths,
                    )?;
                    encode_rope_k_paged_tree(
                        enc,
                        kv_layout,
                        attn_idx,
                        &k_buf,
                        kv_off,
                        kv_buf,
                        &sessions[l].page_table_buf,
                        width,
                        start_pos,
                        rd,
                        start_pos,
                        theta,
                        &depths,
                    )?;
                    encode_cache_write_v_paged(
                        enc,
                        kv_layout,
                        attn_idx,
                        &v_buf,
                        kv_off,
                        kv_buf,
                        &sessions[l].page_table_buf,
                        width,
                        start_pos,
                    )?;

                    let q_view = self.device.buffer_view(
                        &ws.q_rot_buf,
                        q_off,
                        width * q_width * size_of::<f32>(),
                    )?;
                    let out_view = self.device.buffer_view(
                        &ws.attn_y,
                        q_off,
                        width * q_width * size_of::<f32>(),
                    )?;
                    let scale = (hd as f32).powf(-0.5);
                    let shape = AttentionShape::new(
                        width,
                        qh,
                        hd,
                        kvh,
                        start_pos,
                        sessions[l].max_context,
                        scale,
                    )?;

                    if width >= 2 && supports_attention_multirow_paged(shape) {
                        encode_attention_multirow_paged_tree(
                            enc,
                            kv_layout,
                            attn_idx,
                            shape,
                            &anc_masks,
                            &q_view,
                            kv_buf,
                            &sessions[l].page_table_buf,
                            &ws.attn_partial,
                            &ws.attn_meta,
                            &out_view,
                        )?;
                    } else {
                        encode_attention_paged_tree(
                            enc,
                            kv_layout,
                            attn_idx,
                            shape,
                            &anc_masks,
                            &q_view,
                            kv_buf,
                            &sessions[l].page_table_buf,
                            &out_view,
                        )?;
                    }
                } else {
                    // Wide bidirectional preview window (`17 <= width <= 32`, single-lane LowConfidence):
                    // write all `width` K/V rows into `[start_pos .. start_pos + width)` and attend
                    // in two `<= 16`-row windows over `[0 .. start_pos + width)` with zero extra page reads!
                    debug_assert!(bidirectional);
                    enc.bind_at(0, &ws.q_buf, q_off);
                    enc.bind_at(1, &ws.q_rot_buf, q_off);
                    enc.set_u32x3(2, [qh as u32, hd as u32, width as u32]);
                    enc.set_u32x3(3, [rd as u32, start_pos as u32, 0]);
                    enc.set_f32(4, theta);
                    enc.dispatch("rope_q", width * q_width, 1, 1)?;

                    encode_rope_k_paged(
                        enc,
                        kv_layout,
                        attn_idx,
                        &k_buf,
                        kv_off,
                        kv_buf,
                        &sessions[l].page_table_buf,
                        width,
                        start_pos,
                        rd,
                        start_pos,
                        theta,
                    )?;
                    encode_cache_write_v_paged(
                        enc,
                        kv_layout,
                        attn_idx,
                        &v_buf,
                        kv_off,
                        kv_buf,
                        &sessions[l].page_table_buf,
                        width,
                        start_pos,
                    )?;

                    let visible_total = start_pos + width;
                    let mut win_start = 0usize;
                    while win_start < width {
                        let win_len = (width - win_start).min(MULTIROW_MAX_Q_LEN);
                        // Set `offset = visible_total - win_len` and `anc_masks = [(1 << win_len) - 1; win_len]`:
                        // every key in `0 .. offset` satisfies `key < offset`, and keys `offset .. visible_total`
                        // satisfy bit `key - offset` in `anc_masks` -> exact full-block bidirectional visibility
                        // over `0 .. visible_total` with zero out-of-bounds page-table reads!
                        let win_offset = visible_total - win_len;
                        let win_mask = (1u32 << win_len) - 1;
                        let anc_masks = vec![win_mask; win_len];
                        let q_win = self.device.buffer_view(
                            &ws.q_rot_buf,
                            q_off + win_start * q_width * size_of::<f32>(),
                            win_len * q_width * size_of::<f32>(),
                        )?;
                        let out_win = self.device.buffer_view(
                            &ws.attn_y,
                            q_off + win_start * q_width * size_of::<f32>(),
                            win_len * q_width * size_of::<f32>(),
                        )?;
                        let scale = (hd as f32).powf(-0.5);
                        let shape = AttentionShape::new(
                            win_len,
                            qh,
                            hd,
                            kvh,
                            win_offset,
                            sessions[l].max_context,
                            scale,
                        )?;
                        if win_len >= 2 && supports_attention_multirow_paged(shape) {
                            encode_attention_multirow_paged_tree(
                                enc,
                                kv_layout,
                                attn_idx,
                                shape,
                                &anc_masks,
                                &q_win,
                                kv_buf,
                                &sessions[l].page_table_buf,
                                &ws.attn_partial,
                                &ws.attn_meta,
                                &out_win,
                            )?;
                        } else {
                            encode_attention_paged_tree(
                                enc,
                                kv_layout,
                                attn_idx,
                                shape,
                                &anc_masks,
                                &q_win,
                                kv_buf,
                                &sessions[l].page_table_buf,
                                &out_win,
                            )?;
                        }
                        win_start += win_len;
                    }
                }
            }
        }

        self.encode_full_attn_gate_and_o_proj(enc, ws, w, total_rows)
    }

    // -----------------------------------------------------------------------
    // MoE block (resident + coreset + NVMe `MoeSlotPool` streaming + shared expert)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_block<'a>(
        &'a self,
        enc: &Encoder<'a>,
        ws: &mut CloverWorkspace,
        moe: &GpuMoeWeights,
        total_rows: usize,
        coreset: Option<(&[u32], usize, f32)>,
        top_k: usize,
        step_phase: StepPhase,
        cached_act: &CachedNormAct,
    ) -> Result<bool, CloverModelError> {
        let h = self.config.hidden_size;
        let e = self.config.num_experts;
        let inter = self.config.moe_intermediate_size;
        let use_fp32_act = self.activation_format == ActivationFormat::Fp32;
        let promoted_pool_idx = match &moe.experts {
            GpuRoutedExperts::Streamed { pool_layer_idx } => self
                .moe_stream
                .as_ref()
                .is_some_and(|c| c.borrow().promoted_resident[*pool_layer_idx])
                .then_some(*pool_layer_idx),
            _ => None,
        };
        let is_streamed =
            matches!(moe.experts, GpuRoutedExperts::Streamed { .. }) && promoted_pool_idx.is_none();
        let use_residual_epilogue = !use_fp32_act && !is_streamed;
        let epilogue = if use_residual_epilogue {
            MoeCombineEpilogue::ResidualAdd(&ws.hidden)
        } else {
            MoeCombineEpilogue::PlainOut(&ws.moe_out)
        };

        let promoted_stream_ref =
            promoted_pool_idx.and_then(|_| self.moe_stream.as_ref().map(|c| c.borrow()));
        let resident_experts = match &moe.experts {
            GpuRoutedExperts::ResidentSplit { gate, up, down } => {
                Some((build_split_w13(gate, up)?, down.as_moe_expert_weights()))
            }
            GpuRoutedExperts::ResidentInterleaved { gate_up, down } => Some((
                MoeW13Weights::Interleaved(gate_up.as_moe_expert_weights()),
                down.as_moe_expert_weights(),
            )),
            GpuRoutedExperts::Streamed { pool_layer_idx } => {
                promoted_stream_ref.as_ref().and_then(|st| {
                    let lp = st.pool.layer(*pool_layer_idx)?;
                    Some((lp.w13_weights_view(), lp.w2_view()))
                })
            }
        };
        let tensor_eligible = resident_experts.as_ref().is_some_and(|(w13, w2)| {
            ws.moe_tensor_scratch.is_some()
                && !use_fp32_act
                && !matches!(w2, MoeExpertWeights::F32 { .. })
                && !matches!(
                    w13,
                    MoeW13Weights::SplitF32 { .. }
                        | MoeW13Weights::Interleaved(MoeExpertWeights::F32 { .. })
                )
        });
        let both_q4 = resident_experts.as_ref().is_some_and(|(w13, w2)| {
            moe_w13_is_q4(w13) && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. })
        });
        let use_w4a8_prefill = both_q4
            && tensor_eligible
            && total_rows >= 128
            && self.activation_format.uses_w4a8_prefill()
            && h.is_multiple_of(64)
            && inter.is_multiple_of(64)
            && enc.supports_w4a8_mxu();

        let cached_raw_x = match cached_act {
            CachedNormAct::RawF16(raw) if raw.rows() == total_rows && raw.cols() == h => {
                Some(raw.clone())
            }
            _ => None,
        };
        let (router_logits_buf, shared_scalar_buf, x_pre_half_act) = if total_rows == 1 {
            if let (Some(rs_w), Some(_shared)) = (&moe.router_shared_gate_bf16, &moe.shared) {
                encode_bf16_matmul_row_f32(
                    enc,
                    1,
                    e + 1,
                    h,
                    &ws.norm_x,
                    rs_w,
                    &ws.router_shared_logits,
                )?;
                let r_view = ws
                    .router_shared_logits
                    .byte_slice(0, e * size_of::<f32>())?;
                let s_view = ws
                    .router_shared_logits
                    .byte_slice(e * size_of::<f32>(), size_of::<f32>())?;
                (r_view, Some(s_view), None)
            } else {
                self.encode_linear_op(
                    enc,
                    ws,
                    &ws.norm_x,
                    &moe.router_gate,
                    &ws.router_logits,
                    total_rows,
                )?;
                (ws.router_logits.clone(), None, None)
            }
        } else if !use_fp32_act && h.is_multiple_of(4) {
            if let (Some(rs_w), Some(_shared)) = (&moe.router_shared_gate_bf16, &moe.shared) {
                let emit_x_half = cached_raw_x.is_none()
                    && tensor_eligible
                    && !use_w4a8_prefill
                    && ((both_q4 && total_rows >= 2) || (!both_q4 && total_rows >= 9))
                    && ws.moe_ws.x_half.len() >= total_rows * h * size_of::<u16>();
                let x_half_out = emit_x_half.then_some(&ws.moe_ws.x_half);
                let x_half_act = encode_bf16_router_shared_gate_f16x_into(
                    enc,
                    total_rows,
                    e,
                    h,
                    &ws.norm_x,
                    rs_w,
                    &ws.router_logits,
                    &ws.shared_scalar,
                    x_half_out,
                )?;
                (
                    ws.router_logits.clone(),
                    Some(ws.shared_scalar.clone()),
                    cached_raw_x.clone().or(x_half_act),
                )
            } else {
                self.encode_linear_op(
                    enc,
                    ws,
                    &ws.norm_x,
                    &moe.router_gate,
                    &ws.router_logits,
                    total_rows,
                )?;
                (ws.router_logits.clone(), None, cached_raw_x.clone())
            }
        } else {
            self.encode_linear_op(
                enc,
                ws,
                &ws.norm_x,
                &moe.router_gate,
                &ws.router_logits,
                total_rows,
            )?;
            (ws.router_logits.clone(), None, cached_raw_x.clone())
        };

        if let (GpuRoutedExperts::Streamed { pool_layer_idx }, None) =
            (&moe.experts, &resident_experts)
        {
            if let Some((valid_masks, block_len, top_p)) = coreset {
                encode_moe_block_coreset_mask(
                    enc,
                    &MoeBlockCoresetLaunch {
                        in_logits: &router_logits_buf,
                        out_logits: &router_logits_buf,
                        valid_masks,
                        extra_valid_masks_buf: None,
                        block_len,
                        num_experts: e,
                        top_k,
                        top_p,
                        eps: DEFAULT_MOE_CORESET_EPS,
                    },
                )?;
            }
            let mut shared_scalar_buf = shared_scalar_buf;
            if total_rows == 1 && shared_scalar_buf.is_none() {
                if let Some(shared) = &moe.shared {
                    self.encode_linear_op(
                        enc,
                        ws,
                        &ws.norm_x,
                        &shared.gate_scalar_proj,
                        &ws.shared_scalar,
                        1,
                    )?;
                    shared_scalar_buf = Some(ws.shared_scalar.clone());
                }
            }
            let shared_handled = if use_fp32_act && total_rows > MAX_MOE_INDIRECT_GEMV_TOKENS {
                // Pure-FP32 parity mode: chunk into <= 16-row slices so
                // `encode_moe_indirect_gemv_w13_wave` never truncates to FP16.
                let mut row = 0usize;
                while row < total_rows {
                    let chunk = (total_rows - row).min(MAX_MOE_INDIRECT_GEMV_TOKENS);
                    let logits_view = router_logits_buf
                        .byte_slice(row * e * size_of::<f32>(), chunk * e * size_of::<f32>())?;
                    let x_view = ws
                        .norm_x
                        .byte_slice(row * h * size_of::<f32>(), chunk * h * size_of::<f32>())?;
                    let out_view = ws
                        .moe_out
                        .byte_slice(row * h * size_of::<f32>(), chunk * h * size_of::<f32>())?;
                    encode_moe_route_topk(
                        enc,
                        &logits_view,
                        None,
                        &ws.moe_ws.topk_ids,
                        &ws.moe_ws.topk_weights,
                        chunk,
                        e,
                        top_k,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                    )?;
                    let chunk_phase = if row + chunk >= total_rows {
                        step_phase
                    } else {
                        StepPhase::IntermediatePrefillScan
                    };
                    let _ = self.encode_streamed_moe_layer(
                        enc,
                        ws,
                        moe,
                        *pool_layer_idx,
                        &x_view,
                        &out_view,
                        chunk,
                        top_k,
                        chunk_phase,
                        cached_act,
                        None,
                        false,
                    )?;
                    row += chunk;
                }
                false
            } else {
                encode_moe_route_topk(
                    enc,
                    &router_logits_buf,
                    None,
                    &ws.moe_ws.topk_ids,
                    &ws.moe_ws.topk_weights,
                    total_rows,
                    e,
                    top_k,
                    MoeScoringKind::Softmax,
                    1.0,
                    true,
                )?;
                let x_buf = ws.norm_x.clone();
                let out_buf = ws.moe_out.clone();
                self.encode_streamed_moe_layer(
                    enc,
                    ws,
                    moe,
                    *pool_layer_idx,
                    &x_buf,
                    &out_buf,
                    total_rows,
                    top_k,
                    step_phase,
                    cached_act,
                    shared_scalar_buf.as_ref(),
                    true,
                )?
            };
            if !shared_handled {
                if let Some(shared) = &moe.shared {
                    let scalar_buf = self.encode_shared_expert_into_buf(
                        enc,
                        ws,
                        shared,
                        total_rows,
                        cached_act,
                        shared_scalar_buf.as_ref(),
                    )?;
                    encode_scalar_sigmoid_gate_add(
                        enc,
                        total_rows,
                        h,
                        &ws.moe_out,
                        &ws.shared_down,
                        &scalar_buf,
                    )?;
                }
            }
            return Ok(false);
        }

        let s_inter = self.config.shared_expert_intermediate_size;
        let fused_shared_cfg = moe.shared.as_ref().and_then(|shared| {
            let x_raw = cached_raw_x.as_ref()?;
            if use_fp32_act
                || !(2..=32).contains(&total_rows)
                || !enc.supports_tensor_matmul()
                || !h.is_multiple_of(QUANT_GROUP_64)
                || !s_inter.is_multiple_of(QUANT_GROUP_64)
                || ws.shared_inter_f16.len() < total_rows * s_inter * size_of::<u16>()
                || !self.weight_accepts_raw_f16(
                    enc,
                    &shared.down_proj.weight,
                    total_rows,
                    total_rows,
                )
            {
                return None;
            }
            let (GpuLinearWeight::AffineG64(gate_aff), GpuLinearWeight::AffineG64(up_aff)) =
                (&shared.gate_proj.weight, &shared.up_proj.weight)
            else {
                return None;
            };
            if gate_aff.bits != up_aff.bits
                || !matches!(gate_aff.bits, QuantBits::Q6 | QuantBits::Q8)
                || gate_aff.out_features != s_inter
                || up_aff.out_features != s_inter
            {
                return None;
            }
            let swiglu_kernel = match gate_aff.bits {
                QuantBits::Q6 => Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
                QuantBits::Q8 => Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
                _ => return None,
            };
            self.device.max_threads_per_threadgroup(swiglu_kernel)?;
            Some((x_raw.clone(), gate_aff, up_aff, &shared.down_proj.weight))
        });

        let shared_f16_slot: RefCell<Option<RawF16Act>> = RefCell::new(None);
        let shared_done = Cell::new(false);
        let has_fused_shared = fused_shared_cfg.is_some();
        let mut run_shared_gate_up_swiglu = |e: &Encoder<'_>| -> Result<(), GpuError> {
            let Some((ref x_raw, gate_aff, up_aff, _)) = fused_shared_cfg else {
                return Ok(());
            };
            let act = match gate_aff.bits {
                QuantBits::Q6 => encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    e,
                    s_inter,
                    x_raw,
                    &gate_aff.weight,
                    &gate_aff.scales,
                    &gate_aff.biases,
                    &up_aff.weight,
                    &up_aff.scales,
                    &up_aff.biases,
                    &ws.shared_inter_f16,
                )?,
                QuantBits::Q8 => encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    e,
                    s_inter,
                    x_raw,
                    &gate_aff.weight,
                    &gate_aff.scales,
                    &gate_aff.biases,
                    &up_aff.weight,
                    &up_aff.scales,
                    &up_aff.biases,
                    &ws.shared_inter_f16,
                )?,
                _ => unreachable!(),
            };
            *shared_f16_slot.borrow_mut() = Some(act);
            Ok(())
        };
        let mut run_shared_down = |e: &Encoder<'_>| -> Result<(), GpuError> {
            let Some((_, _, _, down_weight)) = fused_shared_cfg else {
                return Ok(());
            };
            let act = shared_f16_slot.borrow_mut().take().ok_or_else(|| {
                GpuError::Encode("run_shared_down missing staged RawF16Act".to_owned())
            })?;
            let (out_f, in_f) = down_weight.shape();
            encode_linear_typed(
                e,
                LinearParams::with_w4a8(
                    total_rows,
                    out_f,
                    in_f,
                    self.activation_format.uses_w4a8_prefill(),
                ),
                LinearInput::RawF16(act),
                as_linear_weight(down_weight),
                &ws.shared_down,
                ws.linear_scratch(self.activation_format),
            )?;
            shared_done.set(true);
            Ok(())
        };

        if let Some((valid_masks, block_len, top_p)) = coreset {
            encode_moe_block_coreset_mask(
                enc,
                &MoeBlockCoresetLaunch {
                    in_logits: &router_logits_buf,
                    out_logits: &router_logits_buf,
                    valid_masks,
                    extra_valid_masks_buf: None,
                    block_len,
                    num_experts: e,
                    top_k,
                    top_p,
                    eps: DEFAULT_MOE_CORESET_EPS,
                },
            )?;
        }

        let Some((w13, w2)) = resident_experts else {
            unreachable!("streamed unpromoted layers returned above");
        };
        let _ = step_phase;
        {
            {
                if use_fp32_act {
                    encode_moe_route_topk(
                        enc,
                        &router_logits_buf,
                        None,
                        &ws.moe_ws.topk_ids,
                        &ws.moe_ws.topk_weights,
                        total_rows,
                        e,
                        top_k,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                    )?;
                    if total_rows <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                        encode_moe_indirect_gemv_w13_with_epilogue(
                            enc,
                            &ws.norm_x,
                            w13,
                            w2,
                            &ws.moe_ws,
                            total_rows,
                            e,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    } else {
                        self.encode_moe_indirect_gemv_chunked_f32(
                            enc, ws, w13, w2, total_rows, e, top_k, h, inter,
                        )?;
                    }
                } else if total_rows == 1 {
                    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        enc,
                        &router_logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &ws.norm_x,
                        w13,
                        w2,
                        &ws.moe_ws,
                        1,
                        e,
                        top_k,
                        h,
                        inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else if tensor_eligible {
                    let tensor_scratch = ws
                        .moe_tensor_scratch
                        .as_ref()
                        .expect("checked in tensor_eligible");
                    if both_q4 && (2..=63).contains(&total_rows) {
                        encode_moe_route_and_only_m16_gemm_tensor_w13_with_x_half_act_concurrent_chained(
                            enc,
                            &router_logits_buf,
                            None,
                            MoeScoringKind::Softmax,
                            1.0,
                            true,
                            &ws.norm_x,
                            x_pre_half_act,
                            w13,
                            w2,
                            &ws.moe_ws,
                            tensor_scratch,
                            ws.moe_chained_counters.as_ref(),
                            total_rows,
                            e,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                            has_fused_shared.then_some(&mut run_shared_gate_up_swiglu),
                            has_fused_shared.then_some(&mut run_shared_down),
                        )?;
                    } else if use_w4a8_prefill {
                        encode_moe_route_topk(
                            enc,
                            &router_logits_buf,
                            None,
                            &ws.moe_ws.topk_ids,
                            &ws.moe_ws.topk_weights,
                            total_rows,
                            e,
                            top_k,
                            MoeScoringKind::Softmax,
                            1.0,
                            true,
                        )?;
                        encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                            enc,
                            &ws.norm_x,
                            w13,
                            w2,
                            &ws.moe_ws,
                            tensor_scratch,
                            total_rows,
                            e,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    } else if !both_q4 && (2..=8).contains(&total_rows) {
                        encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                            enc,
                            &router_logits_buf,
                            None,
                            MoeScoringKind::Softmax,
                            1.0,
                            true,
                            &ws.norm_x,
                            w13,
                            w2,
                            &ws.moe_ws,
                            total_rows,
                            e,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    } else {
                        encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                            enc,
                            &router_logits_buf,
                            None,
                            MoeScoringKind::Softmax,
                            1.0,
                            true,
                            &ws.norm_x,
                            x_pre_half_act,
                            w13,
                            w2,
                            &ws.moe_ws,
                            tensor_scratch,
                            total_rows,
                            e,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    }
                } else if total_rows <= 8 {
                    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        enc,
                        &router_logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &ws.norm_x,
                        w13,
                        w2,
                        &ws.moe_ws,
                        total_rows,
                        e,
                        top_k,
                        h,
                        inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else if (9..=32).contains(&total_rows)
                    && e >= 128
                    && moe_w13_is_affine(&w13)
                    && matches!(w2, MoeExpertWeights::Affine { .. })
                {
                    encode_moe_route_and_tiled_r8_indirect_gemv_w13_with_epilogue(
                        enc,
                        &router_logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &ws.norm_x,
                        w13,
                        w2,
                        &ws.moe_ws,
                        total_rows,
                        e,
                        top_k,
                        h,
                        inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else if total_rows <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                    encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        enc,
                        &router_logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &ws.norm_x,
                        w13,
                        w2,
                        &ws.moe_ws,
                        total_rows,
                        e,
                        top_k,
                        h,
                        inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                } else {
                    encode_moe_route_topk(
                        enc,
                        &router_logits_buf,
                        None,
                        &ws.moe_ws.topk_ids,
                        &ws.moe_ws.topk_weights,
                        total_rows,
                        e,
                        top_k,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                    )?;
                    encode_moe_bucketed_gemm_w13_with_epilogue(
                        enc,
                        &ws.norm_x,
                        w13,
                        w2,
                        &ws.moe_ws,
                        total_rows,
                        e,
                        top_k,
                        h,
                        inter,
                        MoeActivationKind::SwiGlu,
                        epilogue,
                    )?;
                }
            }
        }

        if let Some(shared) = &moe.shared {
            if !shared_done.get() {
                if has_fused_shared {
                    run_shared_gate_up_swiglu(enc)?;
                    run_shared_down(enc)?;
                } else if total_rows == 1
                    && shared.gate_up_stacked.is_some()
                    && (s_inter * size_of::<f32>()).is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                    && ws.shared_gate_up.len() >= 2 * s_inter * size_of::<f32>()
                {
                    let gu_w = shared
                        .gate_up_stacked
                        .as_ref()
                        .expect("checked gate_up_stacked Some");
                    self.encode_affine_op(enc, ws, &ws.norm_x, gu_w, &ws.shared_gate_up, 1)?;
                    let g_v = ws
                        .shared_gate_up
                        .byte_slice(0, s_inter * size_of::<f32>())?;
                    let u_v = ws
                        .shared_gate_up
                        .byte_slice(s_inter * size_of::<f32>(), s_inter * size_of::<f32>())?;
                    enc.bind(0, &g_v);
                    enc.bind(1, &u_v);
                    enc.bind(2, &ws.shared_gate);
                    enc.dispatch("swiglu_mul", s_inter, 1, 1)?;
                    self.encode_trunk_linear(
                        enc,
                        ws,
                        &ws.shared_gate,
                        &shared.down_proj,
                        &ws.shared_down,
                        1,
                        &CachedNormAct::F32Only,
                    )?;
                } else {
                    self.encode_trunk_linear(
                        enc,
                        ws,
                        &ws.norm_x,
                        &shared.gate_proj,
                        &ws.shared_gate,
                        total_rows,
                        cached_act,
                    )?;
                    self.encode_trunk_linear(
                        enc,
                        ws,
                        &ws.norm_x,
                        &shared.up_proj,
                        &ws.shared_up,
                        total_rows,
                        cached_act,
                    )?;
                    enc.bind(0, &ws.shared_gate);
                    enc.bind(1, &ws.shared_up);
                    enc.bind(2, &ws.shared_gate);
                    enc.dispatch("swiglu_mul", total_rows * s_inter, 1, 1)?;
                    self.encode_trunk_linear(
                        enc,
                        ws,
                        &ws.shared_gate,
                        &shared.down_proj,
                        &ws.shared_down,
                        total_rows,
                        &CachedNormAct::F32Only,
                    )?;
                }
            }
            let scalar_buf = match shared_scalar_buf {
                Some(buf) => buf,
                None => {
                    self.encode_linear_op(
                        enc,
                        ws,
                        &ws.norm_x,
                        &shared.gate_scalar_proj,
                        &ws.shared_scalar,
                        total_rows,
                    )?;
                    ws.shared_scalar.clone()
                }
            };
            let target_out = if use_residual_epilogue {
                &ws.hidden
            } else {
                &ws.moe_out
            };
            encode_scalar_sigmoid_gate_add(
                enc,
                total_rows,
                h,
                target_out,
                &ws.shared_down,
                &scalar_buf,
            )?;
        }

        Ok(use_residual_epilogue)
    }

    /// Pure-FP32 activation MoE path for `ActivationFormat::Fp32` when `total_rows > 16`:
    /// re-routes each `<= 16`-row slice through `encode_moe_indirect_gemv_w13_with_epilogue`
    /// so FP32 parity mode never truncates MoE activations to `half`.
    #[allow(clippy::too_many_arguments)]
    fn encode_moe_indirect_gemv_chunked_f32(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        w13: MoeW13Weights<'_>,
        w2: MoeExpertWeights<'_>,
        total_rows: usize,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<(), CloverModelError> {
        let mut row = 0usize;
        while row < total_rows {
            let chunk = (total_rows - row).min(MAX_MOE_INDIRECT_GEMV_TOKENS);
            let logits_view = self.device.buffer_view(
                &ws.router_logits,
                row * num_experts * size_of::<f32>(),
                chunk * num_experts * size_of::<f32>(),
            )?;
            let x_view = self.device.buffer_view(
                &ws.norm_x,
                row * hidden_size * size_of::<f32>(),
                chunk * hidden_size * size_of::<f32>(),
            )?;
            let out_view = self.device.buffer_view(
                &ws.moe_out,
                row * hidden_size * size_of::<f32>(),
                chunk * hidden_size * size_of::<f32>(),
            )?;
            encode_moe_route_topk(
                enc,
                &logits_view,
                None,
                &ws.moe_ws.topk_ids,
                &ws.moe_ws.topk_weights,
                chunk,
                num_experts,
                top_k,
                MoeScoringKind::Softmax,
                1.0,
                true,
            )?;
            encode_moe_indirect_gemv_w13_with_epilogue(
                enc,
                &x_view,
                w13,
                w2,
                &ws.moe_ws,
                chunk,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::PlainOut(&out_view),
            )?;
            row += chunk;
        }
        Ok(())
    }

    fn try_shared_q4_weights(shared: &GpuSharedExpert) -> Option<MoeSharedQ4Weights<'_>> {
        let (
            GpuLinearWeight::AffineG64(gate),
            GpuLinearWeight::AffineG64(up),
            GpuLinearWeight::AffineG64(down),
        ) = (
            &shared.gate_proj.weight,
            &shared.up_proj.weight,
            &shared.down_proj.weight,
        )
        else {
            return None;
        };
        if gate.bits != QuantBits::Q4 || up.bits != QuantBits::Q4 || down.bits != QuantBits::Q4 {
            return None;
        }
        let aligned = [
            &gate.weight,
            &gate.scales,
            &gate.biases,
            &up.weight,
            &up.scales,
            &up.biases,
            &down.weight,
            &down.scales,
            &down.biases,
        ]
        .iter()
        .all(|b| b.gpu_address().is_multiple_of(4));
        if !aligned {
            return None;
        }
        Some(MoeSharedQ4Weights {
            gate_packed: &gate.weight,
            gate_scales: &gate.scales,
            gate_biases: &gate.biases,
            up_packed: &up.weight,
            up_scales: &up.scales,
            up_biases: &up.biases,
            down_packed: &down.weight,
            down_scales: &down.scales,
            down_biases: &down.biases,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shared_expert_into_buf(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        shared: &GpuSharedExpert,
        total_rows: usize,
        cached_act: &CachedNormAct,
        shared_scalar_buf: Option<&Buffer>,
    ) -> Result<Buffer, CloverModelError> {
        let s_inter = self.config.shared_expert_intermediate_size;
        if let Some(gu_w) = shared.gate_up_stacked.as_ref().filter(|_| {
            total_rows == 1
                && (s_inter * size_of::<f32>()).is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                && ws.shared_gate_up.len() >= 2 * s_inter * size_of::<f32>()
        }) {
            self.encode_affine_op(enc, ws, &ws.norm_x, gu_w, &ws.shared_gate_up, 1)?;
            let g_v = ws
                .shared_gate_up
                .byte_slice(0, s_inter * size_of::<f32>())?;
            let u_v = ws
                .shared_gate_up
                .byte_slice(s_inter * size_of::<f32>(), s_inter * size_of::<f32>())?;
            enc.bind(0, &g_v);
            enc.bind(1, &u_v);
            enc.bind(2, &ws.shared_gate);
            enc.dispatch("swiglu_mul", s_inter, 1, 1)?;
            self.encode_trunk_linear(
                enc,
                ws,
                &ws.shared_gate,
                &shared.down_proj,
                &ws.shared_down,
                1,
                &CachedNormAct::F32Only,
            )?;
        } else {
            self.encode_trunk_linear(
                enc,
                ws,
                &ws.norm_x,
                &shared.gate_proj,
                &ws.shared_gate,
                total_rows,
                cached_act,
            )?;
            self.encode_trunk_linear(
                enc,
                ws,
                &ws.norm_x,
                &shared.up_proj,
                &ws.shared_up,
                total_rows,
                cached_act,
            )?;
            enc.bind(0, &ws.shared_gate);
            enc.bind(1, &ws.shared_up);
            enc.bind(2, &ws.shared_gate);
            enc.dispatch("swiglu_mul", total_rows * s_inter, 1, 1)?;
            self.encode_trunk_linear(
                enc,
                ws,
                &ws.shared_gate,
                &shared.down_proj,
                &ws.shared_down,
                total_rows,
                &CachedNormAct::F32Only,
            )?;
        }
        let scalar_buf = match shared_scalar_buf {
            Some(buf) => buf.clone(),
            None => {
                self.encode_linear_op(
                    enc,
                    ws,
                    &ws.norm_x,
                    &shared.gate_scalar_proj,
                    &ws.shared_scalar,
                    total_rows,
                )?;
                ws.shared_scalar.clone()
            }
        };
        Ok(scalar_buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_streamed_moe_layer<'a>(
        &'a self,
        enc: &Encoder<'a>,
        ws: &mut CloverWorkspace,
        moe: &GpuMoeWeights,
        pool_layer_idx: usize,
        x_buf: &Buffer,
        out_buf: &Buffer,
        batch: usize,
        top_k: usize,
        step_phase: StepPhase,
        cached_act: &CachedNormAct,
        shared_scalar_buf: Option<&Buffer>,
        allow_shared_overlap: bool,
    ) -> Result<bool, CloverModelError> {
        let h = self.config.hidden_size;
        let inter = self.config.moe_intermediate_size;
        let num_experts = self.config.num_experts;
        let total_assign = batch * top_k;

        let stream_cell = self.moe_stream.as_ref().ok_or_else(|| {
            CloverModelError::InvalidState("missing MoeSlotPool state on streamed layer".to_owned())
        })?;

        // Optionally encode L -> L+1 prefill router lookahead onto the same
        // router flush (zero extra GPU syncs) using dedicated lookahead scratch.
        let lookahead_next = {
            let mut st = stream_cell.borrow_mut();
            if st.poisoned {
                return Err(CloverModelError::Gpu(GpuError::Encode(
                    "streamed MoE slot pool is poisoned after a failed GPU drain".to_owned(),
                )));
            }
            // Ensure `stream_ws` covers `total_assign` before lookahead scratch allocation.
            if st.stream_ws.wave_topk_buffer(0).len() < total_assign * size_of::<u32>() {
                st.stream_ws = MoeStreamWorkspace::allocate(&self.device, batch, top_k, h)?;
            }
            let next_idx = pool_layer_idx + 1;
            let is_prefill_phase = matches!(
                step_phase,
                StepPhase::IntermediatePrefillScan | StepPhase::FinalPrefillChunk
            );
            if is_prefill_phase
                && batch > MAX_MOE_INDIRECT_GEMV_TOKENS
                && !st.is_pread
                && st.pending_prefetch.is_none()
                && prefill_lookahead_enabled()
                && next_idx < self.layers.len()
                && !st.promoted_resident[next_idx]
                && !st.caches[next_idx].is_fully_resident()
            {
                let (la_logits, la_ids, la_weights) = st
                    .stream_ws
                    .ensure_lookahead_scratch(&self.device, num_experts)?;
                Some((
                    next_idx,
                    la_logits.clone(),
                    la_ids.clone(),
                    la_weights.clone(),
                ))
            } else {
                None
            }
        };
        if let Some((next_idx, ref la_logits, ref la_ids, ref la_weights)) = lookahead_next {
            self.encode_linear_op(
                enc,
                ws,
                &ws.norm_x,
                &self.layers[next_idx].moe.router_gate,
                la_logits,
                batch,
            )?;
            encode_moe_route_topk(
                enc,
                la_logits,
                None,
                la_ids,
                la_weights,
                batch,
                num_experts,
                top_k,
                MoeScoringKind::Softmax,
                1.0,
                true,
            )?;
        }

        // Flush router dispatch (and optional L+1 lookahead router) so host can
        // read `ws.moe_ws.topk_ids`.
        let flush_start = std::time::Instant::now();
        enc.flush_and_wait()?;
        let flush_elapsed = flush_start.elapsed().as_secs_f64();

        let mut st = stream_cell.borrow_mut();
        if batch > MAX_MOE_INDIRECT_GEMV_TOKENS
            && pool_layer_idx > 0
            && flush_elapsed.is_finite()
            && flush_elapsed > 0.0
        {
            st.gpu_wave_ewma_secs = 0.8 * st.gpu_wave_ewma_secs + 0.2 * flush_elapsed;
        }

        // Drain any pending prefetch before planning waves for this layer so
        // prefetched experts are verified resident (or cleanly rolled back on Err).
        if let Err(err) = st.drain_pending_prefetch() {
            st.release_all_pins_after_drain();
            return Err(err);
        }

        // Issue async L -> L+1 lookahead DMA while Layer L computes.
        if let Some((next_idx, _, ref la_ids, _)) = lookahead_next {
            st.lookahead_topk_scratch.clear();
            st.lookahead_topk_scratch.reserve(total_assign);
            let raw_la = &la_ids.as_bytes()[..total_assign * 4];
            for &chunk in raw_la.as_chunks::<4>().0 {
                st.lookahead_topk_scratch.push(u32::from_le_bytes(chunk));
            }
            let done_ep = st.pool.fence().completed_epoch();
            st.caches[next_idx].advance_completed_epoch(done_ep);
            let bytes_per_exp = st.disk_index[next_idx].bytes_per_expert.max(1) as f64;
            // Conservative 4 GiB/s NVMe shadow estimate for prefill compute overlap.
            const NVME_SHADOW_BW_BYTES_PER_SEC: f64 = 4.0 * 1024.0 * 1024.0 * 1024.0;
            let k_shadow = ((st.gpu_wave_ewma_secs * NVME_SHADOW_BW_BYTES_PER_SEC) / bytes_per_exp)
                .floor() as usize;
            let k_prefetch = k_shadow.clamp(1, st.caches[next_idx].slot_count().min(total_assign));
            let claim = {
                let CloverMoeStreamState {
                    ref mut caches,
                    ref lookahead_topk_scratch,
                    ..
                } = *st;
                caches[next_idx].claim_lookahead_probation(lookahead_topk_scratch, k_prefetch)
            };
            if !claim.is_empty() {
                let prefetch_res: Result<IoSubmission, CloverModelError> = (|| {
                    st.maybe_inject_io_fault()?;
                    let next_pool = st.pool.layer(next_idx).ok_or_else(|| {
                        CloverModelError::InvalidState(format!(
                            "missing MoeLayerSlotPool for lookahead layer {next_idx}"
                        ))
                    })?;
                    let ops = build_clover_layer_batch_ops(
                        &st.disk_index[next_idx],
                        next_pool,
                        claim.loads(),
                    )?;
                    Ok(st.transport.submit_batch(&ops, None, None)?)
                })();
                match prefetch_res {
                    Ok(submission) => {
                        st.pending_prefetch = Some(CloverPendingPrefetch {
                            layer_idx: next_idx,
                            submission,
                            loads: claim.loads,
                        });
                    }
                    Err(err) => {
                        st.caches[next_idx].rollback_unverified_pairs(claim.loads());
                        st.release_all_pins_after_drain();
                        return Err(err);
                    }
                }
            }
        }

        // Ensure `stream_ws` covers `total_assign`.
        if st.stream_ws.wave_topk_buffer(0).len() < total_assign * size_of::<u32>() {
            st.stream_ws = MoeStreamWorkspace::allocate(&self.device, batch, top_k, h)?;
        }

        st.topk_scratch.clear();
        st.topk_scratch.reserve(total_assign);
        let raw_topk = &ws.moe_ws.topk_ids.as_bytes()[..total_assign * 4];
        for &chunk in raw_topk.as_chunks::<4>().0 {
            st.topk_scratch.push(u32::from_le_bytes(chunk));
        }

        let completed_epoch = st.pool.fence().completed_epoch();
        st.caches[pool_layer_idx].advance_completed_epoch(completed_epoch);

        let start_epoch = st.pool.fence_mut().next_epoch();
        let waves = {
            let CloverMoeStreamState {
                ref mut caches,
                ref topk_scratch,
                ..
            } = *st;
            caches[pool_layer_idx].plan_step_waves_with_phase(
                topk_scratch,
                batch,
                top_k,
                start_epoch,
                step_phase,
            )?
        };
        for _ in 1..waves.len() {
            let _ = st.pool.fence_mut().next_epoch();
        }

        let slot_count = st
            .pool
            .layer(pool_layer_idx)
            .ok_or_else(|| {
                CloverModelError::InvalidState(format!(
                    "missing MoeLayerSlotPool for layer {pool_layer_idx}"
                ))
            })?
            .slot_count();

        let mut in_flight_io: Option<(IoSubmission, &[(u32, u32)])> = None;
        let run_result: Result<bool, CloverModelError> = (|| {
            // Fast 100%-hit single-wave path: every active expert in `waves[0]` is
            // already resident; any entries in `waves[0].loads` are strictly unused
            // piggybacked Identity-Slot tail experts overlapped with the GPU wave.
            let is_100pct_hit = waves.len() == 1
                && waves[0].loads.iter().all(|&(load_eid, _)| {
                    !waves[0]
                        .active_pairs
                        .iter()
                        .any(|&(act_eid, _)| act_eid == load_eid)
                });
            if is_100pct_hit {
                let tail_loads = &waves[0].loads;
                let tail_wait_epoch = if waves[0].requires_fence_before_load {
                    waves[0].wait_epoch
                } else {
                    0
                };
                if !tail_loads.is_empty() && !st.is_pread {
                    st.maybe_inject_io_fault()?;
                    let wait = st.pool.fence().io_wait_fence(tail_wait_epoch);
                    let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                    let ops = build_clover_layer_batch_ops(
                        &st.disk_index[pool_layer_idx],
                        layer_pool,
                        tail_loads,
                    )?;
                    let sub = match st.transport.submit_batch(&ops, wait, None) {
                        Ok(s) => s,
                        Err(err) => {
                            st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                            return Err(err.into());
                        }
                    };
                    in_flight_io = Some((sub, tail_loads));
                }

                let (slot_ids, _) = waves[0].remap_topk_ids(&st.topk_scratch, num_experts);
                let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                let w13_view = layer_pool.w13_weights_view();
                let w2_view = layer_pool.w2_view();

                // 100%-hit M == 1 shared-expert piggyback (zero `moe_plan_indirect_gemv`, zero scatter).
                let used_shared_piggyback = if batch == 1
                    && self.config.moe_intermediate_size
                        == self.config.shared_expert_intermediate_size
                    && slot_ids.len() == top_k
                    && !slot_ids.contains(&SLOT_ABSENT)
                {
                    if let (Some(shared), Some(scalar_buf)) = (&moe.shared, shared_scalar_buf) {
                        if let Some(shared_q4) = Self::try_shared_q4_weights(shared) {
                            if can_piggyback_moe_shared_q4_r1(
                                enc, w13_view, w2_view, shared_q4, &ws.moe_ws, slot_count, top_k,
                                h, inter,
                            ) {
                                let mut topk_weights = Vec::with_capacity(top_k);
                                let raw_w = &ws.moe_ws.topk_weights.as_bytes()[..top_k * 4];
                                for &chunk in raw_w.as_chunks::<4>().0 {
                                    topk_weights.push(f32::from_le_bytes(chunk));
                                }
                                let shared_logit = f32::from_le_bytes(
                                    scalar_buf.as_bytes()[..4].try_into().expect("4 bytes"),
                                );
                                encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                                    enc,
                                    x_buf,
                                    w13_view,
                                    w2_view,
                                    shared_q4,
                                    &mut ws.moe_ws,
                                    &slot_ids,
                                    &topk_weights,
                                    Some(shared_logit),
                                    slot_count,
                                    top_k,
                                    h,
                                    inter,
                                    MoeActivationKind::SwiGlu,
                                    Some(MoeCombineEpilogue::PlainOut(out_buf)),
                                )?;
                                st.pool.fence().signal_gpu_epoch(enc, waves[0].wave_epoch)?;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !used_shared_piggyback {
                    let mut topk_buf = ws.moe_ws.topk_ids.clone();
                    topk_buf.write_u32(&slot_ids)?;
                    if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                        encode_moe_indirect_gemv_w13_with_epilogue(
                            enc,
                            x_buf,
                            w13_view,
                            w2_view,
                            &ws.moe_ws,
                            batch,
                            slot_count,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            MoeCombineEpilogue::PlainOut(out_buf),
                        )?;
                    } else {
                        encode_moe_bucketed_gemm_w13_with_epilogue(
                            enc,
                            x_buf,
                            w13_view,
                            w2_view,
                            &ws.moe_ws,
                            batch,
                            slot_count,
                            top_k,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                            MoeCombineEpilogue::PlainOut(out_buf),
                        )?;
                    }
                    st.pool.fence().signal_gpu_epoch(enc, waves[0].wave_epoch)?;
                }

                // Finish and verify any piggybacked Identity-Slot tail loads before promotion.
                if let Some((sub, pending_loads)) = in_flight_io.take() {
                    if let Err(err) = sub.wait_until_completed() {
                        st.caches[pool_layer_idx].rollback_unverified_pairs(pending_loads);
                        return Err(err.into());
                    }
                } else if !tail_loads.is_empty() {
                    if tail_wait_epoch > 0 && st.pool.fence().completed_epoch() < tail_wait_epoch {
                        enc.flush_and_wait()?;
                    }
                    submit_and_wait_clover_wave(&mut st, pool_layer_idx, tail_loads, 0)?;
                }

                st.try_promote_layer(&self.device, pool_layer_idx);
                return Ok(used_shared_piggyback);
            }

            let mut expert_y_bf16: Option<bool> = None;
            let mut shared_folded_scalar: Option<Buffer> = None;

            // Async Wave-0 (+ shared expert) || Wave-1 MTLIO overlap (non-pread).
            if !st.is_pread
                && waves.len() >= 2
                && waves[0].loads.is_empty()
                && !waves[1].loads.is_empty()
            {
                let w1_wait_epoch = if waves[1].requires_fence_before_load {
                    waves[1].wait_epoch
                } else {
                    0
                };
                if w1_wait_epoch == 0 || st.pool.fence().completed_epoch() >= w1_wait_epoch {
                    st.maybe_inject_io_fault()?;
                    let wait = st.pool.fence().io_wait_fence(w1_wait_epoch);
                    let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                    let ops = build_clover_layer_batch_ops(
                        &st.disk_index[pool_layer_idx],
                        layer_pool,
                        &waves[1].loads,
                    )?;
                    let sub = match st.transport.submit_batch(&ops, wait, None) {
                        Ok(s) => s,
                        Err(err) => {
                            st.caches[pool_layer_idx].rollback_unverified_pairs(&waves[1].loads);
                            return Err(err.into());
                        }
                    };
                    in_flight_io = Some((sub, &waves[1].loads));
                }
            }

            for (wave_idx, wave) in waves.iter().enumerate() {
                if wave_idx == 1 {
                    if let Some((sub, pending_loads)) = in_flight_io.take() {
                        if let Err(err) = sub.wait_until_completed() {
                            st.caches[pool_layer_idx].rollback_unverified_pairs(pending_loads);
                            return Err(err.into());
                        }
                    } else if !wave.loads.is_empty() {
                        // Pread path (or wave-1 fence required GPU flush): ensure
                        // Wave-0 GPU work is committed before host pread / DMA wait.
                        let mut req_ep = if wave.requires_fence_before_load {
                            wave.wait_epoch
                        } else {
                            0
                        };
                        if st.is_pread {
                            req_ep = req_ep.max(waves[0].wave_epoch);
                        }
                        if req_ep > 0 && st.pool.fence().completed_epoch() < req_ep {
                            enc.flush_and_wait()?;
                            let done = st.pool.fence().completed_epoch().max(req_ep);
                            st.caches[pool_layer_idx].advance_completed_epoch(done);
                        }
                        submit_and_wait_clover_wave(&mut st, pool_layer_idx, &wave.loads, 0)?;
                    }
                } else if !wave.loads.is_empty() {
                    let mut required_gpu_epoch = 0u64;
                    if wave.requires_fence_before_load {
                        required_gpu_epoch = required_gpu_epoch.max(wave.wait_epoch);
                    }
                    if wave_idx >= 2 {
                        required_gpu_epoch = required_gpu_epoch.max(waves[wave_idx - 2].wave_epoch);
                    }
                    if required_gpu_epoch > 0
                        && st.pool.fence().completed_epoch() < required_gpu_epoch
                    {
                        enc.flush_and_wait()?;
                        let done = st.pool.fence().completed_epoch().max(required_gpu_epoch);
                        st.caches[pool_layer_idx].advance_completed_epoch(done);
                    }
                    let wait_ep = if !st.is_pread && wave.requires_fence_before_load {
                        wave.wait_epoch
                    } else {
                        0
                    };
                    submit_and_wait_clover_wave(&mut st, pool_layer_idx, &wave.loads, wait_ep)?;
                }

                let (w_slots, w_assign) = wave.remap_topk_ids(&st.topk_scratch, num_experts);
                st.stream_ws.write_wave_topk_ids(wave_idx, &w_slots)?;
                let ey = {
                    let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                    if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                        encode_moe_indirect_gemv_w13_wave(
                            enc,
                            st.stream_ws.wave_topk_buffer(wave_idx),
                            x_buf,
                            layer_pool.w13_weights_view(),
                            layer_pool.w2_view(),
                            &ws.moe_ws,
                            batch,
                            slot_count,
                            top_k,
                            w_assign,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                        )?
                    } else {
                        encode_moe_bucketed_gemm_w13_wave(
                            enc,
                            st.stream_ws.wave_topk_buffer(wave_idx),
                            x_buf,
                            layer_pool.w13_weights_view(),
                            layer_pool.w2_view(),
                            &ws.moe_ws,
                            batch,
                            slot_count,
                            top_k,
                            w_assign,
                            h,
                            inter,
                            MoeActivationKind::SwiGlu,
                        )?
                    }
                };
                expert_y_bf16 = Some(ey);
                if w_assign > 0 {
                    st.stream_ws.encode_scatter_wave_y(
                        enc,
                        st.stream_ws.wave_topk_buffer(wave_idx),
                        &ws.moe_ws.assign_to_grouped,
                        &ws.moe_ws.expert_y,
                        total_assign,
                        h,
                        ey,
                    )?;
                }
                st.pool.fence().signal_gpu_epoch(enc, wave.wave_epoch)?;

                // Overlap the entire shared expert with Wave-1 MTLIO DMA right
                // after Wave-0 routed hits.
                if allow_shared_overlap
                    && wave_idx == 0
                    && waves.len() >= 2
                    && shared_folded_scalar.is_none()
                {
                    if let Some(shared) = &moe.shared {
                        let scalar_buf = self.encode_shared_expert_into_buf(
                            enc,
                            ws,
                            shared,
                            batch,
                            cached_act,
                            shared_scalar_buf,
                        )?;
                        shared_folded_scalar = Some(scalar_buf);
                    }
                }
            }

            let ey_bf16 = expert_y_bf16.unwrap_or(false);
            encode_moe_combine_canonical(
                enc,
                &st.stream_ws.wave_expert_y,
                &st.stream_ws.identity_assign_to_grouped,
                batch,
                h,
                top_k,
                ey_bf16,
                MoeCombineEpilogue::PlainOut(out_buf),
            )?;

            let shared_handled = if let Some(scalar_buf) = shared_folded_scalar {
                encode_scalar_sigmoid_gate_add(
                    enc,
                    batch,
                    h,
                    out_buf,
                    &ws.shared_down,
                    &scalar_buf,
                )?;
                true
            } else {
                false
            };

            // Verified in-place Identity-Slot FullResident promotion: only after
            // every wave's `wait_until_completed() == Ok(())`.
            st.try_promote_layer(&self.device, pool_layer_idx);
            Ok(shared_handled)
        })();
        if let Err(err) = run_result {
            if let Some((sub, pending_loads)) = in_flight_io.take() {
                let _ = sub.wait_until_completed();
                st.caches[pool_layer_idx].rollback_unverified_pairs(pending_loads);
            }
            let gpu_ok = enc.flush_and_wait().is_ok();
            st.drain_and_rollback_pending_prefetch_on_error();
            st.reset_layer_cache_on_io_error(pool_layer_idx);
            if gpu_ok {
                st.release_all_pins_after_drain();
            } else {
                st.poisoned = true;
            }
            return Err(err);
        }
        run_result
    }

    // -----------------------------------------------------------------------
    // Misc workspace & dispatch helpers
    // -----------------------------------------------------------------------

    fn ensure_workspace_capacity(&self, rows: usize) -> Result<(), CloverModelError> {
        let mut ws = self.workspace.borrow_mut();
        if rows <= ws.max_rows {
            return Ok(());
        }
        let next_cap = rows.next_power_of_two().max(ws.max_rows * 2);
        let max_pages_per_lane = self.max_context.div_ceil(self.page_size).max(1) + 2;
        *ws = CloverWorkspace::allocate(&self.device, &self.config, next_cap, max_pages_per_lane)?;
        Ok(())
    }

    fn encode_gdn_ab_proj(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        w: &GpuLinearAttnWeights,
        rows: usize,
    ) -> Result<(Buffer, Buffer), CloverModelError> {
        let vh = self.config.linear_num_value_heads;
        let h = self.config.hidden_size;
        if rows == 1 {
            if let Some(ab_w) = &w.in_proj_ab_bf16 {
                encode_bf16_matmul_row_f32(enc, 1, 2 * vh, h, &ws.norm_x, ab_w, &ws.gate_ab)?;
                let a_view = ws.gate_ab.byte_slice(0, vh * size_of::<f32>())?;
                let b_view = ws
                    .gate_ab
                    .byte_slice(vh * size_of::<f32>(), vh * size_of::<f32>())?;
                return Ok((a_view, b_view));
            }
        } else if self.activation_format != ActivationFormat::Fp32 {
            if let (
                GpuLinearWeight::Bf16 { weight: a_w, .. },
                GpuLinearWeight::Bf16 { weight: b_w, .. },
            ) = (&w.in_proj_a, &w.in_proj_b)
            {
                encode_bf16_matmul_f32_mma(enc, rows, vh, h, &ws.norm_x, a_w, &ws.gate_a)?;
                encode_bf16_matmul_f32_mma(enc, rows, vh, h, &ws.norm_x, b_w, &ws.gate_b)?;
                return Ok((ws.gate_a.clone(), ws.gate_b.clone()));
            }
        }
        self.encode_linear_op(enc, ws, &ws.norm_x, &w.in_proj_a, &ws.gate_a, rows)?;
        self.encode_linear_op(enc, ws, &ws.norm_x, &w.in_proj_b, &ws.gate_b, rows)?;
        Ok((ws.gate_a.clone(), ws.gate_b.clone()))
    }

    fn lm_head_accepts_skinny(&self, rows: usize) -> bool {
        if !(2..=16).contains(&rows) {
            return false;
        }
        match &self.lm_head {
            GpuLinearWeight::AffineG64(a) if a.in_features.is_multiple_of(QUANT_GROUP_64) => {
                match a.bits {
                    QuantBits::Q8 => self.device.supports_q8_skinny_f16(),
                    QuantBits::Q4 => self.device.supports_skinny_qmm(),
                    QuantBits::Q5 | QuantBits::Q6 => false,
                }
            }
            _ => false,
        }
    }

    fn weight_accepts_raw_f16(
        &self,
        enc: &Encoder<'_>,
        weight: &GpuLinearWeight,
        rows: usize,
        zero_padded_rows: usize,
    ) -> bool {
        if rows < 2 || self.activation_format == ActivationFormat::Fp32 {
            return false;
        }
        let GpuLinearWeight::AffineG64(aff) = weight else {
            return false;
        };
        if !aff.in_features.is_multiple_of(QUANT_GROUP_64) {
            return false;
        }
        if rows > 32 && zero_padded_rows < q4_tensor_padded_rows(rows) {
            return false;
        }
        match aff.bits {
            QuantBits::Q4 => {
                enc.supports_tensor_matmul() && zero_padded_rows >= q4_tensor_padded_rows(rows)
            }
            QuantBits::Q5 => enc.supports_q5_tensor_matmul(),
            QuantBits::Q6 => enc.supports_q6_tensor_matmul(),
            QuantBits::Q8 => enc.supports_q8_tensor_matmul(),
        }
    }

    fn weight_accepts_skinny_f16(&self, weight: &GpuLinearWeight, rows: usize) -> bool {
        if !(2..=16).contains(&rows) || self.activation_format == ActivationFormat::Fp32 {
            return false;
        }
        match weight {
            GpuLinearWeight::AffineG64(a) if a.in_features.is_multiple_of(QUANT_GROUP_64) => {
                match a.bits {
                    QuantBits::Q8 => self.device.supports_q8_skinny_f16(),
                    QuantBits::Q4 => {
                        self.device.supports_skinny_qmm()
                            && a.in_features >= metal::nn::Q4_ROW_WIDTH
                    }
                    QuantBits::Q5 | QuantBits::Q6 => false,
                }
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_norm_and_cache(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        input_f32: &Buffer,
        gamma_1c: &Buffer,
        out_f32: &Buffer,
        rows: usize,
        width: usize,
        want_skinny_f16: bool,
    ) -> Result<CachedNormAct, CloverModelError> {
        let eps = self.config.rms_norm_eps;
        if self.activation_format == ActivationFormat::Fp32 || rows <= 1 {
            encode_rmsnorm(enc, input_f32, gamma_1c, out_f32, width, rows, eps)?;
            return Ok(CachedNormAct::F32Only);
        }
        let padded_rows = q4_tensor_padded_rows(rows);
        if enc.supports_tensor_matmul()
            && width.is_multiple_of(QUANT_GROUP_64)
            && self
                .device
                .max_threads_per_threadgroup(RMSNORM_BATCHED_F16_PADDED_KERNEL)
                .is_some()
            && ws.norm_f16.len() >= padded_rows * width * size_of::<u16>()
        {
            let raw = encode_rmsnorm_f16_padded_into(
                enc,
                input_f32,
                gamma_1c,
                &ws.norm_f16,
                Some(out_f32),
                rows,
                padded_rows,
                width,
                eps,
            )?;
            return Ok(CachedNormAct::RawF16(raw));
        }

        encode_rmsnorm(enc, input_f32, gamma_1c, out_f32, width, rows, eps)?;
        if want_skinny_f16
            && (2..=16).contains(&rows)
            && width.is_multiple_of(QUANT_GROUP_64)
            && (self.device.supports_q8_skinny_f16() || self.device.supports_skinny_qmm())
            && self
                .device
                .max_threads_per_threadgroup(SKINNY_F32_TO_F16_ROWSUMS_KERNEL)
                .is_some()
            && ws.norm_f16.len() >= skinny_padded_rows(rows) * width * size_of::<u16>()
            && ws.skinny_row_sums.len() >= skinny_row_sums_bytes(width)
        {
            let skinny = encode_skinny_f32_to_f16_rowsums_into(
                enc,
                rows,
                width,
                out_f32,
                &ws.norm_f16,
                &ws.skinny_row_sums,
            )?;
            return Ok(CachedNormAct::SkinnyF16(skinny));
        }
        Ok(CachedNormAct::F32Only)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_trunk_linear(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        input_f32: &Buffer,
        proj: &TrunkLinear,
        out: &Buffer,
        rows: usize,
        cached: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        if self.activation_format != ActivationFormat::Fp32 && rows > 32 {
            if let Some(planar) = &proj.planar {
                let in_features = planar.in_features();
                if enc.supports_w4a8_mxu() && in_features.is_multiple_of(QUANT_GROUP_64) {
                    let (out_features, _) = proj.weight.shape();
                    let linear_input = match cached {
                        CachedNormAct::RawF16(raw)
                            if raw.rows() == rows
                                && raw.cols() == in_features
                                && raw.zero_padded_rows() >= q4_tensor_padded_rows(rows) =>
                        {
                            LinearInput::RawF16(raw.clone())
                        }
                        _ => LinearInput::F32(F32Act::new(input_f32.clone(), rows, in_features)?),
                    };
                    let params = LinearParams::with_w4a8(
                        rows,
                        out_features,
                        in_features,
                        self.activation_format.uses_w4a8_prefill(),
                    );
                    encode_linear_typed(
                        enc,
                        params,
                        linear_input,
                        planar.as_linear_weight(),
                        out,
                        ws.linear_scratch(self.activation_format),
                    )?;
                    return Ok(());
                }
            }
        }
        self.encode_linear_op_cached(enc, ws, input_f32, &proj.weight, out, rows, cached)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_affine_op(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        input: &Buffer,
        weight: &GpuAffineWeight,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), CloverModelError> {
        let linear_w = match weight.bits {
            QuantBits::Q4 => LinearWeight::Q4G64 {
                packed: &weight.weight,
                scales: &weight.scales,
                biases: &weight.biases,
            },
            QuantBits::Q5 => LinearWeight::Q5G64 {
                packed: &weight.weight,
                scales: &weight.scales,
                biases: &weight.biases,
            },
            QuantBits::Q6 => LinearWeight::Q6G64 {
                packed: &weight.weight,
                scales: &weight.scales,
                biases: &weight.biases,
            },
            QuantBits::Q8 => LinearWeight::Q8G64 {
                packed: &weight.weight,
                scales: &weight.scales,
                biases: &weight.biases,
            },
        };
        let params = LinearParams::with_w4a8(
            rows,
            weight.out_features,
            weight.in_features,
            self.activation_format.uses_w4a8_prefill(),
        );
        encode_linear(
            enc,
            params,
            input,
            linear_w,
            out,
            ws.linear_scratch(self.activation_format),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_op_cached(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        input: &Buffer,
        weight: &GpuLinearWeight,
        out: &Buffer,
        rows: usize,
        cached: &CachedNormAct,
    ) -> Result<(), CloverModelError> {
        if self.activation_format == ActivationFormat::Fp32 {
            return self.encode_linear_op(enc, ws, input, weight, out, rows);
        }
        let (out_features, in_features) = weight.shape();
        let params = LinearParams::with_w4a8(
            rows,
            out_features,
            in_features,
            self.activation_format.uses_w4a8_prefill(),
        );
        match cached {
            CachedNormAct::RawF16(raw)
                if raw.rows() == rows
                    && raw.cols() == in_features
                    && self.weight_accepts_raw_f16(enc, weight, rows, raw.zero_padded_rows()) =>
            {
                encode_linear_typed(
                    enc,
                    params,
                    LinearInput::RawF16(raw.clone()),
                    as_linear_weight(weight),
                    out,
                    ws.linear_scratch(self.activation_format),
                )?;
                Ok(())
            }
            CachedNormAct::SkinnyF16(skinny)
                if skinny.rows() == rows
                    && skinny.cols() == in_features
                    && self.weight_accepts_skinny_f16(weight, rows) =>
            {
                encode_linear_typed(
                    enc,
                    params,
                    LinearInput::SkinnyF16(skinny.clone()),
                    as_linear_weight(weight),
                    out,
                    ws.linear_scratch(self.activation_format),
                )?;
                Ok(())
            }
            _ => self.encode_linear_op(enc, ws, input, weight, out, rows),
        }
    }

    fn encode_linear_op(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        input: &Buffer,
        weight: &GpuLinearWeight,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), CloverModelError> {
        let (out_features, in_features) = weight.shape();
        if self.activation_format == ActivationFormat::Fp32 && rows >= 2 {
            match weight {
                GpuLinearWeight::Bf16 { weight: w_bf16, .. } => {
                    encode_bf16_matmul_row(
                        enc,
                        rows,
                        out_features,
                        in_features,
                        input,
                        w_bf16,
                        out,
                    )?;
                    return Ok(());
                }
                GpuLinearWeight::AffineG64(_) => {
                    // On Apple8 (`HardwareTier::HalfMma`), `encode_linear` routes multi-row
                    // `AffineG64` into FP16-operand `q4_matmul_mma_half` even with empty scratch.
                    // Dispatch per-row FP32 GEMV (`rows = 1`) so `--activation-format fp32`
                    // preserves exact FP32 activation parity across all hardware tiers.
                    let in_row_bytes = in_features * size_of::<f32>();
                    let out_row_bytes = out_features * size_of::<f32>();
                    let params = LinearParams::with_w4a8(1, out_features, in_features, false);
                    let lw = as_linear_weight(weight);
                    for r in 0..rows {
                        let in_v = input.byte_slice(r * in_row_bytes, in_row_bytes)?;
                        let out_v = out.byte_slice(r * out_row_bytes, out_row_bytes)?;
                        encode_linear(enc, params, &in_v, lw, &out_v, LinearScratch::new())?;
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        let params = LinearParams::with_w4a8(
            rows,
            out_features,
            in_features,
            self.activation_format.uses_w4a8_prefill(),
        );
        encode_linear(
            enc,
            params,
            input,
            as_linear_weight(weight),
            out,
            ws.linear_scratch(self.activation_format),
        )?;
        Ok(())
    }

    fn encode_final_logits(
        &self,
        enc: &Encoder<'_>,
        ws: &CloverWorkspace,
        total_rows: usize,
        mode: CloverLogitMode,
        last_rows: &[usize],
    ) -> Result<usize, CloverModelError> {
        let h = self.config.hidden_size;
        match mode {
            CloverLogitMode::None => Ok(0),
            CloverLogitMode::AllRows => {
                let lm_act = self.encode_trunk_norm_and_cache(
                    enc,
                    ws,
                    &ws.hidden,
                    &self.final_norm_1c,
                    &ws.final_norm_out,
                    total_rows,
                    h,
                    self.lm_head_accepts_skinny(total_rows),
                )?;
                self.encode_linear_op_cached(
                    enc,
                    ws,
                    &ws.final_norm_out,
                    &self.lm_head,
                    &ws.logits_buf,
                    total_rows,
                    &lm_act,
                )?;
                Ok(total_rows)
            }
            CloverLogitMode::LastRowPerLane => {
                for (dst_r, &src_r) in last_rows.iter().enumerate() {
                    encode_gdn_copy_f32_offsets(
                        enc,
                        &ws.hidden,
                        src_r * h * size_of::<f32>(),
                        &ws.final_norm_in,
                        dst_r * h * size_of::<f32>(),
                        h,
                    )?;
                }
                let out_rows = last_rows.len();
                let lm_act = self.encode_trunk_norm_and_cache(
                    enc,
                    ws,
                    &ws.final_norm_in,
                    &self.final_norm_1c,
                    &ws.final_norm_out,
                    out_rows,
                    h,
                    self.lm_head_accepts_skinny(out_rows),
                )?;
                self.encode_linear_op_cached(
                    enc,
                    ws,
                    &ws.final_norm_out,
                    &self.lm_head,
                    &ws.logits_buf,
                    out_rows,
                    &lm_act,
                )?;
                Ok(out_rows)
            }
        }
    }

    fn populate_ar_batch_descriptors(
        &self,
        ws: &mut CloverWorkspace,
        lanes: &[CloverArLane<'_>],
        start_positions: &[usize],
    ) -> Result<usize, CloverModelError> {
        let num_lanes = lanes.len();
        let stride = lanes
            .iter()
            .map(|l| l.session.pages.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut pt_words = vec![0u32; num_lanes * stride];
        let mut desc_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
        for (l, lane) in lanes.iter().enumerate() {
            for (p_idx, page) in lane.session.pages.iter().enumerate() {
                pt_words[l * stride + p_idx] = page.slot_id();
            }
            let pos = start_positions[l] as u32;
            let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
            let mut anc = [0u32; MULTIROW_MAX_Q_LEN];
            depths[0] = 0;
            anc[0] = 1;
            let desc = PagedBatchLaneDesc {
                row_offset: l as u32,
                rows: 1,
                token_base: pos,
                rotary_angle: pos,
                splits: 1,
                chunk: 0,
                partial_offset: 0,
                meta_offset: 0,
                depths,
                ancestor_masks: anc,
            };
            desc.push_words(&mut desc_words);
        }
        ws.batch_page_tables.write_u32(&pt_words)?;
        ws.batch_lanes_buf.write_u32(&desc_words)?;
        Ok(stride)
    }

    fn populate_tree_batch_descriptors(
        &self,
        ws: &mut CloverWorkspace,
        sessions: &mut [&CloverSession],
        lane_offsets: &[usize],
        lane_widths: &[usize],
        lane_start_pos: &[usize],
        bidirectional: bool,
    ) -> Result<BatchTreeAttnMeta, CloverModelError> {
        let num_lanes = sessions.len();
        let max_rows = lane_widths.iter().copied().max().unwrap_or(1);
        let page_table_stride = sessions
            .iter()
            .map(|s| s.pages.len())
            .max()
            .unwrap_or(1)
            .max(1);

        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let scale = (hd as f32).powf(-0.5);
        let ds = if hd >= 256 { 2 } else { 1 };
        let kernel = self
            .kv_pool
            .layout()
            .format
            .attention_multirow_batch_tree_kernel(ds);
        let max_threads = self
            .device
            .max_threads_per_threadgroup(kernel)
            .unwrap_or(512);

        let mut pt_words = vec![0u32; num_lanes * page_table_stride];
        let mut desc_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
        let mut max_splits = 1usize;
        let mut any_multi_split = false;
        let mut partial_cursor = 0usize;
        let mut meta_cursor = 0usize;

        let base_shape = AttentionShape::new(
            max_rows.max(2),
            qh,
            hd,
            kvh,
            lane_start_pos.iter().copied().max().unwrap_or(0),
            self.max_context,
            scale,
        )?;
        let base_plan = multirow_attn_plan(base_shape, max_threads)?;

        for l in 0..num_lanes {
            for (p_idx, page) in sessions[l].pages.iter().enumerate() {
                pt_words[l * page_table_stride + p_idx] = page.slot_id();
            }
            let width = lane_widths[l];
            let start_pos = lane_start_pos[l];
            let lane_shape = AttentionShape::new(
                width.max(2),
                qh,
                hd,
                kvh,
                start_pos,
                sessions[l].max_context,
                scale,
            )?;
            let lane_plan = multirow_attn_plan(lane_shape, max_threads)?;
            max_splits = max_splits.max(lane_plan.splits);
            if lane_plan.splits > 1 {
                any_multi_split = true;
            }

            let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
            let mut anc = [0u32; MULTIROW_MAX_Q_LEN];
            for t in 0..width {
                depths[t] = t as u32;
                anc[t] = if bidirectional {
                    (1u32 << width) - 1
                } else {
                    (1u32 << (t + 1)) - 1
                };
            }

            let desc = PagedBatchLaneDesc {
                row_offset: lane_offsets[l] as u32,
                rows: width as u32,
                token_base: start_pos as u32,
                rotary_angle: start_pos as u32,
                splits: lane_plan.splits as u32,
                chunk: lane_plan.chunk as u32,
                partial_offset: partial_cursor as u32,
                meta_offset: meta_cursor as u32,
                depths,
                ancestor_masks: anc,
            };
            desc.push_words(&mut desc_words);
            if lane_plan.splits > 1 {
                partial_cursor += lane_plan.partial_floats();
                meta_cursor += lane_plan.meta_floats();
            }
        }

        ws.batch_page_tables.write_u32(&pt_words)?;
        ws.batch_lanes_buf.write_u32(&desc_words)?;

        Ok(BatchTreeAttnMeta {
            page_table_stride,
            max_rows,
            max_splits,
            any_multi_split,
            plan: base_plan,
        })
    }
}

struct BatchTreeAttnMeta {
    page_table_stride: usize,
    max_rows: usize,
    max_splits: usize,
    any_multi_split: bool,
    plan: metal::kv_pool::PagedMultirowPlan,
}

// ---------------------------------------------------------------------------
// Weight upload & conversion helpers
// ---------------------------------------------------------------------------

fn upload_norm_1c(
    device: &Device,
    weights: &CloverWeights,
    meta: &TensorMeta,
) -> Result<Buffer, CloverModelError> {
    let mut vals = weights.read_tensor_f32(meta)?;
    if weights.norm_weight_centering_for_tensor(&meta.name) == NormWeightCentering::ZeroCentered {
        for v in &mut vals {
            *v += 1.0;
        }
    }
    let mut bytes = Vec::with_capacity(vals.len() * size_of::<f32>());
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(device.buffer_from_bytes(&bytes)?)
}

fn moe_w13_is_q4(w13: &MoeW13Weights<'_>) -> bool {
    matches!(
        w13,
        MoeW13Weights::SplitAffine { bits: 4, .. }
            | MoeW13Weights::Interleaved(MoeExpertWeights::Affine { bits: 4, .. })
    )
}

fn moe_w13_is_affine(w13: &MoeW13Weights<'_>) -> bool {
    matches!(
        w13,
        MoeW13Weights::SplitAffine { .. }
            | MoeW13Weights::Interleaved(MoeExpertWeights::Affine { .. })
    )
}

struct LinearAffinePayload {
    bits: QuantBits,
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
}

fn prepare_linear_affine_bytes(
    ctx: &CloverUploadContext<'_>,
    spec: &LinearTensorSpec,
) -> Result<LinearAffinePayload, CloverModelError> {
    let LinearFormat::Affine {
        bits,
        group_size,
        scale_dtype,
    } = spec.format
    else {
        return Err(CloverModelError::InvalidState(format!(
            "expected affine weight format for {}",
            spec.module_key
        )));
    };
    let s_meta = spec
        .scales
        .as_ref()
        .ok_or_else(|| CloverWeightsError::MissingTensor {
            name: format!("{}.scales", spec.module_key),
        })?;
    let b_meta = spec
        .biases
        .as_ref()
        .ok_or_else(|| CloverWeightsError::MissingTensor {
            name: format!("{}.biases", spec.module_key),
        })?;
    let w_bytes = ctx.read_tensor_bytes(&spec.weight)?.into_owned();
    let s_raw = ctx.read_tensor_bytes(s_meta)?;
    let b_raw = ctx.read_tensor_bytes(b_meta)?;
    let (s_bf16, b_bf16) = match group_size {
        QUANT_GROUP_64 if scale_dtype == Dtype::Bf16 => (s_raw.into_owned(), b_raw.into_owned()),
        QUANT_GROUP_64 => (
            cast_metadata_to_bf16(&s_raw, scale_dtype, s_meta.elements())?,
            cast_metadata_to_bf16(&b_raw, scale_dtype, b_meta.elements())?,
        ),
        QUANT_GROUP_128 => {
            let groups_128 = spec.in_features / QUANT_GROUP_128;
            (
                expand_g128_metadata_to_g64_bf16(
                    &s_raw,
                    scale_dtype,
                    spec.out_features,
                    groups_128,
                )?,
                expand_g128_metadata_to_g64_bf16(
                    &b_raw,
                    scale_dtype,
                    spec.out_features,
                    groups_128,
                )?,
            )
        }
        other => {
            return Err(CloverModelError::Weights(
                CloverWeightsError::UnsupportedQuant {
                    name: spec.module_key.clone(),
                    reason: format!("GPU linear kernels support group_size 64 or 128, got {other}"),
                },
            ));
        }
    };
    Ok(LinearAffinePayload {
        bits,
        weight: w_bytes,
        scales: s_bf16,
        biases: b_bf16,
    })
}

fn upload_affine_group_stacked(
    ctx: &CloverUploadContext<'_>,
    specs: &[&LinearTensorSpec],
) -> Result<(Vec<GpuLinearWeight>, Option<GpuAffineWeight>), CloverModelError> {
    if specs.len() < 2 {
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            out.push(ctx.upload_linear(spec)?);
        }
        return Ok((out, None));
    }
    let first_fmt = specs[0].format;
    let first_in = specs[0].in_features;
    let all_matching_affine = matches!(
        first_fmt,
        LinearFormat::Affine {
            group_size: QUANT_GROUP_64 | QUANT_GROUP_128,
            ..
        }
    ) && specs
        .iter()
        .all(|s| s.format == first_fmt && s.in_features == first_in);

    if all_matching_affine {
        let mut pieces = Vec::with_capacity(specs.len());
        for spec in specs {
            pieces.push(prepare_linear_affine_bytes(ctx, spec)?);
        }
        let aligned_splits = pieces[..pieces.len() - 1].iter().all(|p| {
            p.weight.len().is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                && p.scales.len().is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
                && p.biases.len().is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
        });
        if aligned_splits {
            let bits = pieces[0].bits;
            let total_w: usize = pieces.iter().map(|p| p.weight.len()).sum();
            let total_s: usize = pieces.iter().map(|p| p.scales.len()).sum();
            let total_b: usize = pieces.iter().map(|p| p.biases.len()).sum();
            let mut w_cat = Vec::with_capacity(total_w);
            let mut s_cat = Vec::with_capacity(total_s);
            let mut b_cat = Vec::with_capacity(total_b);
            for p in &pieces {
                w_cat.extend_from_slice(&p.weight);
                s_cat.extend_from_slice(&p.scales);
                b_cat.extend_from_slice(&p.biases);
            }
            let w_buf = ctx.upload_bytes(&w_cat)?;
            let s_buf = ctx.upload_bytes(&s_cat)?;
            let b_buf = ctx.upload_bytes(&b_cat)?;
            drop(w_cat);
            drop(s_cat);
            drop(b_cat);

            let expanded = matches!(
                first_fmt,
                LinearFormat::Affine {
                    group_size: QUANT_GROUP_128,
                    ..
                }
            );
            let mut children = Vec::with_capacity(specs.len());
            let mut w_off = 0usize;
            let mut s_off = 0usize;
            let mut b_off = 0usize;
            let mut total_out = 0usize;
            for (spec, p) in specs.iter().zip(pieces.iter()) {
                children.push(GpuLinearWeight::AffineG64(GpuAffineWeight {
                    bits,
                    group_size: QUANT_GROUP_64,
                    out_features: spec.out_features,
                    in_features: first_in,
                    weight: w_buf.byte_slice(w_off, p.weight.len())?,
                    scales: s_buf.byte_slice(s_off, p.scales.len())?,
                    biases: b_buf.byte_slice(b_off, p.biases.len())?,
                    expanded_from_g128: expanded,
                }));
                w_off += p.weight.len();
                s_off += p.scales.len();
                b_off += p.biases.len();
                total_out += spec.out_features;
            }
            let stacked = GpuAffineWeight {
                bits,
                group_size: QUANT_GROUP_64,
                out_features: total_out,
                in_features: first_in,
                weight: w_buf,
                scales: s_buf,
                biases: b_buf,
                expanded_from_g128: expanded,
            };
            return Ok((children, Some(stacked)));
        }
    }

    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        out.push(ctx.upload_linear(spec)?);
    }
    Ok((out, None))
}

fn try_repack_trunk_linear<'a>(
    device: &'a Device,
    encoder: &mut Option<Encoder<'a>>,
    proj: &mut TrunkLinear,
    budget: &mut CloverPlanarBudget,
) -> Result<bool, CloverModelError> {
    let GpuLinearWeight::AffineG64(aff) = &proj.weight else {
        return Ok(false);
    };
    if !matches!(aff.bits, QuantBits::Q6 | QuantBits::Q8)
        || aff.out_features < 32
        || !aff.in_features.is_multiple_of(QUANT_GROUP_64)
    {
        return Ok(false);
    }
    let req_kernel = match aff.bits {
        QuantBits::Q6 => Q6_REPACK_PLANAR_G64_KERNEL,
        QuantBits::Q8 => Q8_REPACK_PLANAR_G64_KERNEL,
        _ => unreachable!(),
    };
    if device.max_threads_per_threadgroup(req_kernel).is_none() {
        return Ok(false);
    }
    let total_bytes = match aff.bits {
        QuantBits::Q6 => planar_q6_layout(aff.out_features, aff.in_features)?.total_bytes,
        QuantBits::Q8 => planar_q8_layout(aff.out_features, aff.in_features)?.total_bytes,
        _ => unreachable!(),
    };
    if !budget.try_reserve(device, total_bytes) {
        return Ok(false);
    }

    let storage = device.buffer_private(total_bytes)?;
    let planar = match aff.bits {
        QuantBits::Q6 => {
            let layout = planar_q6_layout(aff.out_features, aff.in_features)?;
            GpuPlanarWeight::Q6(PlanarQ6Weight::new(
                storage,
                layout.lo_offset,
                layout.hi_offset,
                layout.meta_offset,
                aff.out_features,
                aff.in_features,
            )?)
        }
        QuantBits::Q8 => {
            let layout = planar_q8_layout(aff.out_features, aff.in_features)?;
            GpuPlanarWeight::Q8(PlanarQ8Weight::new(
                storage,
                layout.plane_offset,
                layout.meta_offset,
                aff.out_features,
                aff.in_features,
            )?)
        }
        _ => unreachable!(),
    };

    if encoder.is_none() {
        *encoder = Some(device.encode()?);
    }
    let enc = encoder.as_ref().expect("initialized encoder");
    match &planar {
        GpuPlanarWeight::Q6(q6) => encode_q6_repack_planar_g64(
            enc,
            aff.out_features,
            aff.in_features,
            QUANT_GROUP_64,
            &aff.weight,
            &aff.scales,
            &aff.biases,
            q6,
        )?,
        GpuPlanarWeight::Q8(q8) => encode_q8_repack_planar_g64(
            enc,
            aff.out_features,
            aff.in_features,
            QUANT_GROUP_64,
            &aff.weight,
            &aff.scales,
            &aff.biases,
            q8,
        )?,
    }
    proj.planar = Some(planar);
    Ok(true)
}

fn repack_trunk_linears_planar(
    device: &Device,
    layers: &mut [GpuDecoderLayer],
) -> Result<(u64, bool), CloverModelError> {
    let mut budget = CloverPlanarBudget::from_device(device);
    let mut encoder: Option<Encoder<'_>> = None;
    let mut any_repacked = false;
    for layer in layers {
        match &mut layer.attn {
            GpuLayerAttnWeights::Linear { weights, .. } => {
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.in_proj_qkv,
                    &mut budget,
                )?;
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.in_proj_z,
                    &mut budget,
                )?;
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.out_proj,
                    &mut budget,
                )?;
            }
            GpuLayerAttnWeights::Full { weights, .. } => {
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.q_proj,
                    &mut budget,
                )?;
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.k_proj,
                    &mut budget,
                )?;
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.v_proj,
                    &mut budget,
                )?;
                any_repacked |= try_repack_trunk_linear(
                    device,
                    &mut encoder,
                    &mut weights.o_proj,
                    &mut budget,
                )?;
            }
        }
        if let Some(shared) = &mut layer.moe.shared {
            any_repacked |=
                try_repack_trunk_linear(device, &mut encoder, &mut shared.gate_proj, &mut budget)?;
            any_repacked |=
                try_repack_trunk_linear(device, &mut encoder, &mut shared.up_proj, &mut budget)?;
            any_repacked |=
                try_repack_trunk_linear(device, &mut encoder, &mut shared.down_proj, &mut budget)?;
        }
    }
    if let Some(enc) = encoder {
        enc.finish()?;
    }
    Ok((budget.allocated_bytes, any_repacked))
}

fn upload_bf16_pair_stacked(
    ctx: &CloverUploadContext<'_>,
    first: &LinearTensorSpec,
    second: &LinearTensorSpec,
    split_alignment: usize,
) -> Result<(GpuLinearWeight, GpuLinearWeight, Option<Buffer>), CloverModelError> {
    if matches!(first.format, LinearFormat::Bf16)
        && matches!(second.format, LinearFormat::Bf16)
        && first.in_features == second.in_features
    {
        let first_bytes = ctx.read_tensor_bytes(&first.weight)?;
        let second_bytes = ctx.read_tensor_bytes(&second.weight)?;
        if split_alignment == 0 || first_bytes.len().is_multiple_of(split_alignment) {
            let mut combined = Vec::with_capacity(first_bytes.len() + second_bytes.len());
            combined.extend_from_slice(&first_bytes);
            combined.extend_from_slice(&second_bytes);
            let stacked = ctx.upload_bytes(&combined)?;
            let first_w = GpuLinearWeight::Bf16 {
                out_features: first.out_features,
                in_features: first.in_features,
                weight: stacked.byte_slice(0, first_bytes.len())?,
            };
            let second_w = GpuLinearWeight::Bf16 {
                out_features: second.out_features,
                in_features: second.in_features,
                weight: stacked.byte_slice(first_bytes.len(), second_bytes.len())?,
            };
            return Ok((first_w, second_w, Some(stacked)));
        }
    }
    Ok((ctx.upload_linear(first)?, ctx.upload_linear(second)?, None))
}

fn upload_conv1d_bf16(
    device: &Device,
    ctx: &CloverUploadContext<'_>,
    meta: &TensorMeta,
) -> Result<Buffer, CloverModelError> {
    if meta.dtype == Dtype::Bf16 {
        return Ok(ctx.upload_raw(meta, WEIGHT_BUFFER_ALIGNMENT)?);
    }
    let raw = ctx.read_tensor_bytes(meta)?;
    let bf16 = cast_metadata_to_bf16(&raw, meta.dtype, meta.elements())?;
    Ok(device.buffer_from_bytes(&bf16)?)
}

fn upload_stacked_weight(
    device: &Device,
    ctx: &CloverUploadContext<'_>,
    spec: &StackedLinearSpec,
) -> Result<GpuStackedWeight, CloverModelError> {
    match spec.format {
        LinearFormat::Bf16 => Ok(GpuStackedWeight::Bf16 {
            weight: ctx.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?,
        }),
        LinearFormat::F32 => Ok(GpuStackedWeight::F32 {
            weight: ctx.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?,
        }),
        LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } => {
            let s_meta = spec
                .scales
                .as_ref()
                .ok_or_else(|| CloverWeightsError::MissingTensor {
                    name: format!("{}.scales", spec.module_key),
                })?;
            let b_meta = spec
                .biases
                .as_ref()
                .ok_or_else(|| CloverWeightsError::MissingTensor {
                    name: format!("{}.biases", spec.module_key),
                })?;
            let packed = ctx.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
            let total_rows = spec.num_experts * spec.out_features;
            let (scales, biases) = if group_size == QUANT_GROUP_64 && scale_dtype == Dtype::Bf16 {
                (
                    ctx.upload_raw(s_meta, SCALE_BUFFER_ALIGNMENT)?,
                    ctx.upload_raw(b_meta, SCALE_BUFFER_ALIGNMENT)?,
                )
            } else if group_size == QUANT_GROUP_64 {
                let sr = ctx.read_tensor_bytes(s_meta)?;
                let br = ctx.read_tensor_bytes(b_meta)?;
                (
                    device.buffer_from_bytes(&cast_metadata_to_bf16(
                        &sr,
                        scale_dtype,
                        s_meta.elements(),
                    )?)?,
                    device.buffer_from_bytes(&cast_metadata_to_bf16(
                        &br,
                        scale_dtype,
                        b_meta.elements(),
                    )?)?,
                )
            } else {
                let g128 = spec.in_features / group_size;
                let sr = ctx.read_tensor_bytes(s_meta)?;
                let br = ctx.read_tensor_bytes(b_meta)?;
                (
                    device.buffer_from_bytes(&expand_g128_metadata_to_g64_bf16(
                        &sr,
                        scale_dtype,
                        total_rows,
                        g128,
                    )?)?,
                    device.buffer_from_bytes(&expand_g128_metadata_to_g64_bf16(
                        &br,
                        scale_dtype,
                        total_rows,
                        g128,
                    )?)?,
                )
            };
            Ok(GpuStackedWeight::AffineG64 {
                bits: bits.bits(),
                packed,
                scales,
                biases,
            })
        }
    }
}

fn split_halves_bytes(src: &[u8], num_experts: usize) -> (Vec<u8>, Vec<u8>) {
    let expert_bytes = src.len() / num_experts;
    let half = expert_bytes / 2;
    let mut gate = Vec::with_capacity(num_experts * half);
    let mut up = Vec::with_capacity(num_experts * half);
    for e in 0..num_experts {
        let base = e * expert_bytes;
        gate.extend_from_slice(&src[base..base + half]);
        up.extend_from_slice(&src[base + half..base + expert_bytes]);
    }
    (gate, up)
}

fn upload_resident_experts(
    device: &Device,
    weights: &CloverWeights,
    ctx: &CloverUploadContext<'_>,
    layout: &CloverMoeExpertLayout,
    config: &CloverMoeConfig,
) -> Result<GpuRoutedExperts, CloverModelError> {
    match layout {
        CloverMoeExpertLayout::SwitchMlp { gate, up, down } => {
            Ok(GpuRoutedExperts::ResidentSplit {
                gate: upload_stacked_weight(device, ctx, gate)?,
                up: upload_stacked_weight(device, ctx, up)?,
                down: upload_stacked_weight(device, ctx, down)?,
            })
        }
        CloverMoeExpertLayout::FusedGateUp {
            gate_up,
            down,
            split_mode,
        } => {
            let down_gpu = upload_stacked_weight(device, ctx, down)?;
            match split_mode {
                GateUpSplitMode::Interleaved => Ok(GpuRoutedExperts::ResidentInterleaved {
                    gate_up: upload_stacked_weight(device, ctx, gate_up)?,
                    down: down_gpu,
                }),
                GateUpSplitMode::SplitHalves => {
                    let e = gate_up.num_experts;
                    match gate_up.format {
                        LinearFormat::Bf16 => {
                            let raw = ctx.read_tensor_bytes(&gate_up.weight)?;
                            let (gb, ub) = split_halves_bytes(&raw, e);
                            Ok(GpuRoutedExperts::ResidentSplit {
                                gate: GpuStackedWeight::Bf16 {
                                    weight: device.buffer_from_bytes(&gb)?,
                                },
                                up: GpuStackedWeight::Bf16 {
                                    weight: device.buffer_from_bytes(&ub)?,
                                },
                                down: down_gpu,
                            })
                        }
                        LinearFormat::F32 => {
                            let raw = ctx.read_tensor_bytes(&gate_up.weight)?;
                            let (gb, ub) = split_halves_bytes(&raw, e);
                            Ok(GpuRoutedExperts::ResidentSplit {
                                gate: GpuStackedWeight::F32 {
                                    weight: device.buffer_from_bytes(&gb)?,
                                },
                                up: GpuStackedWeight::F32 {
                                    weight: device.buffer_from_bytes(&ub)?,
                                },
                                down: down_gpu,
                            })
                        }
                        LinearFormat::Affine {
                            bits,
                            group_size,
                            scale_dtype,
                        } => {
                            let s_meta = gate_up.scales.as_ref().ok_or_else(|| {
                                CloverWeightsError::MissingTensor {
                                    name: format!("{}.scales", gate_up.module_key),
                                }
                            })?;
                            let b_meta = gate_up.biases.as_ref().ok_or_else(|| {
                                CloverWeightsError::MissingTensor {
                                    name: format!("{}.biases", gate_up.module_key),
                                }
                            })?;
                            let raw_w = ctx.read_tensor_bytes(&gate_up.weight)?;
                            let (gw, uw) = split_halves_bytes(&raw_w, e);
                            let raw_s = ctx.read_tensor_bytes(s_meta)?;
                            let raw_b = ctx.read_tensor_bytes(b_meta)?;
                            let total_rows = e * gate_up.out_features;
                            let (s_bf16, b_bf16) = if group_size == QUANT_GROUP_64 {
                                (
                                    cast_metadata_to_bf16(&raw_s, scale_dtype, s_meta.elements())?,
                                    cast_metadata_to_bf16(&raw_b, scale_dtype, b_meta.elements())?,
                                )
                            } else {
                                let g128 = gate_up.in_features / group_size;
                                (
                                    expand_g128_metadata_to_g64_bf16(
                                        &raw_s,
                                        scale_dtype,
                                        total_rows,
                                        g128,
                                    )?,
                                    expand_g128_metadata_to_g64_bf16(
                                        &raw_b,
                                        scale_dtype,
                                        total_rows,
                                        g128,
                                    )?,
                                )
                            };
                            let (gs, us) = split_halves_bytes(&s_bf16, e);
                            let (gb, ub) = split_halves_bytes(&b_bf16, e);
                            Ok(GpuRoutedExperts::ResidentSplit {
                                gate: GpuStackedWeight::AffineG64 {
                                    bits: bits.bits(),
                                    packed: device.buffer_from_bytes(&gw)?,
                                    scales: device.buffer_from_bytes(&gs)?,
                                    biases: device.buffer_from_bytes(&gb)?,
                                },
                                up: GpuStackedWeight::AffineG64 {
                                    bits: bits.bits(),
                                    packed: device.buffer_from_bytes(&uw)?,
                                    scales: device.buffer_from_bytes(&us)?,
                                    biases: device.buffer_from_bytes(&ub)?,
                                },
                                down: down_gpu,
                            })
                        }
                    }
                }
            }
        }
        CloverMoeExpertLayout::PerExpert { gate, up, down } => {
            let e = config.num_experts;
            let first_fmt = gate[0].format;
            match first_fmt {
                LinearFormat::Bf16 | LinearFormat::F32 => {
                    let mut gb = Vec::new();
                    let mut ub = Vec::new();
                    let mut db = Vec::new();
                    for idx in 0..e {
                        gb.extend_from_slice(&weights.read_tensor_bytes(&gate[idx].weight)?);
                        ub.extend_from_slice(&weights.read_tensor_bytes(&up[idx].weight)?);
                        db.extend_from_slice(&weights.read_tensor_bytes(&down[idx].weight)?);
                    }
                    let wrap = |bytes: Vec<u8>| -> Result<GpuStackedWeight, CloverModelError> {
                        let buf = device.buffer_from_bytes(&bytes)?;
                        Ok(if first_fmt == LinearFormat::Bf16 {
                            GpuStackedWeight::Bf16 { weight: buf }
                        } else {
                            GpuStackedWeight::F32 { weight: buf }
                        })
                    };
                    Ok(GpuRoutedExperts::ResidentSplit {
                        gate: wrap(gb)?,
                        up: wrap(ub)?,
                        down: wrap(db)?,
                    })
                }
                LinearFormat::Affine { bits, .. } => {
                    let mut gp = Vec::new();
                    let mut gs = Vec::new();
                    let mut gb = Vec::new();
                    let mut up_p = Vec::new();
                    let mut up_s = Vec::new();
                    let mut up_b = Vec::new();
                    let mut dp = Vec::new();
                    let mut ds = Vec::new();
                    let mut db = Vec::new();
                    for idx in 0..e {
                        let lg = weights.load_linear_g64_bytes(&gate[idx])?;
                        let lu = weights.load_linear_g64_bytes(&up[idx])?;
                        let ld = weights.load_linear_g64_bytes(&down[idx])?;
                        if let crate::weights::LoadedLinearBytes::AffineG64 {
                            weight,
                            scales_bf16,
                            biases_bf16,
                            ..
                        } = lg
                        {
                            gp.extend_from_slice(&weight);
                            gs.extend_from_slice(&scales_bf16);
                            gb.extend_from_slice(&biases_bf16);
                        }
                        if let crate::weights::LoadedLinearBytes::AffineG64 {
                            weight,
                            scales_bf16,
                            biases_bf16,
                            ..
                        } = lu
                        {
                            up_p.extend_from_slice(&weight);
                            up_s.extend_from_slice(&scales_bf16);
                            up_b.extend_from_slice(&biases_bf16);
                        }
                        if let crate::weights::LoadedLinearBytes::AffineG64 {
                            weight,
                            scales_bf16,
                            biases_bf16,
                            ..
                        } = ld
                        {
                            dp.extend_from_slice(&weight);
                            ds.extend_from_slice(&scales_bf16);
                            db.extend_from_slice(&biases_bf16);
                        }
                    }
                    Ok(GpuRoutedExperts::ResidentSplit {
                        gate: GpuStackedWeight::AffineG64 {
                            bits: bits.bits(),
                            packed: device.buffer_from_bytes(&gp)?,
                            scales: device.buffer_from_bytes(&gs)?,
                            biases: device.buffer_from_bytes(&gb)?,
                        },
                        up: GpuStackedWeight::AffineG64 {
                            bits: bits.bits(),
                            packed: device.buffer_from_bytes(&up_p)?,
                            scales: device.buffer_from_bytes(&up_s)?,
                            biases: device.buffer_from_bytes(&up_b)?,
                        },
                        down: GpuStackedWeight::AffineG64 {
                            bits: bits.bits(),
                            packed: device.buffer_from_bytes(&dp)?,
                            scales: device.buffer_from_bytes(&ds)?,
                            biases: device.buffer_from_bytes(&db)?,
                        },
                    })
                }
            }
        }
    }
}

fn build_split_w13<'a>(
    gate: &'a GpuStackedWeight,
    up: &'a GpuStackedWeight,
) -> Result<MoeW13Weights<'a>, CloverModelError> {
    match (gate, up) {
        (GpuStackedWeight::Bf16 { weight: g }, GpuStackedWeight::Bf16 { weight: u }) => {
            Ok(MoeW13Weights::SplitBf16 { gate: g, up: u })
        }
        (GpuStackedWeight::F32 { weight: g }, GpuStackedWeight::F32 { weight: u }) => {
            Ok(MoeW13Weights::SplitF32 { gate: g, up: u })
        }
        (
            GpuStackedWeight::AffineG64 {
                bits: gb,
                packed: gp,
                scales: gs,
                biases: gbi,
            },
            GpuStackedWeight::AffineG64 {
                bits: ub,
                packed: up_p,
                scales: up_s,
                biases: up_bi,
            },
        ) if gb == ub => Ok(MoeW13Weights::SplitAffine {
            bits: *gb,
            gate_packed: gp,
            gate_scales: gs,
            gate_biases: gbi,
            up_packed: up_p,
            up_scales: up_s,
            up_biases: up_bi,
        }),
        _ => Err(CloverModelError::InvalidState(
            "mismatched gate/up stacked MoE weight formats".to_owned(),
        )),
    }
}

fn linear_format_to_embed_format(fmt: LinearFormat) -> EmbedWeightFormat {
    match fmt {
        LinearFormat::Bf16 => EmbedWeightFormat::Bf16,
        LinearFormat::F32 => EmbedWeightFormat::F32,
        LinearFormat::Affine { bits, .. } => match bits {
            QuantBits::Q4 => EmbedWeightFormat::Q4G64,
            QuantBits::Q5 => EmbedWeightFormat::Q5G64,
            QuantBits::Q6 => EmbedWeightFormat::Q6G64,
            QuantBits::Q8 => EmbedWeightFormat::Q8G64,
        },
    }
}

fn as_embed_weight(w: &GpuLinearWeight) -> EmbedWeight<'_> {
    match w {
        GpuLinearWeight::Bf16 { weight, .. } => EmbedWeight::Bf16 { table: weight },
        GpuLinearWeight::F32 { weight, .. } => EmbedWeight::F32 { table: weight },
        GpuLinearWeight::AffineG64(GpuAffineWeight {
            bits,
            weight,
            scales,
            biases,
            ..
        }) => match bits {
            QuantBits::Q4 => EmbedWeight::Q4G64 {
                packed: weight,
                scales,
                biases,
            },
            QuantBits::Q5 => EmbedWeight::Q5G64 {
                packed: weight,
                scales,
                biases,
            },
            QuantBits::Q6 => EmbedWeight::Q6G64 {
                packed: weight,
                scales,
                biases,
            },
            QuantBits::Q8 => EmbedWeight::Q8G64 {
                packed: weight,
                scales,
                biases,
            },
        },
    }
}

fn as_linear_weight(w: &GpuLinearWeight) -> LinearWeight<'_> {
    match w {
        GpuLinearWeight::Bf16 { weight, .. } => LinearWeight::Bf16 { weight },
        GpuLinearWeight::F32 { weight, .. } => LinearWeight::F32 { weight },
        GpuLinearWeight::AffineG64(GpuAffineWeight {
            bits,
            weight,
            scales,
            biases,
            ..
        }) => match bits {
            QuantBits::Q4 => LinearWeight::Q4G64 {
                packed: weight,
                scales,
                biases,
            },
            QuantBits::Q5 => LinearWeight::Q5G64 {
                packed: weight,
                scales,
                biases,
            },
            QuantBits::Q6 => LinearWeight::Q6G64 {
                packed: weight,
                scales,
                biases,
            },
            QuantBits::Q8 => LinearWeight::Q8G64 {
                packed: weight,
                scales,
                biases,
            },
        },
    }
}

fn linear_weight_bytes(w: &GpuLinearWeight) -> u64 {
    match w {
        GpuLinearWeight::Bf16 { weight, .. } | GpuLinearWeight::F32 { weight, .. } => {
            weight.len() as u64
        }
        GpuLinearWeight::AffineG64(aff) => {
            (aff.weight.len() + aff.scales.len() + aff.biases.len()) as u64
        }
    }
}

const fn align_up_256(bytes: usize) -> usize {
    (bytes + 255) & !255
}

fn gdn_wy_tensor_c64_workspace_bytes(
    max_tokens: usize,
    key_heads: usize,
    value_heads: usize,
) -> usize {
    if max_tokens == 0 {
        return 0;
    }
    const CHUNK: usize = 64;
    const STATE_W: usize = 128;
    let chunks = max_tokens.div_ceil(CHUNK);
    let q_pack = align_up_256(chunks * key_heads * CHUNK * STATE_W * size_of::<u16>());
    let qk = align_up_256(chunks * value_heads * CHUNK * CHUNK * size_of::<u16>());
    let g = align_up_256(chunks * value_heads * CHUNK * size_of::<f32>());
    3 * q_pack + 2 * qk + g
}

// ---------------------------------------------------------------------------
// GDN Metal glue helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn encode_gdn_gates(
    enc: &Encoder<'_>,
    a: &Buffer,
    b: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
    tokens: usize,
    v_heads: usize,
) -> Result<(), GpuError> {
    enc.bind(0, a);
    enc.bind(1, b);
    enc.bind(2, a_log);
    enc.bind(3, dt_bias);
    enc.bind(4, g_out);
    enc.bind(5, beta_out);
    enc.set_u32x2(6, [tokens as u32, v_heads as u32]);
    enc.dispatch("gdn_gates", tokens * v_heads, 1, 1)
}

fn encode_normalize_qk_buf(
    enc: &Encoder<'_>,
    conv_out: &Buffer,
    rows: usize,
    k_heads: usize,
    k_head_dim: usize,
    conv_dim: usize,
    key_total: usize,
) -> Result<(), GpuError> {
    enc.bind(0, conv_out);
    enc.bind_at(1, conv_out, key_total * size_of::<f32>());
    enc.set_u32x4(
        2,
        [
            rows as u32,
            k_heads as u32,
            k_head_dim as u32,
            conv_dim as u32,
        ],
    );
    enc.set_f32x2(3, [(k_head_dim as f32).powf(-0.5), GDN_QK_NORM_EPS]);
    enc.dispatch("normalize_qk", rows, k_heads, 1)
}

#[allow(clippy::too_many_arguments)]
fn encode_gdn_norm_gate(
    enc: &Encoder<'_>,
    y: &Buffer,
    z: &Buffer,
    norm_weight_1c: &Buffer,
    out: &Buffer,
    rows: usize,
    v_heads: usize,
    v_dim: usize,
    eps: f32,
) -> Result<(), GpuError> {
    enc.bind(0, y);
    enc.bind(1, z);
    enc.bind(2, norm_weight_1c);
    enc.bind(3, out);
    enc.set_u32x3(4, [rows as u32, v_heads as u32, v_dim as u32]);
    enc.set_f32(5, eps);
    enc.dispatch("gdn_norm_gate", rows, v_heads, 1)
}

// ---------------------------------------------------------------------------
// NVMe `MoeSlotPool` streaming helpers
// ---------------------------------------------------------------------------

fn split_disk_span_halves(
    span: DiskByteSpan,
) -> Result<(DiskByteSpan, DiskByteSpan), CloverModelError> {
    if !span.byte_len.is_multiple_of(2) {
        return Err(CloverModelError::InvalidState(format!(
            "split-halves span byte_len {} is odd",
            span.byte_len
        )));
    }
    let half = span.byte_len / 2;
    Ok((
        DiskByteSpan {
            shard_index: span.shard_index,
            file_offset: span.file_offset,
            byte_len: half,
        },
        DiskByteSpan {
            shard_index: span.shard_index,
            file_offset: span.file_offset + half as u64,
            byte_len: half,
        },
    ))
}

fn build_layer_disk_index(
    spec: &CloverMoeLayerStreamSpec,
    w13_is_split: bool,
) -> Result<CloverLayerDiskIndex, CloverModelError> {
    let affine_bits = match spec.precision {
        MoeSlotPrecision::Affine { bits, .. } => Some(bits),
        MoeSlotPrecision::Bf16 { .. } | MoeSlotPrecision::F32 { .. } => None,
    };

    let mut w13_gate_or_fused = Vec::with_capacity(spec.num_experts);
    let mut w13_up = Vec::with_capacity(spec.num_experts);
    let mut w2 = Vec::with_capacity(spec.num_experts);

    for sp in &spec.expert_spans {
        let down_set = build_span_set(affine_bits, sp.down, sp.down_scales, sp.down_biases)?;
        w2.push(down_set);

        if let (Some(g), Some(u)) = (sp.gate, sp.up) {
            let g_set = build_span_set(affine_bits, g, sp.gate_scales, sp.gate_biases)?;
            let u_set = build_span_set(affine_bits, u, sp.up_scales, sp.up_biases)?;
            w13_gate_or_fused.push(g_set);
            w13_up.push(Some(u_set));
        } else if let Some(gu) = sp.gate_up {
            if w13_is_split {
                let (gw, uw) = split_disk_span_halves(gu)?;
                let (gs, us) = match sp.gate_up_scales {
                    Some(s) => {
                        let (a, b) = split_disk_span_halves(s)?;
                        (Some(a), Some(b))
                    }
                    None => (None, None),
                };
                let (gb, ub) = match sp.gate_up_biases {
                    Some(b) => {
                        let (x, y) = split_disk_span_halves(b)?;
                        (Some(x), Some(y))
                    }
                    None => (None, None),
                };
                w13_gate_or_fused.push(build_span_set(affine_bits, gw, gs, gb)?);
                w13_up.push(Some(build_span_set(affine_bits, uw, us, ub)?));
            } else {
                w13_gate_or_fused.push(build_span_set(
                    affine_bits,
                    gu,
                    sp.gate_up_scales,
                    sp.gate_up_biases,
                )?);
                w13_up.push(None);
            }
        } else {
            return Err(CloverModelError::InvalidState(format!(
                "missing gate/up or gate_up disk spans for expert {}",
                sp.expert_idx
            )));
        }
    }

    Ok(CloverLayerDiskIndex {
        w13_is_split,
        bytes_per_expert: spec.bytes_per_expert,
        w13_gate_or_fused,
        w13_up,
        w2,
    })
}

fn build_span_set(
    affine_bits: Option<u32>,
    weight: DiskByteSpan,
    scales: Option<DiskByteSpan>,
    biases: Option<DiskByteSpan>,
) -> Result<StreamSpanSet, CloverModelError> {
    if let Some(bits) = affine_bits {
        let s = scales.ok_or_else(|| {
            CloverModelError::InvalidState("missing scales span for affine streamed expert".into())
        })?;
        let b = biases.ok_or_else(|| {
            CloverModelError::InvalidState("missing biases span for affine streamed expert".into())
        })?;
        Ok(StreamSpanSet::Affine {
            bits,
            packed: weight,
            scales: s,
            biases: b,
        })
    } else {
        Ok(StreamSpanSet::Dense { weight })
    }
}

fn push_slot_span_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    spans: StreamSpanSet,
    target: MoeSlotWriteTarget<'a>,
) -> Result<(), CloverModelError> {
    match (spans, target) {
        (
            StreamSpanSet::Affine {
                bits: sb,
                packed,
                scales,
                biases,
            },
            MoeSlotWriteTarget::Affine {
                bits: tb,
                packed: dst_p,
                packed_offset,
                packed_bytes,
                scales: dst_s,
                scales_offset,
                scales_bytes,
                biases: dst_b,
                biases_offset,
                biases_bytes,
            },
        ) => {
            if sb != tb
                || packed.byte_len != packed_bytes
                || scales.byte_len != scales_bytes
                || biases.byte_len != biases_bytes
            {
                return Err(CloverModelError::InvalidState(
                    "streamed affine expert byte lengths disagree with slot target".to_owned(),
                ));
            }
            for (sp, dst, off) in [
                (packed, dst_p, packed_offset),
                (scales, dst_s, scales_offset),
                (biases, dst_b, biases_offset),
            ] {
                ops.push(IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: sp.shard_index,
                        file_offset: sp.file_offset,
                        byte_len: sp.byte_len,
                        dst_offset: off,
                    },
                    dst,
                });
            }
            Ok(())
        }
        (
            StreamSpanSet::Dense { weight },
            MoeSlotWriteTarget::Dense {
                weight: dst_w,
                weight_offset,
                weight_bytes,
            },
        ) => {
            if weight.byte_len != weight_bytes {
                return Err(CloverModelError::InvalidState(
                    "streamed dense expert byte length disagrees with slot target".to_owned(),
                ));
            }
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: weight.shard_index,
                    file_offset: weight.file_offset,
                    byte_len: weight.byte_len,
                    dst_offset: weight_offset,
                },
                dst: dst_w,
            });
            Ok(())
        }
        _ => Err(CloverModelError::InvalidState(
            "streamed expert span / slot target precision mismatch".to_owned(),
        )),
    }
}

fn build_clover_layer_batch_ops<'a>(
    idx_meta: &CloverLayerDiskIndex,
    layer_pool: &'a MoeLayerSlotPool,
    loads: &[(u32, u32)],
) -> Result<Vec<IoBatchOp<'a>>, CloverModelError> {
    let ops_per_expert = if idx_meta.w13_is_split { 9 } else { 6 };
    let mut ops = Vec::with_capacity(loads.len() * ops_per_expert);
    for &(eid, dst_slot) in loads {
        let e = eid as usize;
        if idx_meta.w13_is_split {
            let up_sp = idx_meta.w13_up[e].ok_or_else(|| {
                CloverModelError::InvalidState("missing up span in split streamed MoE".into())
            })?;
            push_slot_span_ops(
                &mut ops,
                idx_meta.w13_gate_or_fused[e],
                layer_pool.w13_gate_slot_target(dst_slot as usize)?,
            )?;
            push_slot_span_ops(
                &mut ops,
                up_sp,
                layer_pool.w13_up_slot_target(dst_slot as usize)?,
            )?;
        } else {
            push_slot_span_ops(
                &mut ops,
                idx_meta.w13_gate_or_fused[e],
                layer_pool.w13_slot_target(dst_slot as usize)?,
            )?;
        }
        push_slot_span_ops(
            &mut ops,
            idx_meta.w2[e],
            layer_pool.w2_slot_target(dst_slot as usize)?,
        )?;
    }
    Ok(ops)
}

fn submit_and_wait_clover_wave(
    st: &mut CloverMoeStreamState,
    pool_layer_idx: usize,
    loads: &[(u32, u32)],
    wait_epoch: u64,
) -> Result<(), CloverModelError> {
    if loads.is_empty() {
        return Ok(());
    }
    let res: Result<(), CloverModelError> = (|| {
        st.maybe_inject_io_fault()?;
        let wait = if !st.is_pread && wait_epoch > 0 {
            st.pool.fence().io_wait_fence(wait_epoch)
        } else {
            None
        };
        let layer_pool = st.pool.layer(pool_layer_idx).expect("valid layer pool");
        let ops = build_clover_layer_batch_ops(&st.disk_index[pool_layer_idx], layer_pool, loads)?;
        let sub = st.transport.submit_batch(&ops, wait, None)?;
        sub.wait_until_completed()?;
        Ok(())
    })();
    if let Err(err) = res {
        st.caches[pool_layer_idx].rollback_unverified_pairs(loads);
        return Err(err);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Penalty, acceptance, sampling, and rollback commit helpers
// ---------------------------------------------------------------------------

fn validate_tokens(tokens: &[u32], vocab_size: usize) -> Result<(), CloverModelError> {
    for (idx, &tok) in tokens.iter().enumerate() {
        if (tok as usize) >= vocab_size {
            return Err(CloverModelError::InvalidShape {
                context: "tokens",
                detail: format!("token[{idx}] = {tok} >= vocab_size {vocab_size}"),
            });
        }
    }
    Ok(())
}

fn has_count_dependent_penalties(penalty: &CloverPenaltyState) -> bool {
    let p = penalty.params();
    p.frequency_penalty != 0.0 || p.presence_penalty != 0.0 || p.repetition_penalty != 1.0
}

fn build_draft_row_biases(
    penalty: &CloverPenaltyState,
    pending_token: u32,
    draft_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let p = penalty.params();
    let committed_len = penalty.committed_len();
    let vis_close = p
        .dllm_think_end_token_id
        .is_some_and(|id| id == pending_token);
    let think_allowed = p.dllm_think_end_bias != 0.0
        && p.thinking_enabled
        && !penalty.has_committed_think_end()
        && !vis_close;

    let mut stop_bias = vec![0.0f32; draft_len];
    let mut think_bias = vec![0.0f32; draft_len];
    for r in 0..draft_len {
        if p.dllm_length_penalty != 0.0 && !p.stop_token_ids.is_empty() {
            stop_bias[r] = CloverPenaltyState::ramp_value(
                committed_len,
                r,
                p.dllm_length_penalty_start,
                p.dllm_length_penalty_window,
                p.dllm_length_penalty,
            );
        }
        if think_allowed {
            think_bias[r] = CloverPenaltyState::ramp_value(
                committed_len,
                r,
                p.dllm_think_end_start,
                p.dllm_think_end_window,
                p.dllm_think_end_bias,
            );
        }
    }
    (stop_bias, think_bias)
}

fn build_verify_row_biases(
    penalty: &CloverPenaltyState,
    drafts: &[u32],
    width: usize,
) -> (Vec<f32>, Vec<f32>) {
    let p = penalty.params();
    let committed_len = penalty.committed_len();
    let mut stop_bias = vec![0.0f32; width];
    let mut think_bias = vec![0.0f32; width];
    let mut seen_close = penalty.has_committed_think_end();
    for r in 0..width {
        if r > 0 {
            if let Some(close_id) = p.dllm_think_end_token_id {
                if drafts.get(r - 1).copied() == Some(close_id) {
                    seen_close = true;
                }
            }
        }
        if p.dllm_length_penalty != 0.0 && !p.stop_token_ids.is_empty() {
            stop_bias[r] = CloverPenaltyState::ramp_value(
                committed_len,
                r,
                p.dllm_length_penalty_start,
                p.dllm_length_penalty_window,
                p.dllm_length_penalty,
            );
        }
        if p.dllm_think_end_bias != 0.0 && p.thinking_enabled && !seen_close {
            think_bias[r] = CloverPenaltyState::ramp_value(
                committed_len,
                r,
                p.dllm_think_end_start,
                p.dllm_think_end_window,
                p.dllm_think_end_bias,
            );
        }
    }
    (stop_bias, think_bias)
}

fn build_response_penalty_config<'a>(
    penalty: &'a CloverPenaltyState,
    vocab_size: usize,
    rows: usize,
    row_stop_bias: &'a [f32],
    row_think_bias: &'a [f32],
    banned_token_id: Option<u32>,
) -> ResponsePenaltyConfig<'a> {
    let p = penalty.params();
    ResponsePenaltyConfig {
        vocab_size,
        rows,
        frequency_penalty: p.frequency_penalty,
        presence_penalty: p.presence_penalty,
        repetition_penalty: p.repetition_penalty,
        stop_token_ids: &p.stop_token_ids,
        row_stop_bias,
        think_end_token_id: p.dllm_think_end_token_id,
        row_think_bias,
        banned_token_id,
    }
}

type HostVerifyEval = (usize, u32, u32, Vec<[f32; 4]>);

#[allow(clippy::too_many_arguments)]
fn evaluate_verify_lane_host(
    lane_logits: &[f32],
    vocab: usize,
    width: usize,
    drafts: &[u32],
    penalty: &CloverPenaltyState,
    spec: &CloverSpecConfig,
    sampling: CloverVerifySampling,
    draft_probs: Option<&[Vec<f32>]>,
) -> Result<HostVerifyEval, CloverModelError> {
    let mut row_stats = vec![[0.0f32; 4]; width];
    let mut raw_pass_mask = 0u32;

    match (spec.accept_mode, sampling) {
        (VerifyAcceptMode::Exact, CloverVerifySampling::Greedy) => {
            // Sequential host penalty tracking guarantees 100.0% lossless greedy parity with AR
            // even when frequency/presence/repetition penalties are active!
            let mut tmp_penalty = penalty.snapshot();
            let mut accepted = 0usize;
            let mut row = vec![0.0f32; vocab];
            for r in 0..width {
                row.copy_from_slice(&lane_logits[r * vocab..(r + 1) * vocab]);
                tmp_penalty.apply_to_row(&mut row, 0, false)?;
                let best = CloverPenaltyState::greedy_argmax(&row).unwrap_or(0);
                let (p_cand, entropy, threshold, max_l) =
                    row_entropy_stats(&row, drafts.get(r).copied(), spec);
                row_stats[r] = [p_cand, entropy, threshold, max_l];

                if r < drafts.len() && drafts[r] == best {
                    raw_pass_mask |= 1u32 << r;
                    accepted += 1;
                    tmp_penalty.record_committed(drafts[r]);
                } else {
                    return Ok((accepted, best, raw_pass_mask, row_stats));
                }
            }
            // All `draft_len` drafts accepted; row `width - 1` produces bonus `next_token`.
            row.copy_from_slice(&lane_logits[(width - 1) * vocab..width * vocab]);
            tmp_penalty.apply_to_row(&mut row, 0, false)?;
            let next_token = CloverPenaltyState::greedy_argmax(&row).unwrap_or(0);
            Ok((accepted, next_token, raw_pass_mask, row_stats))
        }
        (VerifyAcceptMode::Entropy, CloverVerifySampling::Greedy) => {
            let (stop_bias, think_bias) = build_verify_row_biases(penalty, drafts, width);
            let mut bests = vec![0u32; width];
            let mut prefix_alive = true;
            let mut accepted = 0usize;
            for r in 0..width {
                let mut row = lane_logits[r * vocab..(r + 1) * vocab].to_vec();
                apply_snapshot_penalties_with_biases(
                    penalty,
                    &mut row,
                    stop_bias[r],
                    think_bias[r],
                );
                let best = CloverPenaltyState::greedy_argmax(&row).unwrap_or(0);
                bests[r] = best;
                let (p_cand, entropy, threshold, max_l) =
                    row_entropy_stats(&row, drafts.get(r).copied(), spec);
                row_stats[r] = [p_cand, entropy, threshold, max_l];
                if r < drafts.len() {
                    if p_cand >= threshold {
                        raw_pass_mask |= 1u32 << r;
                        if prefix_alive {
                            accepted += 1;
                        }
                    } else {
                        prefix_alive = false;
                    }
                }
            }
            let next_token = bests[accepted.min(width - 1)];
            Ok((accepted, next_token, raw_pass_mask, row_stats))
        }
        (
            VerifyAcceptMode::Entropy,
            CloverVerifySampling::Stochastic {
                temperature,
                top_k,
                top_p,
                rng_seed,
            },
        ) => {
            let (stop_bias, think_bias) = build_verify_row_biases(penalty, drafts, width);
            let mut pen_rows = Vec::with_capacity(width);
            let mut prefix_alive = true;
            let mut accepted = 0usize;
            for r in 0..width {
                let mut row = lane_logits[r * vocab..(r + 1) * vocab].to_vec();
                apply_snapshot_penalties_with_biases(
                    penalty,
                    &mut row,
                    stop_bias[r],
                    think_bias[r],
                );
                let (p_cand, entropy, threshold, max_l) =
                    row_entropy_stats(&row, drafts.get(r).copied(), spec);
                row_stats[r] = [p_cand, entropy, threshold, max_l];
                if r < drafts.len() {
                    if p_cand >= threshold {
                        raw_pass_mask |= 1u32 << r;
                        if prefix_alive {
                            accepted += 1;
                        }
                    } else {
                        prefix_alive = false;
                    }
                }
                pen_rows.push(row);
            }
            let dist = filtered_softmax(
                &pen_rows[accepted.min(width - 1)],
                temperature,
                top_k,
                top_p,
            );
            let mut rng = SplitMix64::new(rng_seed);
            let next_token = sample_categorical(&dist, rng.next_f32());
            Ok((accepted, next_token, raw_pass_mask, row_stats))
        }
        (
            VerifyAcceptMode::Exact,
            CloverVerifySampling::Stochastic {
                temperature,
                top_k,
                top_p,
                rng_seed,
            },
        ) => {
            // Lossless speculative rejection sampling: accept d_r w.p. min(1, p_target(d_r) / q_draft(d_r));
            // on first rejection, sample from residual `norm(max(0, p_target - q_draft))`.
            let mut tmp_penalty = penalty.snapshot();
            let mut rng = SplitMix64::new(rng_seed);
            let mut accepted = 0usize;
            for r in 0..drafts.len() {
                let mut row = lane_logits[r * vocab..(r + 1) * vocab].to_vec();
                tmp_penalty.apply_to_row(&mut row, 0, false)?;
                let (p_cand, entropy, threshold, max_l) =
                    row_entropy_stats(&row, Some(drafts[r]), spec);
                row_stats[r] = [p_cand, entropy, threshold, max_l];

                let p_target = filtered_softmax(&row, temperature, top_k, top_p);
                let d = drafts[r] as usize;
                let p_d = p_target[d];
                let q_dist = draft_probs.and_then(|all| all.get(r));
                let q_d = q_dist.map_or(1.0f32, |q| q[d]);
                let accept_prob = if q_d <= 0.0 {
                    if p_d > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (p_d / q_d).min(1.0)
                };
                if rng.next_f32() < accept_prob {
                    raw_pass_mask |= 1u32 << r;
                    accepted += 1;
                    tmp_penalty.record_committed(drafts[r]);
                } else {
                    let residual = if let Some(q) = q_dist {
                        let mut diff = vec![0.0f32; vocab];
                        let mut sum = 0.0f64;
                        for i in 0..vocab {
                            let v = (p_target[i] - q[i]).max(0.0);
                            diff[i] = v;
                            sum += f64::from(v);
                        }
                        if sum > 0.0 {
                            let inv = (1.0 / sum) as f32;
                            for v in &mut diff {
                                *v *= inv;
                            }
                            diff
                        } else {
                            p_target
                        }
                    } else {
                        p_target
                    };
                    let next_token = sample_categorical(&residual, rng.next_f32());
                    return Ok((accepted, next_token, raw_pass_mask, row_stats));
                }
            }
            // All drafts accepted; sample bonus token from final row `width - 1`.
            let mut last_row = lane_logits[(width - 1) * vocab..width * vocab].to_vec();
            tmp_penalty.apply_to_row(&mut last_row, 0, false)?;
            let (p_cand, entropy, threshold, max_l) = row_entropy_stats(&last_row, None, spec);
            row_stats[width - 1] = [p_cand, entropy, threshold, max_l];
            let p_target = filtered_softmax(&last_row, temperature, top_k, top_p);
            let next_token = sample_categorical(&p_target, rng.next_f32());
            Ok((accepted, next_token, raw_pass_mask, row_stats))
        }
    }
}

fn apply_snapshot_penalties_with_biases(
    penalty: &CloverPenaltyState,
    logits: &mut [f32],
    stop_bias: f32,
    think_bias: f32,
) {
    let p = penalty.params();
    if !p.is_active() {
        return;
    }
    if p.frequency_penalty != 0.0 {
        for (i, c) in penalty.iter_counts() {
            if c > 0 {
                logits[i as usize] -= (c as f32) * p.frequency_penalty;
            }
        }
    }
    if p.presence_penalty != 0.0 {
        for (i, c) in penalty.iter_counts() {
            if c > 0 {
                logits[i as usize] -= p.presence_penalty;
            }
        }
    }
    if p.repetition_penalty != 1.0 {
        let rep = p.repetition_penalty;
        for (i, c) in penalty.iter_counts() {
            if c > 0 {
                let v = logits[i as usize];
                logits[i as usize] = if v < 0.0 { v * rep } else { v / rep };
            }
        }
    }
    if stop_bias != 0.0 {
        for &stop_id in &p.stop_token_ids {
            logits[stop_id as usize] += stop_bias;
        }
    }
    if think_bias != 0.0 {
        if let Some(close_id) = p.dllm_think_end_token_id {
            logits[close_id as usize] += think_bias;
        }
    }
}

fn row_entropy_stats(
    row: &[f32],
    cand: Option<u32>,
    spec: &CloverSpecConfig,
) -> (f32, f32, f32, f32) {
    let mut max_l = f32::NEG_INFINITY;
    for &v in row {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    let mut z = 0.0f64;
    let mut moment = 0.0f64;
    for &v in row {
        if v.is_finite() {
            let d = f64::from(v) - f64::from(max_l);
            let e = d.exp();
            z += e;
            moment += e * d;
        }
    }
    let entropy = if z > 0.0 {
        (z.ln() - moment / z).max(0.0) as f32
    } else {
        0.0
    };
    let threshold = spec
        .entropy_ratio
        .min(spec.entropy_delta * (-entropy).exp());
    let p_cand = match cand {
        Some(c) if (c as usize) < row.len() && row[c as usize].is_finite() && z > 0.0 => {
            ((f64::from(row[c as usize]) - f64::from(max_l)).exp() / z) as f32
        }
        _ => 0.0,
    };
    (p_cand, entropy, threshold, max_l)
}

fn commit_verify_lane(
    session: &mut CloverSession,
    penalty: &mut CloverPenaltyState,
    drafts: &[u32],
    accepted_count: usize,
    next_token: u32,
    raw_pass_mask: u32,
    row_stats: Vec<[f32; 4]>,
) -> Result<CloverVerifyOutcome, CloverModelError> {
    let k = accepted_count + 1;
    session.committed_len += k;
    session.truncate_unused_tail_pages()?;
    if session.batched8_deferred {
        session.gdn_pending_slot ^= 1;
    }
    session.pending_commit_count = k;

    let mut emitted_tokens = Vec::with_capacity(k);
    emitted_tokens.extend_from_slice(&drafts[..accepted_count]);
    emitted_tokens.push(next_token);
    penalty.record_committed_slice(&emitted_tokens);

    Ok(CloverVerifyOutcome {
        accepted_count,
        emitted_tokens,
        next_pending_token: next_token,
        raw_pass_mask,
        row_stats,
    })
}

fn filtered_softmax(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Vec<f32> {
    let temp = if temperature > 0.0 { temperature } else { 1.0 };
    let mut scaled: Vec<f32> = logits
        .iter()
        .map(|&v| {
            if v.is_nan() {
                f32::NEG_INFINITY
            } else {
                v / temp
            }
        })
        .collect();

    if top_k > 0 && top_k < scaled.len() {
        let mut sorted: Vec<f32> = scaled.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let cutoff = sorted[top_k - 1];
        for v in &mut scaled {
            if *v < cutoff {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    let mut order: Vec<usize> = (0..scaled.len()).collect();
    order.sort_by(|&a, &b| scaled[b].total_cmp(&scaled[a]).then_with(|| a.cmp(&b)));

    let max_v = scaled[order[0]];
    if !max_v.is_finite() {
        return vec![0.0f32; scaled.len()];
    }
    let mut probs = vec![0.0f64; scaled.len()];
    let mut sum = 0.0f64;
    for &idx in &order {
        if scaled[idx].is_finite() {
            let e = (f64::from(scaled[idx]) - f64::from(max_v)).exp();
            probs[idx] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut kept_sum = 0.0f64;
        for (rank, &idx) in order.iter().enumerate() {
            if rank > 0 && cum > f64::from(top_p) {
                probs[idx] = 0.0;
            } else {
                kept_sum += probs[idx];
            }
            cum += probs[idx];
        }
        if kept_sum > 0.0 {
            for p in &mut probs {
                *p /= kept_sum;
            }
        }
    }

    probs.into_iter().map(|p| p as f32).collect()
}

fn sample_categorical(probs: &[f32], u: f32) -> u32 {
    let mut acc = 0.0f64;
    let target = f64::from(u.clamp(0.0, 0.999_999_94));
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            acc += f64::from(p);
            if acc > target {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0xA076_1D64_78BD_642F,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

fn read_f32_prefix(buf: &Buffer, count: usize) -> Result<Vec<f32>, CloverModelError> {
    read_f32_slice(buf, 0, count)
}

fn read_f32_slice(
    buf: &Buffer,
    byte_offset: usize,
    count: usize,
) -> Result<Vec<f32>, CloverModelError> {
    let byte_len = count.checked_mul(size_of::<f32>()).ok_or_else(|| {
        CloverModelError::InvalidState(format!("f32 readback length overflow ({count} elems)"))
    })?;
    let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
        CloverModelError::InvalidState(format!(
            "f32 readback offset overflow ({byte_offset} + {byte_len})"
        ))
    })?;
    let raw = buf.as_bytes();
    let bytes = raw.get(byte_offset..end).ok_or_else(|| {
        CloverModelError::InvalidState(format!(
            "f32 readback slice [{byte_offset}..{end}) out of bounds for buffer len {}",
            raw.len()
        ))
    })?;
    let mut out = Vec::with_capacity(count);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn read_u32_prefix(buf: &Buffer, count: usize) -> Vec<u32> {
    let bytes = &buf.as_bytes()[..count * size_of::<u32>()];
    let mut out = Vec::with_capacity(count);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(chunk));
    }
    out
}

fn read_f32x4_prefix(buf: &Buffer, count: usize) -> Result<Vec<[f32; 4]>, CloverModelError> {
    let flat = read_f32_prefix(buf, count * 4)?;
    Ok(flat.as_chunks::<4>().0.to_vec())
}
