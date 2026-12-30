#![forbid(unsafe_code)]

//! 40-layer hybrid `mistral_large5` runtime on Metal GPU:
//! - 3-stream wide residual (`attention_wide_residual`, `ffn_wide_residual`,
//!   `shortcut_wide_residual`, `wide_residual_readout`, `0 B` cross-token state),
//! - 32 Rank-3 Gated DeltaProduct (GDP) linear-attention layers (`M = 1`
//!   decode + chunked `WY` prefill + transactional state snapshots),
//! - 8 NoPE Sparse-MQA + token-level DSA (`topk = 2048`) full-attention layers
//!   backed by `metal::kv_pool::KvPagePool` (`Bf16` and `Int8`),
//! - 28 Context-First Default-Lazy 512-expert `ClampedSquaredRelu` LatentMoE
//!   layers (`MoeLayerSlotPool::allocate_single`, multi-wave streaming down to
//!   `slots == top_k`, `Streamed -> FullResident` in-place promotion, and
//!   `ExpertHotsetTracker` hooks),
//! - Lazy 30-layer Pixtral vision (`ensure_vision_encoder`, `0 B` text-only),
//! - Lazy native 3-token MoE-MTP (`ensure_mtp`, exact GDP + MQA/DSA rollback),
//! - DFlash2 `block_readout` tap capture at configurable `target_layer_ids`,
//! - Versioned UMA + SSD Cold Tier state snapshot codec & teacher-forced NLL,
//! - Independent FP64/FP32 CPU reference oracle (`MistralLarge5CpuModel`).

use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

use blocks::gguf::GgmlType;
use blocks::moe_cache::{
    plan_moe_residency_context_first, ContextFirstResidencyInputs, ExpertHotsetProfile,
    ExpertResidencyPolicy, LayerExpertSpec, MoeCacheError, MoeLayerCache, StepPhase,
};
use blocks::{rms_norm_f64, NormWeightCentering};
use metal::kv_pool::{
    encode_cache_write_v_paged_strided, encode_cache_write_v_paged_strided_predicated,
    encode_rope_k_paged, encode_rope_k_paged_predicated, KvFormat, KvPagePool, KvPoolLayout,
    PhysicalPage, DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
};
use metal::nn::dsa::{
    encode_dsa_mqa_paged_hd256, encode_dsa_tok_k_norm_store,
    encode_dsa_tok_k_norm_store_predicated, encode_dsa_tok_layernorm,
    encode_dsa_tok_nope_score_and_select, required_dsa_kernels, DsaMqaPagedLaunch, DsaTokNopeShape,
    DEFAULT_DSA_TOK_MICRO_BATCH, DSA_MQA_PAGED_KERNELS,
};
use metal::nn::gdp::{
    encode_gdp_commit_state, encode_gdp_conv1d_silu, encode_gdp_conv1d_silu_predicated,
    encode_gdp_step, encode_gdp_step_predicated, encode_gdp_step_tree,
    encode_gdp_step_tree_predicated, encode_gdp_wy_prefill, required_gdp_kernels, GdpBuffers,
    GdpConv1dShape, GdpShape, MAX_GDP_TREE_NODES,
};
use metal::nn::loop_ops::{
    encode_add_f32, encode_moe_route_topk, encode_slice_cols_f32, MoeActivationKind,
    MoeExpertWeights, MoeGroupedWorkspace, MoeScoringKind, ADD_VEC4_F32_KERNEL, COPY_F32_KERNEL,
    COPY_VEC4_F32_KERNEL, MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, MOE_ROUTE_TOPK_E512_F32_KERNEL,
    MOE_SCAN_E512_KERNEL, SPLIT_ROWS_5WAY_F32_KERNEL,
};
use metal::nn::mla::{
    encode_transpose_gtd_to_tgd_f32, encode_transpose_tgd_to_gtd_f32,
    TRANSPOSE_GTD_TO_TGD_F32_KERNEL, TRANSPOSE_TGD_TO_GTD_F32_KERNEL,
};
use metal::nn::moe::{
    encode_ggml_moe_single_indirect_gemv_planned_combine, encode_ggml_moe_single_wave,
    encode_moe_combine_canonical, encode_moe_route_remap_plan_e512_ws,
    ggml_moe_gemv_tiles_per_expert, required_ggml_moe_kernels, GgmlMoeFormat, GgmlMoeWeightSlice,
    MoeCombineEpilogue, MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL,
};
use metal::nn::moe_pool::{
    encode_moe_scatter_wave_y, MoeLayerSlotPool, MoePoolBackingPolicy,
    MOE_SCATTER_WAVE_Y_F32_KERNEL,
};
use metal::nn::mxfp4::{
    clamped_squared_relu_f64, encode_moe_mxfp4_single_bucketed_mma_wave,
    encode_moe_mxfp4_single_bucketed_tensor_wave,
    encode_moe_mxfp4_single_indirect_gemv_planned_combine,
    encode_moe_mxfp4_single_indirect_gemv_wave, moe_mxfp4_w1_tiles_per_expert,
    moe_mxfp4_w2_combine_tiles_per_expert, required_mxfp4_kernels,
};
use metal::nn::relpos_prefill::{MoeTensorPrefillScratch, MOE_GATHER_X_HALF_KERNEL};
use metal::nn::state_codec::STATE_CODEC_KERNELS;
use metal::nn::wide_residual::{
    encode_wide_residual_read, encode_wide_residual_read_rmsnorm,
    encode_wide_residual_read_rmsnorm_to_f16, encode_wide_residual_write,
    encode_wide_residual_write_predicated, encode_wide_residual_write_read_rmsnorm,
    encode_wide_residual_write_read_rmsnorm_predicated, required_wide_residual_kernels,
    WideResidualShape, WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL,
};
use metal::nn::{
    encode_clamped_squared_relu_f32, encode_concat2_f32, encode_embed_gather,
    encode_embed_gather_copy_hidden_r1, encode_f32_to_f16_into, encode_gdn_copy_f32_offsets,
    encode_linear, encode_linear_typed, encode_q2_q8_draft_argmax_r1, encode_q2_q8_draft_argmax_r8,
    encode_rmsnorm, encode_skinny_f32_to_f16_rowsums_into, q4_tensor_padded_rows,
    required_embed_kernels, required_ggml_embed_kernels, required_ggml_linear_kernels,
    required_linear_kernels, skinny_padded_rows, skinny_row_sums_bytes, Buffer, Device,
    EmbedWeightFormat, Encoder, FlushCheckpoint, GgmlWeightFormat, GpuError, HardwareTier,
    LinearInput, LinearParams, LinearScratch, LinearWeight, Q2DraftLmHead, RawF16Act, SkinnyF16Act,
    WeightFormat, CLAMPED_SQUARED_RELU_F32_KERNEL, CONCAT2_F32_KERNEL,
    EMBED_GATHER_COPY_HIDDEN_KERNELS, F32_TO_F16_KERNEL, GDN_COPY_F32_KERNEL,
    Q2_DRAFT_LM_HEAD_KERNELS, Q6_SKINNY_F16_KERNELS, RMSNORM_KERNEL,
    SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
};

use crate::config::{
    FfnLayerType, MistralLarge5Config, MistralLarge5ConfigError, MistralLarge5LayerType,
};
use crate::vision::{
    required_pixtral_vision_kernels, MistralLarge5VisionEncoder, MistralLarge5VisionError,
    PixtralImageInput, PixtralPreparedImage,
};
use crate::weights::{
    bf16_to_f32, check_norm_centering_by_family, decode_bytes_to_f32, dequantize_affine_g64_to_f32,
    dequantize_mxfp4_to_f32, f16_to_f32, f32_slice_to_bytes, f32_to_f16_rne,
    ggml_type_to_weight_format, invert_gguf_hc_mix_weights, invert_gguf_hc_read_weights,
    invert_gguf_hc_write_weights, invert_gguf_ssm_a_weights, map_gguf_shard_zero_copy,
    unreorder_gguf_ssm_conv1d_weights, validate_nemochonk_text_norm_scale, ExpertBankFormat,
    ExpertBankSpans, ExpertDiskIndex, GpuLinearWeight, MappedMistralLarge5Weights,
    MistralLarge5GgufVocabularyDescriptor, MistralLarge5GgufWeights, MistralLarge5Weights,
    MistralLarge5WeightsError, NormCenteringReport, PersistentWeightTransport, QuantBits,
};

/// Kernel identifiers not individually re-exported as constants from `metal::nn`.
const ADD_F32_KERNEL: &str = "add_f32";
const MOE_ROUTE_TOPK_F32_KERNEL: &str = "moe_route_topk_f32";
const MOE_PLAN_INDIRECT_GEMV_KERNEL: &str = "moe_plan_indirect_gemv";
const MOE_HIST_EXPERTS_KERNEL: &str = "moe_hist_experts";
const MOE_SCAN_AND_EMIT_BUCKETS_KERNEL: &str = "moe_scan_and_emit_buckets";
const MOE_PLACE_TOKENS_KERNEL: &str = "moe_place_tokens";
const MOE_COMBINE_TOPK_F32_KERNEL: &str = "moe_combine_topk_f32";
const SAMPLE_ARGMAX_ROWS_PARTIAL_KERNEL: &str = "sample_argmax_rows_partial";
const SAMPLE_ARGMAX_ROWS_FINAL_KERNEL: &str = "sample_argmax_rows_final";
const SAMPLE_ARGMAX_TILES: usize = 64;
const SAMPLE_ARGMAX_LANES: usize = 256;

/// Maximum logit rows materialized in `ScratchArena::logits_buf` at once (`64` rows = `64 MiB`
/// at `vocab = 262,144`, bounding fixed wired scratch instead of `max_batch * vocab * 4 B`).
pub const MAX_LOGITS_CHUNK_ROWS: usize = 64;

/// Default maximum tokens per prefill chunk (`64` fallback for synthetic tests/planner;
/// resident serving computes geometry-derived `B_cold(E, top_k)`).
pub const DEFAULT_MAX_BATCH_TOKENS: usize = 64;

/// Managed UMA threshold (`48 GiB`) above which `B_scratch_cap` unlocks `2048`-row
/// sparse-MoE prefill chunks.
const LARGE_UMA_SCRATCH_THRESHOLD_BYTES: u64 = 48 * 1024 * 1024 * 1024;

/// Maximum per-row byte stride alignment (`4 * u32 = 16 B`) for batched `idx_key_counts`.
const KEY_COUNT_STRIDE_U32: usize = 4;

/// Maximum prefix GDP state checkpoints budgeted in out-of-pool prefix UMA reserve.
pub const MAX_PREFIX_GDP_CHECKPOINTS_RESERVE: usize = 16;

/// Round `val` up to a 64-token tile boundary and clamp within `[min_val, max_val]`.
pub fn clamp_align64(val: usize, min_val: usize, max_val: usize) -> usize {
    let aligned = val.max(1).div_ceil(64).saturating_mul(64);
    aligned.clamp(min_val, max_val.max(min_val))
}

/// Geometry-derived uncontended cold prefill chunk size:
/// `B_cold(E, top_k) = clamp_align64(ceil(32 * E / top_k), 512, B_scratch_cap)`
/// where `B_scratch_cap = 2048` when `managed_uma_bytes >= 48 GiB`, else `1024`.
pub fn compute_cold_prefill_chunk_tokens(
    num_experts: usize,
    top_k: usize,
    managed_uma_bytes: u64,
) -> usize {
    let b_scratch_cap = if managed_uma_bytes >= LARGE_UMA_SCRATCH_THRESHOLD_BYTES {
        2048
    } else {
        1024
    };
    let k = top_k.max(1);
    let raw = (32usize.saturating_mul(num_experts.max(1))).div_ceil(k);
    clamp_align64(raw, 512, b_scratch_cap)
}

/// Geometry-derived decode-contended prefill floor:
/// `B_contended_min(E, top_k) = clamp_align64(ceil(5 * E / top_k), 128, 512)`.
pub fn compute_contended_prefill_min_rows(num_experts: usize, top_k: usize) -> usize {
    let k = top_k.max(1);
    let raw = (5usize.saturating_mul(num_experts.max(1))).div_ceil(k);
    clamp_align64(raw, 128, 512)
}

/// Token-capacity-conserving UMA reserve breakdown for active lanes, native MTP,
/// and out-of-pool prefix snapshots (eliminating `KvPagePool` / DSA / MTP double-counting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MistralUmaConservedReserve {
    pub total_trunk_dsa_bytes: usize,
    pub extra_lanes_uma_bytes: usize,
    pub mtp_factor: usize,
    pub mtp_extra_dsa_bytes: usize,
    pub mtp_total_dsa_bytes: usize,
    pub planned_out_of_pool_prefix_bytes: usize,
}

/// Compute token-capacity-conserving UMA reserves bounded by physical `KvPagePool`
/// token capacity `t_pool_tokens` and `pool_factor`.
pub fn compute_conserved_uma_reserves(
    tc: &crate::config::MistralLarge5TextConfig,
    context: usize,
    max_concurrency: usize,
    t_pool_tokens: usize,
    pool_factor: usize,
    reserve_native_mtp: bool,
    requested_prefix_hot_bytes: usize,
) -> MistralUmaConservedReserve {
    let dsa_per_tok = tc.dsa_indexer_bytes_per_token();
    let lane0_trunk_dsa_bytes = context.min(t_pool_tokens).saturating_mul(dsa_per_tok);
    let total_trunk_dsa_bytes = max_concurrency
        .saturating_mul(context)
        .min(t_pool_tokens)
        .saturating_mul(dsa_per_tok);
    let extra_trunk_dsa_bytes = total_trunk_dsa_bytes.saturating_sub(lane0_trunk_dsa_bytes);
    let extra_lanes_uma_bytes = max_concurrency
        .saturating_sub(1)
        .saturating_mul(tc.total_gdp_state_bytes())
        .saturating_add(extra_trunk_dsa_bytes);

    let mtp_factor = max_concurrency.min(pool_factor.max(1)).max(1);
    let mtp_dsa_per_tok = tc.index_head_dim.saturating_mul(size_of::<u16>());
    let mtp_total_dsa_bytes = if reserve_native_mtp {
        mtp_factor
            .saturating_mul(context)
            .saturating_mul(mtp_dsa_per_tok)
    } else {
        0
    };
    let mtp_extra_dsa_bytes = if reserve_native_mtp {
        mtp_factor
            .saturating_sub(1)
            .saturating_mul(context)
            .saturating_mul(mtp_dsa_per_tok)
    } else {
        0
    };

    // Physical KV pages for hot prefix entries live inside `KvPagePool` (`Arc<PhysicalPage>`),
    // so only out-of-pool prefix snapshots (DSA keys + GDP checkpoints) need extra UMA reserve.
    let planned_out_of_pool_prefix_bytes = if requested_prefix_hot_bytes == 0 {
        0
    } else {
        let t_prefix_extra = t_pool_tokens.saturating_sub(context).min(context);
        let prefix_dsa_per_tok = dsa_per_tok.saturating_add(if reserve_native_mtp {
            mtp_dsa_per_tok
        } else {
            0
        });
        let out_of_pool_cap = t_prefix_extra
            .saturating_mul(prefix_dsa_per_tok)
            .saturating_add(
                MAX_PREFIX_GDP_CHECKPOINTS_RESERVE.saturating_mul(tc.total_gdp_state_bytes()),
            );
        requested_prefix_hot_bytes.min(out_of_pool_cap)
    };

    MistralUmaConservedReserve {
        total_trunk_dsa_bytes,
        extra_lanes_uma_bytes,
        mtp_factor,
        mtp_extra_dsa_bytes,
        mtp_total_dsa_bytes,
        planned_out_of_pool_prefix_bytes,
    }
}

/// Logit emission mode for cross-lane batched decode / MTP verify ([`MistralLarge5Model::forward_lanes_batched`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchedLogitMode {
    /// GPU greedy argmax for every token row across all lanes (`M * 4 B` host readback).
    GreedyAllRows,
    /// GPU greedy argmax for the final token row of each lane (`L * 4 B` host readback).
    GreedyLastRowPerLane,
    /// Full FP32 logits for every token row across all lanes (`[M, vocab_size]`).
    AllRows,
    /// Full FP32 logits for the final token row of each lane (`[L, vocab_size]`).
    LastRowPerLane,
    /// Compute `[M, vocab_size]` FP32 logits on GPU (`scratch.logits_buf`) and invoke
    /// the caller's in-CB GPU sampler tail with zero host logit readback.
    GpuOnlyAllRows,
    /// Compute `[L, vocab_size]` FP32 logits for each lane's final row on GPU
    /// (`scratch.logits_buf`) and invoke the caller's in-CB GPU sampler tail with
    /// zero host logit readback.
    GpuOnlyLastRowPerLane,
}

/// Per-lane slice descriptor passed to [`MistralLarge5Model::forward_lanes_batched`].
pub struct MistralDecodeLaneSlice<'a> {
    pub session: &'a mut MistralLarge5SessionState,
    pub tokens: &'a [u32],
    pub capture_gdp_tree_snaps: bool,
    pub capture_mtp_h_gpu: bool,
}

/// Per-lane outputs returned from [`MistralLarge5Model::forward_lanes_batched`].
#[derive(Debug, Clone)]
pub struct MistralBatchedStepOut {
    pub lane_greedy_tokens: Vec<Vec<u32>>,
    pub lane_logits: Vec<Vec<f32>>,
}

/// Default DFlash2 `block_readout` target capture layers for 40-layer `mistral_large5`.
pub const DEFAULT_DFLASH2_TARGET_LAYERS: [usize; 5] = [0, 10, 19, 29, 39];

/// Version tag embedded in serialized [`MistralLarge5SessionSnapshot`] byte payloads.
pub const STATE_CODEC_VERSION: u32 = 1;
const STATE_CODEC_MAGIC: [u8; 4] = *b"ML5S";
const STATE_META_CODEC_MAGIC: [u8; 4] = *b"ML5M";

/// Maximum host logit slice byte budget per `eval_nll` chunk (`64 MiB`).
const EVAL_NLL_MAX_LOGITS_BYTES: usize = 64 * 1024 * 1024;

/// Row capacity of the GPU-resident MTP pending hidden-state buffer
/// (`[MAX_GDP_TREE_NODES + 1, hidden_size]` FP32), avoiding GPU->CPU->GPU bounces
/// across speculative verify -> propose rounds.
const MTP_PENDING_H_GPU_CAP_ROWS: usize = MAX_GDP_TREE_NODES + 1;

/// Quantization group width for affine Q4/Q5/Q6/Q8 and 2-stage Q2G64 draft `lm_head`.
const QUANT_GROUP_64: usize = 64;

/// Physical bytes per 64-weight group for the 2-stage `Q2G64` draft `lm_head` shadow
/// (`16 B` packed 2-bit codes + `4 B` `half2(scale, bias)` = `20 B / 64 weights`).
const Q2_G64_BYTES_PER_GROUP: usize = 20;

/// Maximum verify batch width (`M in 2..=8`) that stages shared `RawF16Act` /
/// `SkinnyF16Act` activations once across sibling trunk projections.
const SHARED_SIBLING_MAX_ROWS: usize = 8;

/// GPU-direct DFlash2 `block_readout` tap destination buffers (`[tokens, hidden_size]` FP32),
/// avoiding mandatory CPU readbacks when running DFlash2 verification in `T8`.
#[derive(Clone, Copy)]
pub struct MistralLarge5GpuTapTarget<'a> {
    pub target_layer_ids: &'a [usize],
    pub dst_buffers: &'a [&'a Buffer],
}

/// Output of non-destructive GPU speculative verification (`verify_tree_tokens`) before
/// calling [`MistralLarge5Model::commit_tree_state`].
#[derive(Debug, Clone)]
pub struct MistralLarge5TreeVerifyOut {
    pub logits: Vec<f32>,
    pub greedy_tokens: Vec<u32>,
    pub all_hiddens: Vec<f32>,
    pub pre_position: usize,
    pub num_nodes: usize,
}

/// Logit emission mode for a forward step.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum LogitMode {
    /// Compute FP32 logits for the final token row only (`[vocab_size]`).
    #[default]
    LastRow,
    /// Compute FP32 logits for every token in the chunk (`[tokens * vocab_size]`).
    AllRows,
    /// Compute GPU argmax for the final token row only (`4 B` host readback).
    GreedyLastRow,
    /// Compute GPU argmax for every token in the chunk (`tokens * 4 B` host readback).
    GreedyAllRows,
    /// Skip `lm_head` completely (used for intermediate prefill chunks).
    None,
}

/// DFlash2 `block_readout` capture plan specifying which trunk layers emit
/// 3-stream wide-residual readouts (`[tokens, hidden_size]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5BlockReadoutPlan {
    pub target_layer_ids: Vec<usize>,
}

impl Default for MistralLarge5BlockReadoutPlan {
    fn default() -> Self {
        Self {
            target_layer_ids: DEFAULT_DFLASH2_TARGET_LAYERS.to_vec(),
        }
    }
}

/// Multimodal visual embedding injection span replacing `[IMG]` placeholder rows.
#[derive(Debug, Clone)]
pub struct VisionInjection<'a> {
    /// Starting token index inside the current prompt chunk.
    pub token_offset: usize,
    /// Flat `[num_visual_tokens * hidden_size]` FP32 projected image embeddings.
    pub embeddings: &'a [f32],
}

/// Runtime options for opening a [`MistralLarge5Model`].
/// Fraction of elastic post-minimum UMA headroom that prefix-cache reservation
/// may claim before MoE expert pool sizing (`1/4`, matching the engine's
/// post-weight hot-cache UMA share).
const PREFIX_CACHE_ELASTIC_HEADROOM_DIVISOR: usize = 4;

/// Bound the soft prefix-cache UMA reservation so it never starves the
/// mandatory MoE minimum working set or monopolizes streamed expert slots when
/// host UMA headroom is tight.
fn compute_elastic_prefix_cache_reserve_bytes(
    requested_bytes: usize,
    ceiling_bytes: usize,
    hard_fixed_bytes: usize,
    min_moe_bytes: usize,
) -> usize {
    let slack = ceiling_bytes
        .saturating_sub(hard_fixed_bytes)
        .saturating_sub(min_moe_bytes);
    requested_bytes.min(slack / PREFIX_CACHE_ELASTIC_HEADROOM_DIVISOR)
}

#[derive(Debug, Clone)]
pub struct MistralLarge5RuntimeOptions {
    /// Maximum sequence length in tokens.
    pub max_context: usize,
    /// Maximum tokens processed in one prefill chunk.
    pub max_batch_tokens: usize,
    /// Paged KV cache storage precision (`Bf16` default, optional `Int8`).
    pub kv_format: KvFormat,
    /// Tokens per physical KV cache page (default `32`).
    pub page_size: usize,
    /// Optional explicit physical page count for the shared `KvPagePool`.
    pub kv_pool_pages: Option<usize>,
    /// MoE expert residency policy (`Auto` default for Context-First Default-Lazy
    /// streaming, or `ForceResident` for eager `--no-expert-streaming`).
    pub expert_residency: ExpertResidencyPolicy,
    /// Optional byte cap applied strictly to [`ExpertResidencyPolicy::Auto`] pools
    /// (forwarded to `blocks::plan_moe_residency_context_first`).
    pub auto_expert_pool_cap_bytes: Option<usize>,
    /// Per-MoE-layer GPU slot count override when `expert_residency != ForceResident`
    /// (`None` uses live UMA Context-First planning; when `Some(n)`, still clamped
    /// to live wireable headroom and `top_k..=n_routed_experts`).
    pub streamed_slots_per_layer: Option<usize>,
    /// Micro-batch query rows for token-level NoPE DSA scoring (`16..=64`).
    pub dsa_micro_batch_rows: usize,
    /// Whether to pre-warm Pixtral vision Metal kernels (still allocates `0 B` of vision weights
    /// until [`MistralLarge5Model::ensure_vision_encoder`] is called).
    pub include_vision_kernels: bool,
    /// Extra Metal kernel names to compile into the same `Device`.
    pub extra_kernels: Vec<&'static str>,
    /// Upfront GPU byte reservation for an external speculator (e.g. DFlash2
    /// drafter weights + active KV + taps/scratch), subtracted prior to MoE
    /// slot pool sizing so post-open speculator allocations never exceed live UMA.
    pub planned_speculator_bytes: usize,
    /// Additional mandatory upfront UMA bytes reserved for extra concurrent lanes
    /// (`concurrency > 1`) and MTP DSA buffers when sizing `Auto` MoE expert pools.
    pub planned_extra_uma_bytes: usize,
    /// Soft RAM prefix-cache ceiling (`PrefixCacheConfig::hot_bytes`). Bounded
    /// elastically to at most `1/4` of post-minimum UMA slack so prefix caching
    /// prevents over-wiring without ever starving mandatory MoE minimum slots.
    pub planned_prefix_cache_bytes: usize,
    /// When `true` and the checkpoint carries `mtp.layers.0` weights, reserve
    /// upfront UMA headroom for native MTP non-expert weights, KV/DSA cache,
    /// and 2-stage `Q2G64` draft `lm_head` shadow, and include `mtp.layers.0`
    /// as the 29th `LayerExpertSpec` inside the single unified MoE slot plan.
    pub reserve_native_mtp: bool,
    /// Optional explicit physical page count for `mtp.layers.0`'s 1-layer `KvPagePool`
    /// (`None` falls back to `kv_pool_pages.unwrap_or(min_pages * 2)`).
    pub mtp_kv_pool_pages: Option<usize>,
    /// Enable hazard-free 5-wave `MTLDispatchType::Concurrent` 1-CB execution across
    /// Attention and Shortcut MoE layers (`12..40`) with disjoint `shortcut_*` staging.
    pub enable_concurrent_1cb: bool,
    /// Optional explicit GDP verify snapshot slot count to pre-allocate upfront
    /// in [`MistralLarge5Model::new_session`] and include in upfront UMA budgeting
    /// (`0` auto-derives `mtp_depth + 2` when `reserve_native_mtp` is set, or
    /// `9` when `planned_speculator_bytes > 0`).
    pub preallocate_gdp_snap_slots: usize,
}

impl Default for MistralLarge5RuntimeOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            max_batch_tokens: DEFAULT_MAX_BATCH_TOKENS,
            kv_format: KvFormat::Bf16,
            page_size: DEFAULT_KV_PAGE_SIZE,
            kv_pool_pages: None,
            expert_residency: ExpertResidencyPolicy::Auto,
            auto_expert_pool_cap_bytes: None,
            streamed_slots_per_layer: None,
            dsa_micro_batch_rows: DEFAULT_DSA_TOK_MICRO_BATCH,
            include_vision_kernels: true,
            extra_kernels: Vec::new(),
            planned_speculator_bytes: 0,
            planned_extra_uma_bytes: 0,
            planned_prefix_cache_bytes: 0,
            reserve_native_mtp: false,
            mtp_kv_pool_pages: None,
            enable_concurrent_1cb: true,
            preallocate_gdp_snap_slots: 0,
        }
    }
}

/// Errors produced during `MistralLarge5Model` loading, execution, or state codecs.
#[derive(Debug)]
pub enum MistralLarge5ModelError {
    Config(MistralLarge5ConfigError),
    Weights(MistralLarge5WeightsError),
    Vision(MistralLarge5VisionError),
    MoeCache(MoeCacheError),
    Gpu(GpuError),
    InvalidInput(String),
}

impl fmt::Display for MistralLarge5ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(f, "mistral_large5 config error: {e}"),
            Self::Weights(e) => write!(f, "mistral_large5 weight error: {e}"),
            Self::Vision(e) => write!(f, "mistral_large5 vision error: {e}"),
            Self::MoeCache(e) => write!(f, "mistral_large5 MoE cache error: {e}"),
            Self::Gpu(e) => write!(f, "mistral_large5 GPU error: {e}"),
            Self::InvalidInput(msg) => write!(f, "mistral_large5 invalid input: {msg}"),
        }
    }
}

impl std::error::Error for MistralLarge5ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(e) => Some(e),
            Self::Weights(e) => Some(e),
            Self::Vision(e) => Some(e),
            Self::MoeCache(e) => Some(e),
            Self::Gpu(e) => Some(e),
            Self::InvalidInput(_) => None,
        }
    }
}

impl From<MistralLarge5ConfigError> for MistralLarge5ModelError {
    fn from(e: MistralLarge5ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<MistralLarge5WeightsError> for MistralLarge5ModelError {
    fn from(e: MistralLarge5WeightsError) -> Self {
        Self::Weights(e)
    }
}

impl From<MistralLarge5VisionError> for MistralLarge5ModelError {
    fn from(e: MistralLarge5VisionError) -> Self {
        Self::Vision(e)
    }
}

impl From<MoeCacheError> for MistralLarge5ModelError {
    fn from(e: MoeCacheError) -> Self {
        Self::MoeCache(e)
    }
}

impl From<GpuError> for MistralLarge5ModelError {
    fn from(e: GpuError) -> Self {
        Self::Gpu(e)
    }
}

/// Collect every Metal kernel required by `MistralLarge5Model` for [`Device::open`].
pub fn required_mistral_large5_kernels(
    linear_formats: &[WeightFormat],
    embed_format: EmbedWeightFormat,
    include_tensor: bool,
    include_vision: bool,
    extra: &[&'static str],
) -> Vec<&'static str> {
    let mut kernels = Vec::new();
    let mut push = |k: &'static str| {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    };

    for tier in HardwareTier::ALL {
        if tier == HardwareTier::TensorOps && !include_tensor {
            continue;
        }
        for k in required_linear_kernels(linear_formats, tier, true) {
            push(k);
        }
    }
    for k in required_embed_kernels(&[embed_format]) {
        push(k);
    }
    for k in required_mxfp4_kernels(include_tensor) {
        push(k);
    }
    for &k in metal::metallib::MOE_Q3_SINGLE_KERNELS {
        push(k);
    }
    if include_tensor {
        for &k in metal::metallib::MOE_Q3_SINGLE_TENSOR_KERNELS {
            push(k);
        }
    }
    for k in required_gdp_kernels() {
        push(k);
    }
    for k in required_wide_residual_kernels() {
        push(k);
    }
    for k in required_dsa_kernels() {
        push(k);
    }
    for &k in DSA_MQA_PAGED_KERNELS {
        push(k);
    }
    for &k in PAGED_KV_KERNELS {
        push(k);
    }
    for &k in STATE_CODEC_KERNELS {
        push(k);
    }
    for &k in &[
        RMSNORM_KERNEL,
        ADD_F32_KERNEL,
        ADD_VEC4_F32_KERNEL,
        CLAMPED_SQUARED_RELU_F32_KERNEL,
        CONCAT2_F32_KERNEL,
        COPY_F32_KERNEL,
        COPY_VEC4_F32_KERNEL,
        GDN_COPY_F32_KERNEL,
        SPLIT_ROWS_5WAY_F32_KERNEL,
        MOE_ROUTE_TOPK_F32_KERNEL,
        MOE_ROUTE_TOPK_E512_F32_KERNEL,
        MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL,
        MOE_PLAN_INDIRECT_GEMV_KERNEL,
        MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
        MOE_HIST_EXPERTS_KERNEL,
        MOE_SCAN_AND_EMIT_BUCKETS_KERNEL,
        MOE_SCAN_E512_KERNEL,
        MOE_PLACE_TOKENS_KERNEL,
        MOE_COMBINE_TOPK_F32_KERNEL,
        MOE_SCATTER_WAVE_Y_F32_KERNEL,
        MOE_GATHER_X_HALF_KERNEL,
        SAMPLE_ARGMAX_ROWS_PARTIAL_KERNEL,
        SAMPLE_ARGMAX_ROWS_FINAL_KERNEL,
    ] {
        push(k);
    }
    for &k in EMBED_GATHER_COPY_HIDDEN_KERNELS {
        push(k);
    }
    if linear_formats.contains(&WeightFormat::Q8G64) {
        for &k in Q2_DRAFT_LM_HEAD_KERNELS {
            push(k);
        }
    }
    if linear_formats.contains(&WeightFormat::Q6G64) {
        for &k in Q6_SKINNY_F16_KERNELS {
            push(k);
        }
    }
    if include_vision {
        for k in required_pixtral_vision_kernels(include_tensor) {
            push(k);
        }
    }
    for &k in extra {
        push(k);
    }
    kernels
}

/// Collect every Metal kernel required by a `nemochonk` GGUF `MistralLarge5Model`
/// (and optional lazy `pixtral` `mmproj` vision encoder) for [`Device::open`].
pub fn required_mistral_large5_gguf_kernels(
    dense_formats: &[GgmlWeightFormat],
    embed_format: Option<GgmlWeightFormat>,
    moe_formats: &[GgmlMoeFormat],
    include_tensor: bool,
    include_vision: bool,
    extra: &[&'static str],
) -> Vec<&'static str> {
    let mut kernels = required_mistral_large5_kernels(
        &[WeightFormat::Bf16, WeightFormat::F32],
        EmbedWeightFormat::Bf16,
        include_tensor,
        include_vision,
        extra,
    );
    let mut push = |k: &'static str| {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    };
    push(TRANSPOSE_TGD_TO_GTD_F32_KERNEL);
    push(TRANSPOSE_GTD_TO_TGD_F32_KERNEL);

    let mut all_dense = dense_formats.to_vec();
    if include_vision && !all_dense.contains(&GgmlWeightFormat::Q8_0) {
        all_dense.push(GgmlWeightFormat::Q8_0);
    }
    for tier in HardwareTier::ALL {
        if tier == HardwareTier::TensorOps && !include_tensor {
            continue;
        }
        for k in required_ggml_linear_kernels(&all_dense, tier) {
            push(k);
        }
    }
    if let Some(fmt) = embed_format {
        for k in required_ggml_embed_kernels(&[fmt]) {
            push(k);
        }
    }
    if !moe_formats.is_empty() {
        for k in required_ggml_moe_kernels() {
            push(k);
        }
    }
    kernels
}

/// Shared vocabulary/head handles exposed for zero-copy DFlash2 bridging (`T8`).
#[derive(Clone)]
pub struct MistralLarge5VocabParts {
    pub embed_tokens: GpuLinearWeight,
    pub lm_head: GpuLinearWeight,
    pub final_norm: Buffer,
}

/// GPU-resident vocabulary weight handle exported for zero-copy T9/T10 `DFlash2` bridging.
#[derive(Clone)]
pub enum MistralLarge5GgmlVocabWeight<'a> {
    Ggml {
        format: GgmlWeightFormat,
        buffer: &'a Buffer,
        byte_offset: u64,
        byte_len: usize,
        vocab_size: usize,
        hidden_size: usize,
    },
    Dense(&'a GpuLinearWeight),
}

/// Combined header-level and GPU-resident GGML vocabulary descriptor exported for T9/T10 `DFlash2`.
#[derive(Clone)]
pub struct MistralLarge5GgmlVocabularyDescriptor<'a> {
    pub header: Option<&'a MistralLarge5GgufVocabularyDescriptor>,
    pub token_embd: MistralLarge5GgmlVocabWeight<'a>,
    pub output: MistralLarge5GgmlVocabWeight<'a>,
    pub final_norm: &'a Buffer,
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

/// Output of one forward pass (`forward_tokens`).
#[derive(Debug, Clone)]
pub struct MistralLarge5PromptOutput {
    /// FP32 logits (`[vocab_size]` for `LastRow`, `[tokens * vocab_size]` for `AllRows`, empty otherwise).
    pub logits: Vec<f32>,
    /// GPU argmax token IDs (`[1]` for `GreedyLastRow`, `[tokens]` for `GreedyAllRows`, empty otherwise).
    pub greedy_tokens: Vec<u32>,
    /// Final post-`norm` hidden state of the last token (`[hidden_size]`).
    pub last_hidden: Vec<f32>,
    /// Optional post-`norm` hidden states for all tokens (`[tokens * hidden_size]`).
    pub all_hiddens: Option<Vec<f32>>,
    /// Optional DFlash2 `block_readout` taps, one `[tokens * hidden_size]` vector per requested target layer.
    pub block_readout_taps: Vec<Vec<f32>>,
}

/// Output of [`MistralLarge5Model::propose_mtp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5MtpDraftOut {
    pub draft_tokens: Vec<u32>,
}

/// Output of [`MistralLarge5Model::verify_mtp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5MtpVerifyOut {
    /// Verified accepted tokens plus bonus token (`len == accepted_drafts + 1`).
    pub emitted_tokens: Vec<u32>,
    /// Number of speculative draft tokens accepted (`0..=draft_tokens.len()`).
    pub accepted_drafts: usize,
}

/// Summary returned by [`MistralLarge5Model::eval_nll`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerplexityReport {
    pub token_count: usize,
    pub total_nll: f64,
    pub mean_nll: f64,
    pub perplexity: f64,
}

/// Quantitative logit comparison summary for CPU vs GPU parity tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitComparison {
    pub max_abs_diff: f32,
    pub mean_abs_diff: f32,
    pub cosine_similarity: f64,
    pub argmax_a: usize,
    pub argmax_b: usize,
}

pub fn compare_logits(a: &[f32], b: &[f32]) -> LogitComparison {
    assert_eq!(a.len(), b.len(), "logit slice lengths must match");
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut best_a = (0usize, f32::NEG_INFINITY);
    let mut best_b = (0usize, f32::NEG_INFINITY);
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (va - vb).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += f64::from(diff);
        dot += f64::from(va) * f64::from(vb);
        na += f64::from(va) * f64::from(va);
        nb += f64::from(vb) * f64::from(vb);
        if va > best_a.1 {
            best_a = (i, va);
        }
        if vb > best_b.1 {
            best_b = (i, vb);
        }
    }
    let denom = (na * nb).sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 0.0 };
    LogitComparison {
        max_abs_diff: max_abs,
        mean_abs_diff: if a.is_empty() {
            0.0
        } else {
            (sum_abs / a.len() as f64) as f32
        },
        cosine_similarity: cos,
        argmax_a: best_a.0,
        argmax_b: best_b.0,
    }
}

// ---------------------------------------------------------------------------
// Session State & Versioned UMA + SSD Cold Tier Snapshot Codecs
// ---------------------------------------------------------------------------

/// Compact host snapshot of one GDP linear-attention layer's recurrent state.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpLayerSnapshot {
    pub conv_history: Vec<f32>,
    pub state: Vec<f32>,
}

/// Compact host snapshot of the optional native MTP layer state (`mtp.layers.0`).
#[derive(Debug, Clone)]
pub struct MtpLayerSnapshot {
    pub committed_pos: usize,
    pub kv_pages: Vec<Arc<PhysicalPage>>,
    /// Raw FP16 bytes `[committed_pos * index_head_dim * 2]` (empty if no indexer).
    pub dsa_k_cache_bytes: Vec<u8>,
    pub last_target_h: Option<Vec<f32>>,
    pub pending_tokens: Vec<u32>,
    pub pending_hiddens: Vec<f32>,
}

/// Complete session checkpoint for UMA prefix cache and SSD Cold Tier persistence.
///
/// Full-attention KV pages live as zero-copy `Arc<PhysicalPage>` handles whose
/// `as_bytes()` can be written as content-addressed page chunks (well below
/// `ColdTier::DEFAULT_QUEUE_BYTES = 64 MiB`). Non-page state (32 GDP layers,
/// 8 DSA FP16 key caches, optional MTP metadata) serializes cleanly via
/// [`Self::non_page_state_to_bytes`] and [`Self::non_page_state_from_bytes`].
#[derive(Debug, Clone)]
pub struct MistralLarge5SessionSnapshot {
    pub position: usize,
    pub kv_pages: Vec<Arc<PhysicalPage>>,
    /// Raw FP16 bytes `[position * index_head_dim * 2]` per full-attention layer.
    pub dsa_k_caches_bytes: Vec<Vec<u8>>,
    pub gdp_layers: Vec<GdpLayerSnapshot>,
    pub mtp: Option<MtpLayerSnapshot>,
}

impl MistralLarge5SessionSnapshot {
    /// Serialize all non-KV-page state (position, 32 GDP layers, 8 DSA FP16 key caches,
    /// optional MTP non-page state) into a versioned, bounds-checked byte vector.
    pub fn non_page_state_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&STATE_CODEC_MAGIC);
        out.extend_from_slice(&STATE_CODEC_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.position as u64).to_le_bytes());

        out.extend_from_slice(&(self.gdp_layers.len() as u32).to_le_bytes());
        for g in &self.gdp_layers {
            out.extend_from_slice(&(g.conv_history.len() as u32).to_le_bytes());
            out.extend_from_slice(&f32_slice_to_bytes(&g.conv_history));
            out.extend_from_slice(&(g.state.len() as u32).to_le_bytes());
            out.extend_from_slice(&f32_slice_to_bytes(&g.state));
        }

        out.extend_from_slice(&(self.dsa_k_caches_bytes.len() as u32).to_le_bytes());
        for d in &self.dsa_k_caches_bytes {
            out.extend_from_slice(&(d.len() as u64).to_le_bytes());
            out.extend_from_slice(d);
        }

        match &self.mtp {
            None => out.push(0u8),
            Some(m) => {
                out.push(1u8);
                out.extend_from_slice(&(m.committed_pos as u64).to_le_bytes());
                out.extend_from_slice(&(m.dsa_k_cache_bytes.len() as u64).to_le_bytes());
                out.extend_from_slice(&m.dsa_k_cache_bytes);
                match &m.last_target_h {
                    None => out.push(0u8),
                    Some(h) => {
                        out.push(1u8);
                        out.extend_from_slice(&(h.len() as u32).to_le_bytes());
                        out.extend_from_slice(&f32_slice_to_bytes(h));
                    }
                }
                out.extend_from_slice(&(m.pending_tokens.len() as u32).to_le_bytes());
                for &t in &m.pending_tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                out.extend_from_slice(&(m.pending_hiddens.len() as u32).to_le_bytes());
                out.extend_from_slice(&f32_slice_to_bytes(&m.pending_hiddens));
            }
        }
        out
    }

    /// Deserialize non-KV-page state and re-attach externally restored `kv_pages`
    /// and optional `mtp_kv_pages`, validating magic, version, and exact byte bounds.
    pub fn from_non_page_bytes(
        bytes: &[u8],
        kv_pages: Vec<Arc<PhysicalPage>>,
        mtp_kv_pages: Vec<Arc<PhysicalPage>>,
    ) -> Result<Self, MistralLarge5ModelError> {
        let mut cursor = 0usize;
        let read_slice = |c: &mut usize, n: usize| -> Result<&[u8], MistralLarge5ModelError> {
            let end = c
                .checked_add(n)
                .ok_or_else(|| MistralLarge5ModelError::InvalidInput("codec overflow".into()))?;
            if end > bytes.len() {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "truncated state snapshot at offset {c} (need {n} bytes, have {})",
                    bytes.len().saturating_sub(*c)
                )));
            }
            let s = &bytes[*c..end];
            *c = end;
            Ok(s)
        };
        let read_u32 = |c: &mut usize| -> Result<u32, MistralLarge5ModelError> {
            let s = read_slice(c, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_u64 = |c: &mut usize| -> Result<u64, MistralLarge5ModelError> {
            let s = read_slice(c, 8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let read_f32_vec =
            |c: &mut usize, len: usize| -> Result<Vec<f32>, MistralLarge5ModelError> {
                let raw = read_slice(
                    c,
                    len.checked_mul(4).ok_or_else(|| {
                        MistralLarge5ModelError::InvalidInput("f32 vec byte overflow".into())
                    })?,
                )?;
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect())
            };

        let magic = read_slice(&mut cursor, 4)?;
        if magic != STATE_CODEC_MAGIC {
            return Err(MistralLarge5ModelError::InvalidInput(
                "invalid MistralLarge5SessionSnapshot magic".into(),
            ));
        }
        let version = read_u32(&mut cursor)?;
        if version != STATE_CODEC_VERSION {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "unsupported state snapshot version {version} (expected {STATE_CODEC_VERSION})"
            )));
        }
        let position = read_u64(&mut cursor)? as usize;

        let gdp_count = read_u32(&mut cursor)? as usize;
        let mut gdp_layers = Vec::with_capacity(gdp_count);
        for _ in 0..gdp_count {
            let conv_len = read_u32(&mut cursor)? as usize;
            let conv_history = read_f32_vec(&mut cursor, conv_len)?;
            let state_len = read_u32(&mut cursor)? as usize;
            let state = read_f32_vec(&mut cursor, state_len)?;
            gdp_layers.push(GdpLayerSnapshot {
                conv_history,
                state,
            });
        }

        let dsa_count = read_u32(&mut cursor)? as usize;
        let mut dsa_k_caches_bytes = Vec::with_capacity(dsa_count);
        for _ in 0..dsa_count {
            let nbytes = read_u64(&mut cursor)? as usize;
            dsa_k_caches_bytes.push(read_slice(&mut cursor, nbytes)?.to_vec());
        }

        let has_mtp = read_slice(&mut cursor, 1)?[0];
        let mtp = match has_mtp {
            0 => None,
            1 => {
                let committed_pos = read_u64(&mut cursor)? as usize;
                let idx_len = read_u64(&mut cursor)? as usize;
                let dsa_k_cache_bytes = read_slice(&mut cursor, idx_len)?.to_vec();
                let has_h = read_slice(&mut cursor, 1)?[0];
                let last_target_h = match has_h {
                    0 => None,
                    1 => {
                        let hlen = read_u32(&mut cursor)? as usize;
                        Some(read_f32_vec(&mut cursor, hlen)?)
                    }
                    other => {
                        return Err(MistralLarge5ModelError::InvalidInput(format!(
                            "invalid mtp has_h flag {other}"
                        )))
                    }
                };
                let ptok_len = read_u32(&mut cursor)? as usize;
                let mut pending_tokens = Vec::with_capacity(ptok_len);
                for _ in 0..ptok_len {
                    pending_tokens.push(read_u32(&mut cursor)?);
                }
                let phid_len = read_u32(&mut cursor)? as usize;
                let pending_hiddens = read_f32_vec(&mut cursor, phid_len)?;
                Some(MtpLayerSnapshot {
                    committed_pos,
                    kv_pages: mtp_kv_pages,
                    dsa_k_cache_bytes,
                    last_target_h,
                    pending_tokens,
                    pending_hiddens,
                })
            }
            other => {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "invalid mtp presence flag {other}"
                )))
            }
        };

        if cursor != bytes.len() {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "trailing {} unparsed bytes in MistralLarge5SessionSnapshot",
                bytes.len() - cursor
            )));
        }

        Ok(Self {
            position,
            kv_pages,
            dsa_k_caches_bytes,
            gdp_layers,
            mtp,
        })
    }

    /// Serialize ONLY metadata + 32 GDP layers + MTP metadata (`ML5M`, guaranteed `< 35 MiB`
    /// even at 1M context), omitting unbounded `dsa_k_caches` arrays so `T8` (`ColdTier`)
    /// can persist per-page DSA chunks alongside `kv_pages` well below `64 MiB` per record.
    pub fn meta_and_gdp_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&STATE_META_CODEC_MAGIC);
        out.extend_from_slice(&STATE_CODEC_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.position as u64).to_le_bytes());
        out.extend_from_slice(&(self.dsa_k_caches_bytes.len() as u32).to_le_bytes());

        out.extend_from_slice(&(self.gdp_layers.len() as u32).to_le_bytes());
        for g in &self.gdp_layers {
            out.extend_from_slice(&(g.conv_history.len() as u32).to_le_bytes());
            out.extend_from_slice(&f32_slice_to_bytes(&g.conv_history));
            out.extend_from_slice(&(g.state.len() as u32).to_le_bytes());
            out.extend_from_slice(&f32_slice_to_bytes(&g.state));
        }

        match &self.mtp {
            None => out.push(0u8),
            Some(m) => {
                out.push(1u8);
                out.extend_from_slice(&(m.committed_pos as u64).to_le_bytes());
                out.push(u8::from(!m.dsa_k_cache_bytes.is_empty()));
                match &m.last_target_h {
                    None => out.push(0u8),
                    Some(h) => {
                        out.push(1u8);
                        out.extend_from_slice(&(h.len() as u32).to_le_bytes());
                        out.extend_from_slice(&f32_slice_to_bytes(h));
                    }
                }
                out.extend_from_slice(&(m.pending_tokens.len() as u32).to_le_bytes());
                for &t in &m.pending_tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                out.extend_from_slice(&(m.pending_hiddens.len() as u32).to_le_bytes());
                out.extend_from_slice(&f32_slice_to_bytes(&m.pending_hiddens));
            }
        }
        out
    }

    /// Extract the per-page DSA FP16 key chunk for `page_index` across all full-attention
    /// layers (`[full_layers][page_tokens * index_head_dim * 2]`, e.g. `64 KiB` per 32-token page).
    pub fn dsa_page_chunk_bytes(
        &self,
        page_index: usize,
        page_size: usize,
        index_head_dim: usize,
    ) -> Result<Vec<u8>, MistralLarge5ModelError> {
        let tok_start = page_index * page_size;
        if tok_start >= self.position {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "dsa_page_chunk_bytes page_index {page_index} out of range for position {}",
                self.position
            )));
        }
        let tok_end = (tok_start + page_size).min(self.position);
        let row_bytes = index_head_dim * size_of::<u16>();
        let byte_start = tok_start * row_bytes;
        let byte_end = tok_end * row_bytes;
        let mut out = Vec::with_capacity(self.dsa_k_caches_bytes.len() * (byte_end - byte_start));
        for layer_bytes in &self.dsa_k_caches_bytes {
            if byte_end > layer_bytes.len() {
                return Err(MistralLarge5ModelError::InvalidInput(
                    "dsa_page_chunk_bytes range exceeds layer buffer".into(),
                ));
            }
            out.extend_from_slice(&layer_bytes[byte_start..byte_end]);
        }
        Ok(out)
    }

    /// Extract the per-page MTP DSA FP16 key chunk for `page_index` (empty if no MTP indexer).
    pub fn mtp_dsa_page_chunk_bytes(
        &self,
        page_index: usize,
        page_size: usize,
        index_head_dim: usize,
    ) -> Result<Vec<u8>, MistralLarge5ModelError> {
        let Some(m) = &self.mtp else {
            return Ok(Vec::new());
        };
        if m.dsa_k_cache_bytes.is_empty() {
            return Ok(Vec::new());
        }
        let tok_start = page_index * page_size;
        if tok_start >= m.committed_pos {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "mtp_dsa_page_chunk_bytes page_index {page_index} out of range for committed_pos {}",
                m.committed_pos
            )));
        }
        let tok_end = (tok_start + page_size).min(m.committed_pos);
        let row_bytes = index_head_dim * size_of::<u16>();
        let byte_start = tok_start * row_bytes;
        let byte_end = tok_end * row_bytes;
        if byte_end > m.dsa_k_cache_bytes.len() {
            return Err(MistralLarge5ModelError::InvalidInput(
                "mtp_dsa_page_chunk_bytes range exceeds MTP DSA buffer".into(),
            ));
        }
        Ok(m.dsa_k_cache_bytes[byte_start..byte_end].to_vec())
    }

    /// Reconstruct a [`MistralLarge5SessionSnapshot`] from `meta_and_gdp_to_bytes` +
    /// per-page KV and DSA chunks restored from `ColdTier`.
    pub fn from_meta_and_page_chunks(
        meta_bytes: &[u8],
        kv_pages: Vec<Arc<PhysicalPage>>,
        dsa_page_chunks: &[Vec<u8>],
        mtp_kv_pages: Vec<Arc<PhysicalPage>>,
        mtp_dsa_page_chunks: &[Vec<u8>],
        page_size: usize,
        index_head_dim: usize,
    ) -> Result<Self, MistralLarge5ModelError> {
        if page_size == 0 || index_head_dim == 0 {
            return Err(MistralLarge5ModelError::InvalidInput(
                "page_size and index_head_dim must be > 0".into(),
            ));
        }
        let mut cursor = 0usize;
        let read_slice = |c: &mut usize, n: usize| -> Result<&[u8], MistralLarge5ModelError> {
            let end = c
                .checked_add(n)
                .ok_or_else(|| MistralLarge5ModelError::InvalidInput("codec overflow".into()))?;
            if end > meta_bytes.len() {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "truncated chunked snapshot meta at offset {c} (need {n}, have {})",
                    meta_bytes.len().saturating_sub(*c)
                )));
            }
            let s = &meta_bytes[*c..end];
            *c = end;
            Ok(s)
        };
        let read_u32 = |c: &mut usize| -> Result<u32, MistralLarge5ModelError> {
            let s = read_slice(c, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_u64 = |c: &mut usize| -> Result<u64, MistralLarge5ModelError> {
            let s = read_slice(c, 8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let read_f32_vec =
            |c: &mut usize, len: usize| -> Result<Vec<f32>, MistralLarge5ModelError> {
                let raw = read_slice(
                    c,
                    len.checked_mul(4).ok_or_else(|| {
                        MistralLarge5ModelError::InvalidInput("f32 vec byte overflow".into())
                    })?,
                )?;
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect())
            };

        if read_slice(&mut cursor, 4)? != STATE_META_CODEC_MAGIC {
            return Err(MistralLarge5ModelError::InvalidInput(
                "invalid MistralLarge5SessionSnapshot chunked meta magic".into(),
            ));
        }
        let version = read_u32(&mut cursor)?;
        if version != STATE_CODEC_VERSION {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "unsupported chunked snapshot version {version}"
            )));
        }
        let position = read_u64(&mut cursor)? as usize;
        let full_layers = read_u32(&mut cursor)? as usize;

        let gdp_count = read_u32(&mut cursor)? as usize;
        let mut gdp_layers = Vec::with_capacity(gdp_count);
        for _ in 0..gdp_count {
            let conv_len = read_u32(&mut cursor)? as usize;
            let conv_history = read_f32_vec(&mut cursor, conv_len)?;
            let state_len = read_u32(&mut cursor)? as usize;
            let state = read_f32_vec(&mut cursor, state_len)?;
            gdp_layers.push(GdpLayerSnapshot {
                conv_history,
                state,
            });
        }

        let row_bytes = index_head_dim * size_of::<u16>();
        let needed_pages = position.div_ceil(page_size);
        if dsa_page_chunks.len() != needed_pages {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "expected {needed_pages} DSA page chunks for pos {position}, got {}",
                dsa_page_chunks.len()
            )));
        }
        let mut dsa_k_caches_bytes: Vec<Vec<u8>> = (0..full_layers)
            .map(|_| Vec::with_capacity(position * row_bytes))
            .collect();
        for (p_idx, chunk) in dsa_page_chunks.iter().enumerate() {
            let tok_start = p_idx * page_size;
            let tok_end = (tok_start + page_size).min(position);
            let per_layer = (tok_end - tok_start) * row_bytes;
            let expected = full_layers * per_layer;
            if chunk.len() != expected {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "DSA page chunk {p_idx} length {} != expected {expected}",
                    chunk.len()
                )));
            }
            for (l_idx, dst) in dsa_k_caches_bytes.iter_mut().enumerate() {
                dst.extend_from_slice(&chunk[l_idx * per_layer..(l_idx + 1) * per_layer]);
            }
        }

        let has_mtp = read_slice(&mut cursor, 1)?[0];
        let mtp = match has_mtp {
            0 => None,
            1 => {
                let committed_pos = read_u64(&mut cursor)? as usize;
                let has_mtp_dsa = read_slice(&mut cursor, 1)?[0] != 0;
                let has_h = read_slice(&mut cursor, 1)?[0];
                let last_target_h = match has_h {
                    0 => None,
                    1 => {
                        let hlen = read_u32(&mut cursor)? as usize;
                        Some(read_f32_vec(&mut cursor, hlen)?)
                    }
                    other => {
                        return Err(MistralLarge5ModelError::InvalidInput(format!(
                            "invalid mtp has_h flag {other}"
                        )))
                    }
                };
                let ptok_len = read_u32(&mut cursor)? as usize;
                let mut pending_tokens = Vec::with_capacity(ptok_len);
                for _ in 0..ptok_len {
                    pending_tokens.push(read_u32(&mut cursor)?);
                }
                let phid_len = read_u32(&mut cursor)? as usize;
                let pending_hiddens = read_f32_vec(&mut cursor, phid_len)?;

                let mut dsa_k_cache_bytes = Vec::new();
                if has_mtp_dsa {
                    let m_pages = committed_pos.div_ceil(page_size);
                    if mtp_dsa_page_chunks.len() != m_pages {
                        return Err(MistralLarge5ModelError::InvalidInput(format!(
                            "expected {m_pages} MTP DSA chunks for pos {committed_pos}, got {}",
                            mtp_dsa_page_chunks.len()
                        )));
                    }
                    dsa_k_cache_bytes.reserve(committed_pos * row_bytes);
                    for (p_idx, chunk) in mtp_dsa_page_chunks.iter().enumerate() {
                        let tok_start = p_idx * page_size;
                        let tok_end = (tok_start + page_size).min(committed_pos);
                        let expected = (tok_end - tok_start) * row_bytes;
                        if chunk.len() != expected {
                            return Err(MistralLarge5ModelError::InvalidInput(format!(
                                "MTP DSA chunk {p_idx} length {} != expected {expected}",
                                chunk.len()
                            )));
                        }
                        dsa_k_cache_bytes.extend_from_slice(chunk);
                    }
                }
                Some(MtpLayerSnapshot {
                    committed_pos,
                    kv_pages: mtp_kv_pages,
                    dsa_k_cache_bytes,
                    last_target_h,
                    pending_tokens,
                    pending_hiddens,
                })
            }
            other => {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "invalid mtp presence flag {other}"
                )))
            }
        };

        if cursor != meta_bytes.len() {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "trailing {} unparsed bytes in chunked snapshot meta",
                meta_bytes.len() - cursor
            )));
        }

        Ok(Self {
            position,
            kv_pages,
            dsa_k_caches_bytes,
            gdp_layers,
            mtp,
        })
    }
}

/// Per-sequence native MTP runtime state (`mtp.layers.0` 9th MQA/DSA cache + pending hidden).
pub struct MistralLarge5MtpState {
    pub committed_pos: usize,
    kv_pages: Vec<Arc<PhysicalPage>>,
    page_table_buf: Buffer,
    /// Demand-grown FP16 indexer key cache (`capacity_tokens <= max_context`).
    dsa_k_cache: Option<Buffer>,
    dsa_k_capacity_tokens: usize,
    /// GPU-resident pending hidden states `[MTP_PENDING_H_GPU_CAP_ROWS, hidden_size]` FP32
    /// populated directly from `scratch.final_hidden` at the end of trunk `verify_mtp`.
    pending_h_gpu: Buffer,
    /// Number of pending rows (`pending_tokens[0..pending_h_gpu_len]`) currently stored in
    /// `pending_h_gpu[0..pending_h_gpu_len]`.
    pending_h_gpu_len: usize,
    /// When `true`, the trailing `last_target_h` lives on GPU at row `pending_h_gpu[pending_h_gpu_len]`.
    last_target_h_on_gpu: bool,
    pub last_target_h: Option<Vec<f32>>,
    pub pending_tokens: Vec<u32>,
    pub pending_hiddens: Vec<f32>,
}

/// Deferred `O(1)` GPU GDP state commit/rollback indices (`gdp_conv_snaps[conv_snap_idx]`
/// -> `gdp_conv_histories`, `gdp_state_snaps[state_snap_idx]` -> `gdp_states`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingGdpCommit {
    conv_snap_idx: usize,
    state_snap_idx: usize,
}

/// Per-sequence inference state (32 GDP layers, paged 8-layer MQA KV, demand-grown 8-layer
/// DSA FP16 key caches, upfront or lazy speculative GDP snapshot scratch, and optional native MTP state).
pub struct MistralLarge5SessionState {
    position: usize,
    max_context: usize,
    page_size: usize,
    kv_pages: Vec<Arc<PhysicalPage>>,
    page_table_buf: Buffer,
    /// Demand-grown per-full-attention-layer FP16 indexer key cache `[dsa_k_capacity_tokens, index_head_dim]`.
    dsa_k_caches: Vec<Buffer>,
    dsa_k_capacity_tokens: usize,
    /// Per linear-attention layer GDP conv1d raw history `[channels * (kernel - 1)]` FP32.
    gdp_conv_histories: Vec<Buffer>,
    /// Per linear-attention layer GDP recurrent state `[linear_heads * dv * dk]` FP32.
    gdp_states: Vec<Buffer>,
    /// Transactional GDP snapshot buffers (pre-allocated in `new_session` when speculative
    /// is budgeted upfront, or lazily allocated on first speculative verify).
    gdp_conv_snaps: Vec<Buffer>,
    gdp_state_snaps: Vec<Buffer>,
    gdp_snap_capacity_slots: usize,
    /// Deferred `O(1)` GPU GDP commit/rollback indices, prepended onto the start of the
    /// next trunk forward CB to eliminate extra sync commit/rollback CBs.
    pending_gdp_rollback: Option<PendingGdpCommit>,
    /// Optional native MTP state (allocated only when native MTP is enabled).
    pub mtp: Option<MistralLarge5MtpState>,
}

impl MistralLarge5SessionState {
    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    pub const fn dsa_k_capacity_tokens(&self) -> usize {
        self.dsa_k_capacity_tokens
    }

    /// Total GPU bytes currently allocated for demand-grown trunk `dsa_k_caches`.
    pub fn dsa_k_cache_bytes(&self) -> usize {
        self.dsa_k_caches.iter().map(Buffer::len).sum()
    }

    pub fn kv_pages(&self) -> &[Arc<PhysicalPage>] {
        &self.kv_pages
    }
}

// ---------------------------------------------------------------------------
// Internal GPU Layer Weight Structures
// ---------------------------------------------------------------------------

struct WideResidualGpuWeights {
    read_logit: Buffer,
    write_logit: Buffer,
    retention_logit: Buffer,
}

struct GdpFusedProjGpuWeights {
    wqkv_gate: GpuLinearWeight,
    w_decay_beta: GpuLinearWeight,
}

struct GdpSplitProjGpuWeights {
    wq: GpuLinearWeight,
    wk: GpuLinearWeight,
    wv: GpuLinearWeight,
    wgate: GpuLinearWeight,
    w_alpha: GpuLinearWeight,
    w_beta: GpuLinearWeight,
}

enum GdpProjGpuWeights {
    Fused(Box<GdpFusedProjGpuWeights>),
    Split(Box<GdpSplitProjGpuWeights>),
}

struct GdpGpuWeights {
    proj: GdpProjGpuWeights,
    conv1d_weight: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    o_norm: Buffer,
    o_proj: GpuLinearWeight,
}

struct DsaIndexerGpuWeights {
    wq_b: GpuLinearWeight,
    wk: GpuLinearWeight,
    weights_proj: GpuLinearWeight,
    q_input_norm_w: Buffer,
    q_input_norm_b: Buffer,
    k_norm_w: Buffer,
    k_norm_b: Buffer,
}

struct FullAttnSplitQkvGpuWeights {
    wq: GpuLinearWeight,
    wk: GpuLinearWeight,
    wv: GpuLinearWeight,
}

enum FullAttnQkvGpuWeights {
    Fused(GpuLinearWeight),
    Split(Box<FullAttnSplitQkvGpuWeights>),
}

impl FullAttnQkvGpuWeights {
    fn fused_weight(&self) -> Result<&GpuLinearWeight, MistralLarge5ModelError> {
        match self {
            Self::Fused(w) => Ok(w),
            Self::Split(_) => Err(MistralLarge5ModelError::InvalidInput(
                "fused qkv_proj is not available on split GGUF attention layers".into(),
            )),
        }
    }
}

struct FullAttnGpuWeights {
    qkv: FullAttnQkvGpuWeights,
    o_proj: GpuLinearWeight,
    indexer: Option<DsaIndexerGpuWeights>,
}

enum AttnGpuWeights {
    Linear(Box<GdpGpuWeights>),
    Full(Box<FullAttnGpuWeights>),
}

struct DenseFfnGpuWeights {
    w1: GpuLinearWeight,
    w2: GpuLinearWeight,
}

enum MoePoolBacking {
    SlotPool(Box<MoeLayerSlotPool>),
    ZeroCopyGgml {
        up_buf: Buffer,
        up_format: GgmlMoeFormat,
        up_base_offset: u64,
        up_expert_stride: u64,
        up_row_stride: usize,
        down_buf: Buffer,
        down_format: GgmlMoeFormat,
        down_base_offset: u64,
        down_expert_stride: u64,
        down_row_stride: usize,
        total_bytes: usize,
        slot_count: usize,
    },
}

impl MoePoolBacking {
    fn slot_count(&self) -> usize {
        match self {
            Self::SlotPool(p) => p.slot_count(),
            Self::ZeroCopyGgml { slot_count, .. } => *slot_count,
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::SlotPool(p) => p.resident_bytes(),
            Self::ZeroCopyGgml { total_bytes, .. } => *total_bytes,
        }
    }

    fn slot_pool_mut(&mut self) -> Result<&mut MoeLayerSlotPool, MistralLarge5ModelError> {
        match self {
            Self::SlotPool(p) => Ok(p),
            Self::ZeroCopyGgml { .. } => Err(MistralLarge5ModelError::InvalidInput(
                "cannot stream experts into zero-copy full-resident GGML MoE bank".into(),
            )),
        }
    }

    fn include_in_residency(&self, device: &Device) {
        if let Self::SlotPool(p) = self {
            p.include_in_residency(device);
        }
    }
}

struct MoeLayerRuntime {
    bank: ExpertBankSpans,
    backing: MoePoolBacking,
    cache: MoeLayerCache,
    /// Persistent GPU `expert_id -> slot_id` lookup table (`[num_experts]` `u32`,
    /// `u32::MAX` = absent) consumed by `moe_route_remap_plan_e512_f32`.
    expert_to_slot_buf: Buffer,
    /// Host shadow mirroring `expert_to_slot_buf` (`0 B` written on 100%-hit steps).
    expert_to_slot_host: Vec<u32>,
    promoted_full: bool,
    residency_registered: bool,
    epoch: u64,
    pending_gpu_epoch: Option<u64>,
    validated_scales: [u64; 8],
}

impl MoeLayerRuntime {
    fn slot_count(&self) -> usize {
        self.backing.slot_count()
    }

    fn resident_bytes(&self) -> usize {
        self.backing.resident_bytes()
    }

    /// Flush `self.cache.slot_table()` to GPU `expert_to_slot_buf` ONLY when
    /// resident slot assignments actually changed (`0 B` touched on hit steps).
    fn sync_expert_to_slot_buf(&mut self) -> Result<(), MistralLarge5ModelError> {
        let table = self.cache.slot_table();
        if self.expert_to_slot_host.as_slice() != table {
            self.expert_to_slot_host.clear();
            self.expert_to_slot_host.extend_from_slice(table);
            write_u32_slice_zero_alloc(&mut self.expert_to_slot_buf, &self.expert_to_slot_host)?;
        }
        Ok(())
    }
}

struct MoeFfnGpuWeights {
    shortcut_read_logit: Buffer,
    shortcut_norm: Buffer,
    gate: GpuLinearWeight,
    router_biases: Buffer,
    routed_expert_down_proj: GpuLinearWeight,
    routed_expert_norm: Buffer,
    routed_expert_up_proj: GpuLinearWeight,
    shared_w1: GpuLinearWeight,
    shared_w2: GpuLinearWeight,
    runtime: MoeLayerRuntime,
}

enum FfnGpuWeights {
    None,
    Dense(Box<DenseFfnGpuWeights>),
    Moe(Box<MoeFfnGpuWeights>),
}

struct TrunkLayerGpu {
    attn_wide_res: WideResidualGpuWeights,
    input_layernorm: Buffer,
    attn: AttnGpuWeights,
    ffn_wide_res: Option<WideResidualGpuWeights>,
    post_attention_layernorm: Option<Buffer>,
    ffn: FfnGpuWeights,
}

struct MtpGpuModule {
    kv_pool: Arc<KvPagePool>,
    norm_e: Buffer,
    norm_h: Buffer,
    eagle_linear: GpuLinearWeight,
    input_layernorm: Buffer,
    shortcut_norm: Buffer,
    post_attention_layernorm: Buffer,
    out_norm: Buffer,
    attn: FullAttnGpuWeights,
    gate: GpuLinearWeight,
    router_biases: Buffer,
    routed_expert_down_proj: GpuLinearWeight,
    routed_expert_norm: Buffer,
    routed_expert_up_proj: GpuLinearWeight,
    shared_w1: GpuLinearWeight,
    shared_w2: GpuLinearWeight,
    moe_runtime: MoeLayerRuntime,
    gpu_bytes: usize,
}

/// Extra scratch buffers allocated ONLY for split-projection `nemochonk` GGUF models
/// (`0 B` allocated for SafeTensors checkpoints).
struct SplitGgufScratch {
    q_raw: Buffer,
    k_raw: Buffer,
    k_reordered: Buffer,
    v_raw: Buffer,
    v_reordered: Buffer,
    gate_raw: Buffer,
    alpha_raw: Buffer,
    beta_raw: Buffer,
    beta_reordered: Buffer,
    conv_q: Buffer,
    conv_k: Buffer,
    conv_v: Buffer,
    transpose_tmp_k: Buffer,
    transpose_tmp_v: Buffer,
    transpose_tmp_beta: Buffer,
    mqa_v_contig: Buffer,
}

impl SplitGgufScratch {
    fn allocated_bytes(&self) -> usize {
        [
            self.q_raw.len(),
            self.k_raw.len(),
            self.k_reordered.len(),
            self.v_raw.len(),
            self.v_reordered.len(),
            self.gate_raw.len(),
            self.alpha_raw.len(),
            self.beta_raw.len(),
            self.beta_reordered.len(),
            self.conv_q.len(),
            self.conv_k.len(),
            self.conv_v.len(),
            self.transpose_tmp_k.len(),
            self.transpose_tmp_v.len(),
            self.transpose_tmp_beta.len(),
            self.mqa_v_contig.len(),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add)
    }
}

struct ScratchArena {
    max_batch: usize,
    embed_out: Buffer,
    streams: Buffer,
    attn_in: Buffer,
    shortcut_in: Buffer,
    ffn_in: Buffer,
    gdp_qkv_gate: Buffer,
    gdp_qkv_conv: Buffer,
    gdp_decay_beta: Buffer,
    gdp_out: Buffer,
    mqa_qkv: Buffer,
    mqa_k_slice: Buffer,
    mqa_out: Buffer,
    idx_q_normed: Buffer,
    idx_q: Buffer,
    idx_k: Buffer,
    idx_w: Buffer,
    idx_scores: Buffer,
    idx_topk_indices: Buffer,
    idx_key_counts: Buffer,
    attn_out: Buffer,
    router_logits: Buffer,
    moe_latent: Buffer,
    moe_mix: Buffer,
    routed_out: Buffer,
    ffn_hidden: Buffer,
    ffn_hidden_is_aliased: bool,
    ffn_out: Buffer,
    final_hidden: Buffer,
    logits_buf: Buffer,
    greedy_ids_buf: Buffer,
    greedy_valid_buf: Buffer,
    argmax_val_partial: Buffer,
    argmax_idx_partial: Buffer,
    tap_buf: Buffer,
    linear_act: Buffer,
    /// Dedicated FP16 staging buffer for shared sibling projections (`M in 2..=8`),
    /// strictly disjoint from `linear_act` so Split-K partials never alias.
    shared_act_f16: Buffer,
    /// Dedicated FP32 row-sums staging buffer for `SkinnyF16Act` (`HalfMma`, `M in 2..=8`),
    /// strictly disjoint from `linear_act`.
    shared_act_row_sums: Buffer,
    /// Disjoint FP16 staging buffer for Shortcut MoE projections in concurrent 1-CB mode.
    shortcut_act_f16: Buffer,
    /// Disjoint FP32 row-sums staging buffer for Shortcut MoE projections in concurrent 1-CB mode.
    shortcut_act_row_sums: Buffer,
    /// Disjoint linear activation / Split-K partial buffer for Shortcut MoE projections in concurrent 1-CB mode.
    shortcut_linear_act: Buffer,
    /// Cached linear-chain tree parent indices `[-1, 0, 1, ..., 14]` for `encode_gdp_step_tree`.
    linear_tree_parents: [i32; MAX_GDP_TREE_NODES],
    moe_ws: MoeGroupedWorkspace,
    moe_tensor_scratch: Option<MoeTensorPrefillScratch>,
    wave_slot_ids_pair: [Buffer; 2],
    wave_expert_y: Buffer,
    identity_assign_to_grouped: Buffer,
    /// Transactional 1-CB optimistic miss tripwire (`0u32` = hit, `l + 1` = miss at layer `l`).
    abort_layer_buf: Buffer,
    /// Per-MoE-layer raw `topk_ids` capture buffer (`(moe_layers + 1) * all_topk_ids_stride_u32 * 4 B`)
    /// so transactional miss recovery reads only the missed layer's expert IDs.
    all_topk_ids_buf: Buffer,
    all_topk_ids_stride_u32: usize,
    /// GPU-resident output token buffer `[MAX_GDP_TREE_NODES]` for 1-CB autoregressive MTP drafts.
    mtp_draft_tokens_buf: Buffer,
    /// Reusable token ID upload buffer for KV-only MTP prefix chunks (`0` per-round allocs).
    mtp_anchor_tok_buf: Buffer,
    /// Reusable 1-token ID upload buffer for MTP step-0 anchor gather (`0` per-round allocs).
    mtp_single_tok_buf: Buffer,
    topk_ids_scratch: Vec<u32>,
    remapped_slot_ids_scratch: Vec<u32>,
    mtp_emb: Buffer,
    mtp_h: Buffer,
    mtp_cat: Buffer,
    mtp_x: Buffer,
    split_gguf: Option<SplitGgufScratch>,
}

impl ScratchArena {
    fn allocated_bytes(&self) -> usize {
        let base: usize = [
            self.embed_out.len(),
            self.streams.len(),
            self.attn_in.len(),
            self.shortcut_in.len(),
            self.ffn_in.len(),
            self.gdp_qkv_gate.len(),
            self.gdp_qkv_conv.len(),
            self.gdp_decay_beta.len(),
            self.gdp_out.len(),
            self.mqa_qkv.len(),
            self.mqa_k_slice.len(),
            self.mqa_out.len(),
            self.idx_q_normed.len(),
            self.idx_q.len(),
            self.idx_k.len(),
            self.idx_w.len(),
            self.idx_scores.len(),
            self.idx_topk_indices.len(),
            self.idx_key_counts.len(),
            self.attn_out.len(),
            self.router_logits.len(),
            self.moe_latent.len(),
            self.moe_mix.len(),
            self.routed_out.len(),
            if self.ffn_hidden_is_aliased {
                0
            } else {
                self.ffn_hidden.len()
            },
            self.ffn_out.len(),
            self.final_hidden.len(),
            self.logits_buf.len(),
            self.greedy_ids_buf.len(),
            self.greedy_valid_buf.len(),
            self.argmax_val_partial.len(),
            self.argmax_idx_partial.len(),
            self.tap_buf.len(),
            self.linear_act.len(),
            self.shared_act_f16.len(),
            self.shared_act_row_sums.len(),
            self.shortcut_act_f16.len(),
            self.shortcut_act_row_sums.len(),
            self.shortcut_linear_act.len(),
            self.wave_slot_ids_pair[0].len(),
            self.wave_slot_ids_pair[1].len(),
            self.wave_expert_y.len(),
            self.identity_assign_to_grouped.len(),
            self.abort_layer_buf.len(),
            self.all_topk_ids_buf.len(),
            self.mtp_draft_tokens_buf.len(),
            self.mtp_anchor_tok_buf.len(),
            self.mtp_single_tok_buf.len(),
            self.mtp_emb.len(),
            self.mtp_h.len(),
            self.mtp_cat.len(),
            self.mtp_x.len(),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add);

        let moe_ws_bytes: usize = [
            self.moe_ws.topk_ids.len(),
            self.moe_ws.topk_weights.len(),
            self.moe_ws.active_experts.len(),
            self.moe_ws.expert_counts.len(),
            self.moe_ws.expert_offsets.len(),
            self.moe_ws.grouped_tokens.len(),
            self.moe_ws.grouped_weights.len(),
            self.moe_ws.assign_to_grouped.len(),
            self.moe_ws.tiles_64.len(),
            self.moe_ws.tiles_32.len(),
            self.moe_ws.tiles_16.len(),
            self.moe_ws.indirect_args.len(),
            self.moe_ws.x_half.len(),
            self.moe_ws.inter_buf.len(),
            self.moe_ws.expert_y.len(),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add);

        let tensor_bytes = self.moe_tensor_scratch.as_ref().map_or(0, |ts| {
            [
                ts.x_grouped_half.len(),
                ts.inter_padded_half.len(),
                ts.tiles_128.len(),
                ts.indirect_args_128.len(),
                ts.x_codes.len(),
                ts.x_scales.len(),
                ts.inter_codes.len(),
                ts.inter_scales.len(),
            ]
            .into_iter()
            .fold(0usize, usize::saturating_add)
        });

        let split_bytes = self
            .split_gguf
            .as_ref()
            .map_or(0, SplitGgufScratch::allocated_bytes);

        base.saturating_add(moe_ws_bytes)
            .saturating_add(tensor_bytes)
            .saturating_add(split_bytes)
    }
}

/// Complete `mistral_large5` Metal runtime with Context-First Default-Lazy MoE streaming,
/// lazy 30-layer Pixtral vision, lazy native 3-token MoE-MTP, and DFlash2 `block_readout` taps.
pub struct MistralLarge5Model {
    device: Device,
    config: MistralLarge5Config,
    options: MistralLarge5RuntimeOptions,
    weights: MistralLarge5Weights,
    gguf_weights: Option<MistralLarge5GgufWeights>,
    io_transport: PersistentWeightTransport,
    expert_disk_index: ExpertDiskIndex,
    norm_centering: NormCenteringReport,
    kv_pool: Arc<KvPagePool>,
    embed_tokens: GpuLinearWeight,
    layers: Vec<TrunkLayerGpu>,
    wide_residual_readout_logit: Buffer,
    final_norm: Buffer,
    lm_head: GpuLinearWeight,
    scratch: ScratchArena,
    vision_encoder: Option<MistralLarge5VisionEncoder>,
    mtp_module: Option<MtpGpuModule>,
    /// Load-time 2-stage `Q2G64` draft `lm_head` shadow (`~240 MiB` for 262k vocab)
    /// built lazily on first `ensure_mtp` when `lm_head` is `Q8G64`.
    q2_draft_lm_head: Option<Q2DraftLmHead>,
    planned_mtp_slots: usize,
    /// Elastic prefix-cache UMA bytes actually reserved during MoE residency planning.
    reserved_prefix_cache_bytes: usize,
    /// Consecutive 100%-hit streamed small-M steps; `>= 1` activates 1-CB optimistic mode.
    warm_hit_streak: u64,
    /// Whether the most recent trunk forward pass completed on the zero-miss 1-CB GPU path
    /// (no NVMe expert streaming fallback).
    last_step_used_optimistic_1cb: bool,
    optimistic_aborts: u64,
    mtp_aborts: u64,
    non_expert_gpu_bytes: usize,
    routed_tokens_total: u64,
}

fn can_alias_ffn_hidden_on_moe_inter(
    tc: &crate::config::MistralLarge5TextConfig,
    max_batch: usize,
) -> Option<(usize, usize)> {
    let f32b = size_of::<f32>();
    let ffn_hidden_bytes = max_batch
        .checked_mul(tc.intermediate_size)?
        .checked_mul(f32b)?;
    let max_assign = max_batch.checked_mul(tc.num_experts_per_tok)?;
    let inter_buf_bytes = max_assign
        .checked_mul(tc.moe_intermediate_size)?
        .checked_mul(f32b)?;
    let concurrent_guard = SHARED_SIBLING_MAX_ROWS
        .min(max_batch)
        .checked_mul(tc.num_experts_per_tok)?
        .checked_mul(tc.moe_intermediate_size)?
        .checked_mul(f32b)?;
    let offset = inter_buf_bytes.checked_sub(ffn_hidden_bytes)?;
    if offset >= concurrent_guard && offset.is_multiple_of(16) {
        Some((offset, ffn_hidden_bytes))
    } else {
        None
    }
}

impl MistralLarge5Model {
    /// Open a canonical HF/MLX `mistral_large5` directory onto Metal GPU.
    ///
    /// With default `ExpertResidencyPolicy::Auto`, performs **zero cold routed-expert
    /// reads** and allocates **`0 B` of vision and MTP GPU weights** at `open()`.
    pub fn open(
        dir: &Path,
        options: MistralLarge5RuntimeOptions,
    ) -> Result<Self, MistralLarge5ModelError> {
        if options.kv_format == KvFormat::HqK4V3 {
            return Err(MistralLarge5ModelError::InvalidInput(
                "mistral_large5 does not support KvFormat::HqK4V3; use bf16, int8, or fp32".into(),
            ));
        }
        let config = MistralLarge5Config::from_dir(dir)?;
        let weights = MistralLarge5Weights::open_dir(dir)?;
        let expert_disk_index = weights.build_expert_disk_index(&config)?;
        let norm_centering = check_norm_centering_by_family(&weights, &config)?;

        let (mut linear_formats, embed_format) = weights.collect_weight_formats(
            &config,
            weights.has_mtp_weights(),
            options.include_vision_kernels,
        )?;
        if !linear_formats.contains(&WeightFormat::Mxfp4) {
            linear_formats.push(WeightFormat::Mxfp4);
        }
        if !linear_formats.contains(&WeightFormat::Bf16) {
            linear_formats.push(WeightFormat::Bf16);
        }
        if !linear_formats.contains(&WeightFormat::F32) {
            linear_formats.push(WeightFormat::F32);
        }

        // Open Metal device with every required kernel (Apple10 Metal 4 tensor kernels
        // are automatically skipped by `Device::open` on non-TensorOps hosts).
        let kernels = required_mistral_large5_kernels(
            &linear_formats,
            embed_format,
            true,
            options.include_vision_kernels,
            &options.extra_kernels,
        );
        let device = Device::open(&kernels)?;

        Self::open_with_device(
            device,
            config,
            weights,
            expert_disk_index,
            norm_centering,
            options,
        )
    }

    fn open_with_device(
        device: Device,
        config: MistralLarge5Config,
        weights: MistralLarge5Weights,
        expert_disk_index: ExpertDiskIndex,
        norm_centering: NormCenteringReport,
        options: MistralLarge5RuntimeOptions,
    ) -> Result<Self, MistralLarge5ModelError> {
        // Capture host VM counters BEFORE allocating KV/scratch or uploading weights
        // so `wired_other` and `occupied_other` reflect other processes accurately
        // (`already_wired = 0` with zero double-counting or kernel-wired erasure).
        let startup_vm_snapshot = metal::os::host_vm_snapshot();
        let tc = &config.text_config;
        let max_batch = options.max_batch_tokens.max(1);

        let full_layers = tc.full_attention_layer_count().max(1);
        let kv_layout = KvPoolLayout::new(
            options.kv_format,
            full_layers,
            options.page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        let min_pages = options.max_context.div_ceil(options.page_size).max(2);
        let pool_pages = options
            .kv_pool_pages
            .unwrap_or(min_pages * 2)
            .max(min_pages);
        let kv_pool = KvPagePool::new(&device, kv_layout, pool_pages)?;
        let scratch = allocate_scratch(&device, &config, &options, max_batch, false)?;

        let mut io_transport = PersistentWeightTransport::open(&device, &weights)?;
        let non_expert_gpu_bytes;
        let planned_mtp_slots;
        let mut reserved_prefix_cache_bytes = options.planned_prefix_cache_bytes;
        let embed_tokens;
        let wide_residual_readout_logit;
        let final_norm;
        let lm_head;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);

        struct DeferredMoeLayer {
            layer_idx: usize,
            attn_wide_res: WideResidualGpuWeights,
            input_layernorm: Buffer,
            attn: AttnGpuWeights,
            ffn_wide_res: WideResidualGpuWeights,
            post_attention_layernorm: Buffer,
            shortcut_read_logit: Buffer,
            shortcut_norm: Buffer,
            gate: GpuLinearWeight,
            router_biases: Buffer,
            routed_expert_down_proj: GpuLinearWeight,
            routed_expert_norm: Buffer,
            routed_expert_up_proj: GpuLinearWeight,
            shared_w1: GpuLinearWeight,
            shared_w2: GpuLinearWeight,
            bank: ExpertBankSpans,
        }

        enum StagedLayer {
            Ready(Box<TrunkLayerGpu>),
            DeferredMoe(Box<DeferredMoeLayer>),
        }

        let mut staged_layers: Vec<StagedLayer> = Vec::with_capacity(tc.num_hidden_layers);
        let mut moe_layer_specs: Vec<LayerExpertSpec> = Vec::new();
        {
            let mut uploader =
                MappedMistralLarge5Weights::with_transport(&device, &weights, &mut io_transport);
            let text_c = norm_centering.text_centering;

            embed_tokens = uploader.upload_linear(
                &weights.text_key("embed_tokens"),
                tc.vocab_size,
                tc.hidden_size,
            )?;
            wide_residual_readout_logit = uploader.upload_f32_tensor(
                &weights.text_key("wide_residual_readout.read_logit"),
                tc.num_residual_streams,
            )?;
            final_norm = uploader.upload_norm_f32(
                &weights.text_key("norm.weight"),
                tc.hidden_size,
                text_c,
            )?;
            lm_head = uploader.upload_linear(
                &format!("{}lm_head", weights.prefixes.lm_head),
                tc.vocab_size,
                tc.hidden_size,
            )?;

            for l in 0..tc.num_hidden_layers {
                let p = weights.text_key(&format!("layers.{l}."));
                let attn_wide_res = WideResidualGpuWeights {
                    read_logit: uploader.upload_f32_tensor(
                        &format!("{p}attention_wide_residual.read_logit"),
                        tc.num_residual_streams,
                    )?,
                    write_logit: uploader.upload_f32_tensor(
                        &format!("{p}attention_wide_residual.write_logit"),
                        tc.num_residual_streams,
                    )?,
                    retention_logit: uploader.upload_f32_tensor(
                        &format!("{p}attention_wide_residual.retention_logit"),
                        tc.num_residual_streams,
                    )?,
                };
                let input_layernorm = uploader.upload_norm_f32(
                    &format!("{p}input_layernorm.weight"),
                    tc.hidden_size,
                    text_c,
                )?;

                let attn = match tc.layer_types[l] {
                    MistralLarge5LayerType::LinearAttention => {
                        let wqkv_gate = uploader.upload_linear(
                            &format!("{p}self_attn.wqkv_gate"),
                            tc.gdp_wqkv_gate_dim(),
                            tc.hidden_size,
                        )?;
                        let w_decay_beta = uploader.upload_linear(
                            &format!("{p}self_attn.w_decay_beta"),
                            tc.gdp_decay_beta_dim(),
                            tc.hidden_size,
                        )?;
                        let conv_name = format!("{p}self_attn.conv1d.weight");
                        let conv_meta = weights.tensor(&conv_name)?;
                        validate_conv1d_weight_shape(
                            &conv_name,
                            &conv_meta.shape,
                            tc.gdp_conv_channels(),
                            tc.linear_conv_kernel_dim,
                        )?;
                        let conv_vals = weights.read_tensor_f32(&conv_name)?;
                        let conv1d_weight =
                            device.buffer_from_bytes(&f32_slice_to_bytes(&conv_vals))?;
                        let a_log = uploader.upload_f32_tensor(
                            &format!("{p}self_attn.A_log"),
                            tc.linear_num_key_heads,
                        )?;
                        let dt_bias = uploader.upload_f32_tensor(
                            &format!("{p}self_attn.dt_bias"),
                            tc.linear_num_key_heads,
                        )?;
                        let o_norm = uploader.upload_norm_f32(
                            &format!("{p}self_attn.o_norm.weight"),
                            tc.gdp_o_in_dim(),
                            text_c,
                        )?;
                        let o_proj = uploader.upload_linear(
                            &format!("{p}self_attn.o_proj"),
                            tc.hidden_size,
                            tc.gdp_o_in_dim(),
                        )?;
                        AttnGpuWeights::Linear(Box::new(GdpGpuWeights {
                            proj: GdpProjGpuWeights::Fused(Box::new(GdpFusedProjGpuWeights {
                                wqkv_gate,
                                w_decay_beta,
                            })),
                            conv1d_weight,
                            a_log,
                            dt_bias,
                            o_norm,
                            o_proj,
                        }))
                    }
                    MistralLarge5LayerType::FullAttention => {
                        let qkv_proj = uploader.upload_linear(
                            &format!("{p}self_attn.qkv_proj"),
                            tc.full_attn_qkv_dim(),
                            tc.hidden_size,
                        )?;
                        let o_proj = uploader.upload_linear(
                            &format!("{p}self_attn.o_proj"),
                            tc.hidden_size,
                            tc.full_attn_q_dim(),
                        )?;
                        let indexer = upload_dsa_indexer_opt(
                            &mut uploader,
                            &weights,
                            &format!("{p}self_attn.indexer"),
                            tc,
                        )?;
                        AttnGpuWeights::Full(Box::new(FullAttnGpuWeights {
                            qkv: FullAttnQkvGpuWeights::Fused(qkv_proj),
                            o_proj,
                            indexer,
                        }))
                    }
                };

                match tc.ffn_layer_types[l] {
                    FfnLayerType::None => {
                        staged_layers.push(StagedLayer::Ready(Box::new(TrunkLayerGpu {
                            attn_wide_res,
                            input_layernorm,
                            attn,
                            ffn_wide_res: None,
                            post_attention_layernorm: None,
                            ffn: FfnGpuWeights::None,
                        })));
                    }
                    FfnLayerType::Dense => {
                        let fwr = WideResidualGpuWeights {
                            read_logit: uploader.upload_f32_tensor(
                                &format!("{p}ffn_wide_residual.read_logit"),
                                tc.num_residual_streams,
                            )?,
                            write_logit: uploader.upload_f32_tensor(
                                &format!("{p}ffn_wide_residual.write_logit"),
                                tc.num_residual_streams,
                            )?,
                            retention_logit: uploader.upload_f32_tensor(
                                &format!("{p}ffn_wide_residual.retention_logit"),
                                tc.num_residual_streams,
                            )?,
                        };
                        let pnl = uploader.upload_norm_f32(
                            &format!("{p}post_attention_layernorm.weight"),
                            tc.hidden_size,
                            text_c,
                        )?;
                        let w1 = uploader.upload_linear(
                            &format!("{p}mlp.w1"),
                            tc.intermediate_size,
                            tc.hidden_size,
                        )?;
                        let w2 = uploader.upload_linear(
                            &format!("{p}mlp.w2"),
                            tc.hidden_size,
                            tc.intermediate_size,
                        )?;
                        staged_layers.push(StagedLayer::Ready(Box::new(TrunkLayerGpu {
                            attn_wide_res,
                            input_layernorm,
                            attn,
                            ffn_wide_res: Some(fwr),
                            post_attention_layernorm: Some(pnl),
                            ffn: FfnGpuWeights::Dense(Box::new(DenseFfnGpuWeights { w1, w2 })),
                        })));
                    }
                    FfnLayerType::Moe => {
                        let fwr = WideResidualGpuWeights {
                            read_logit: uploader.upload_f32_tensor(
                                &format!("{p}ffn_wide_residual.read_logit"),
                                tc.num_residual_streams,
                            )?,
                            write_logit: uploader.upload_f32_tensor(
                                &format!("{p}ffn_wide_residual.write_logit"),
                                tc.num_residual_streams,
                            )?,
                            retention_logit: uploader.upload_f32_tensor(
                                &format!("{p}ffn_wide_residual.retention_logit"),
                                tc.num_residual_streams,
                            )?,
                        };
                        let pnl = uploader.upload_norm_f32(
                            &format!("{p}post_attention_layernorm.weight"),
                            tc.hidden_size,
                            text_c,
                        )?;
                        let shortcut_read_logit = uploader.upload_f32_tensor(
                            &format!("{p}mlp.shortcut_wide_residual.read_logit"),
                            tc.num_residual_streams,
                        )?;
                        let shortcut_norm = uploader.upload_norm_f32(
                            &format!("{p}mlp.shortcut_norm.weight"),
                            tc.hidden_size,
                            text_c,
                        )?;
                        let gate = uploader.upload_linear(
                            &format!("{p}mlp.gate"),
                            tc.n_routed_experts,
                            tc.hidden_size,
                        )?;
                        let router_biases = uploader.upload_f32_tensor(
                            &format!("{p}mlp.router_biases"),
                            tc.n_routed_experts,
                        )?;
                        let routed_expert_down_proj = uploader.upload_linear(
                            &format!("{p}mlp.routed_expert_down_proj"),
                            tc.moe_latent_size,
                            tc.hidden_size,
                        )?;
                        let routed_expert_norm = uploader.upload_norm_f32(
                            &format!("{p}mlp.routed_expert_norm.weight"),
                            tc.moe_latent_size,
                            text_c,
                        )?;
                        let routed_expert_up_proj = uploader.upload_linear(
                            &format!("{p}mlp.routed_expert_up_proj"),
                            tc.hidden_size,
                            tc.moe_latent_size,
                        )?;
                        let shared_inter = resolve_shared_expert_intermediate(
                            &weights,
                            &format!("{p}mlp.shared_experts.w1"),
                            tc,
                        )?;
                        let shared_w1 = uploader.upload_linear(
                            &format!("{p}mlp.shared_experts.w1"),
                            shared_inter,
                            tc.hidden_size,
                        )?;
                        let shared_w2 = uploader.upload_linear(
                            &format!("{p}mlp.shared_experts.w2"),
                            tc.hidden_size,
                            shared_inter,
                        )?;

                        let bank = expert_disk_index.trunk_layers[l].clone().ok_or_else(|| {
                            MistralLarge5ModelError::InvalidInput(format!(
                                "missing ExpertBankSpans for MoE layer {l}"
                            ))
                        })?;
                        moe_layer_specs.push(LayerExpertSpec {
                            num_experts: bank.num_experts,
                            top_k: tc.num_experts_per_tok,
                            bytes_per_expert: bank.bytes_per_expert().max(1),
                            visit_weight: 1,
                        });
                        staged_layers.push(StagedLayer::DeferredMoe(Box::new(DeferredMoeLayer {
                            layer_idx: l,
                            attn_wide_res,
                            input_layernorm,
                            attn,
                            ffn_wide_res: fwr,
                            post_attention_layernorm: pnl,
                            shortcut_read_logit,
                            shortcut_norm,
                            gate,
                            router_biases,
                            routed_expert_down_proj,
                            routed_expert_norm,
                            routed_expert_up_proj,
                            shared_w1,
                            shared_w2,
                            bank,
                        })));
                    }
                }
            }

            non_expert_gpu_bytes = uploader.uploaded_bytes();

            // Plan per-layer MoE slot budgets via Context-First live wireable UMA conservation
            // using the exact uploaded non-expert trunk, ScratchArena, KvPagePool, 1-lane
            // GDP/DSA state bytes, upfront speculative GDP snaps, external speculator bytes,
            // and (when `reserve_native_mtp` is enabled) `mtp.layers.0` non-expert + KV/DSA
            // + Q2 draft `lm_head` shadow + 29th MoE layer in ONE unified residency plan.
            let include_mtp_in_plan =
                options.reserve_native_mtp && expert_disk_index.mtp_layer.is_some();
            if let (true, Some(mtp_bank)) = (include_mtp_in_plan, &expert_disk_index.mtp_layer) {
                moe_layer_specs.push(LayerExpertSpec {
                    num_experts: mtp_bank.num_experts,
                    top_k: tc.num_experts_per_tok,
                    bytes_per_expert: mtp_bank.bytes_per_expert().max(1),
                    // `mtp.layers.0` executes `mtp_depth` (`3`) autoregressive steps per
                    // trunk verify round inside 1 CB; weighting by `mtp_depth` prioritizes
                    // full residency for the single MTP layer (`1.59 GiB`) to eliminate
                    // per-round `propose_mtp_1cb` aborts.
                    visit_weight: config.mtp_depth().max(1),
                });
            }

            let planned_gdp_snap_slots = resolve_planned_gdp_snap_slots(&config, &options);
            let gdp_verify_snaps_bytes = if planned_gdp_snap_slots > 0 {
                tc.total_gdp_state_bytes()
                    .saturating_mul(planned_gdp_snap_slots)
            } else {
                0
            };

            let mtp_non_expert_reserve_bytes = if include_mtp_in_plan {
                let mtp_weights = weights.estimate_mtp_non_expert_bytes();
                let mtp_kv_layout = KvPoolLayout::new(
                    options.kv_format,
                    1,
                    options.page_size,
                    tc.num_key_value_heads,
                    tc.head_dim,
                )?;
                let min_pages = options.max_context.div_ceil(options.page_size).max(2);
                let mtp_pool_pages = options
                    .mtp_kv_pool_pages
                    .or(options.kv_pool_pages)
                    .unwrap_or(min_pages * 2)
                    .max(min_pages);
                let mtp_pool_tokens = mtp_pool_pages.saturating_mul(options.page_size.max(1));
                let mtp_kv_bytes = mtp_kv_layout.slot_bytes().saturating_mul(mtp_pool_pages);
                let mtp_dsa_bytes = options
                    .max_context
                    .min(mtp_pool_tokens)
                    .saturating_mul(tc.index_head_dim.saturating_mul(size_of::<u16>()));
                let q2_draft_lm_head_bytes = tc
                    .vocab_size
                    .saturating_mul(tc.hidden_size.div_ceil(QUANT_GROUP_64))
                    .saturating_mul(Q2_G64_BYTES_PER_GROUP);
                mtp_weights
                    .saturating_add(mtp_kv_bytes)
                    .saturating_add(mtp_dsa_bytes)
                    .saturating_add(q2_draft_lm_head_bytes)
            } else {
                0
            };

            let planned_slots: Vec<usize> = if moe_layer_specs.is_empty() {
                Vec::new()
            } else {
                let total_uma = metal::os::total_memory_bytes()
                    .unwrap_or_else(|| device.recommended_max_working_set_bytes());
                let managed_uma = metal::os::managed_memory_bytes().unwrap_or(total_uma);
                let working_set = device.recommended_max_working_set_bytes();
                let os_reserve = blocks::os_reserve_bytes(managed_uma);
                let is_streaming_shards =
                    options.expert_residency != ExpertResidencyPolicy::ForceResident;
                let live_genie_ceiling = startup_vm_snapshot
                    .and_then(|snap| {
                        metal::os::compute_live_wireable_genie_ceiling_for_device(
                            snap,
                            0,
                            os_reserve,
                            Some(working_set),
                            is_streaming_shards,
                        )
                    })
                    .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
                let t_pool_tokens = kv_pool
                    .capacity_pages()
                    .saturating_mul(options.page_size.max(1));
                let one_lane_state_bytes = tc.total_gdp_state_bytes().saturating_add(
                    options
                        .max_context
                        .min(t_pool_tokens)
                        .saturating_mul(tc.dsa_indexer_bytes_per_token()),
                );
                let hard_fixed_non_expert_bytes = non_expert_gpu_bytes
                    .saturating_add(scratch.allocated_bytes())
                    .saturating_add(usize::try_from(kv_pool.total_bytes()).unwrap_or(usize::MAX))
                    .saturating_add(one_lane_state_bytes)
                    .saturating_add(gdp_verify_snaps_bytes)
                    .saturating_add(options.planned_speculator_bytes)
                    .saturating_add(options.planned_extra_uma_bytes)
                    .saturating_add(mtp_non_expert_reserve_bytes);
                let b_moe_min = blocks::moe_cache::moe_min_working_set_bytes(&moe_layer_specs, 0)?;
                let elastic_prefix_reserve = if is_streaming_shards {
                    let anon_ceil =
                        blocks::moe_cache::anon_vm_ceiling_bytes(working_set, managed_uma);
                    let safe_budget = blocks::moe_cache::safe_uma_budget_bytes(
                        working_set,
                        managed_uma,
                        blocks::moe_cache::DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
                    );
                    let mut ceiling = safe_budget.min(anon_ceil);
                    if let Some(live) = live_genie_ceiling {
                        ceiling = ceiling.min(live);
                    }
                    compute_elastic_prefix_cache_reserve_bytes(
                        options.planned_prefix_cache_bytes,
                        ceiling,
                        hard_fixed_non_expert_bytes,
                        b_moe_min,
                    )
                } else {
                    options.planned_prefix_cache_bytes
                };
                reserved_prefix_cache_bytes = elastic_prefix_reserve;
                let fixed_non_expert_bytes =
                    hard_fixed_non_expert_bytes.saturating_add(elastic_prefix_reserve);
                let effective_policy = match options.expert_residency {
                    ExpertResidencyPolicy::CappedBytes(cap) => {
                        ExpertResidencyPolicy::CappedBytes(cap.max(b_moe_min))
                    }
                    other => other,
                };
                let effective_auto_cap = options.auto_expert_pool_cap_bytes.map(|cap| {
                    if include_mtp_in_plan {
                        cap.saturating_add(expert_disk_index.total_mtp_expert_bytes())
                    } else {
                        cap
                    }
                });
                let plan_inputs = ContextFirstResidencyInputs::new(
                    working_set,
                    managed_uma,
                    fixed_non_expert_bytes,
                    0,
                    moe_layer_specs,
                    effective_policy,
                )
                .with_auto_expert_pool_cap_bytes(effective_auto_cap)
                .with_live_genie_ceiling_bytes(live_genie_ceiling);
                let plan = plan_moe_residency_context_first(&plan_inputs)?;
                plan.layer_slots
            };

            let mut moe_ord = 0usize;
            for staged in staged_layers {
                match staged {
                    StagedLayer::Ready(layer) => layers.push(*layer),
                    StagedLayer::DeferredMoe(dm) => {
                        let _ = dm.layer_idx;
                        let planned = planned_slots
                            .get(moe_ord)
                            .copied()
                            .unwrap_or(dm.bank.num_experts);
                        moe_ord += 1;
                        let slot_count = match options.expert_residency {
                            ExpertResidencyPolicy::ForceResident => dm.bank.num_experts,
                            ExpertResidencyPolicy::Auto | ExpertResidencyPolicy::CappedBytes(_) => {
                                match options.streamed_slots_per_layer {
                                    Some(explicit) => explicit
                                        .min(planned)
                                        .clamp(tc.num_experts_per_tok, dm.bank.num_experts),
                                    None => {
                                        planned.clamp(tc.num_experts_per_tok, dm.bank.num_experts)
                                    }
                                }
                            }
                        };
                        let runtime = init_moe_layer_runtime(
                            &device,
                            &mut uploader,
                            dm.bank,
                            slot_count,
                            options.expert_residency == ExpertResidencyPolicy::ForceResident,
                        )?;
                        layers.push(TrunkLayerGpu {
                            attn_wide_res: dm.attn_wide_res,
                            input_layernorm: dm.input_layernorm,
                            attn: dm.attn,
                            ffn_wide_res: Some(dm.ffn_wide_res),
                            post_attention_layernorm: Some(dm.post_attention_layernorm),
                            ffn: FfnGpuWeights::Moe(Box::new(MoeFfnGpuWeights {
                                shortcut_read_logit: dm.shortcut_read_logit,
                                shortcut_norm: dm.shortcut_norm,
                                gate: dm.gate,
                                router_biases: dm.router_biases,
                                routed_expert_down_proj: dm.routed_expert_down_proj,
                                routed_expert_norm: dm.routed_expert_norm,
                                routed_expert_up_proj: dm.routed_expert_up_proj,
                                shared_w1: dm.shared_w1,
                                shared_w2: dm.shared_w2,
                                runtime,
                            })),
                        });
                    }
                }
            }

            planned_mtp_slots = if include_mtp_in_plan {
                planned_slots.get(moe_ord).copied().unwrap_or(0)
            } else {
                0
            };
        }

        // Enable `F_NOCACHE` on shard FDs ONLY when streamed MoE is active (never
        // during full-resident sequential bulk load above) so cold expert reads
        // bypass XNU's VFS Unified Buffer Cache even when `GENIE_IO_TRANSPORT=metal`.
        let has_streamed_moe = layers.iter().any(|l| match &l.ffn {
            FfnGpuWeights::Moe(m) => !m.runtime.promoted_full,
            _ => false,
        });
        if has_streamed_moe {
            io_transport.set_nocache_hint();
        }

        Ok(Self {
            device,
            config,
            options,
            weights,
            gguf_weights: None,
            io_transport,
            expert_disk_index,
            norm_centering,
            kv_pool,
            embed_tokens,
            layers,
            wide_residual_readout_logit,
            final_norm,
            lm_head,
            scratch,
            vision_encoder: None,
            mtp_module: None,
            q2_draft_lm_head: None,
            planned_mtp_slots,
            reserved_prefix_cache_bytes,
            warm_hit_streak: 0,
            last_step_used_optimistic_1cb: false,
            optimistic_aborts: 0,
            mtp_aborts: 0,
            non_expert_gpu_bytes,
            routed_tokens_total: 0,
        })
    }

    /// Open a `nemochonk` (`NemoChonk-Nano-95B`) GGUF v3 checkpoint onto Metal GPU,
    /// auto-discovering any compatible lazy companion `pixtral` `mmproj` (`0 B` vision
    /// UMA on text-only traffic).
    pub fn open_gguf(
        path: impl AsRef<Path>,
        options: MistralLarge5RuntimeOptions,
    ) -> Result<Self, MistralLarge5ModelError> {
        let gguf = MistralLarge5GgufWeights::open(path)?;
        Self::from_gguf_weights(gguf, options)
    }

    /// Open a `nemochonk` GGUF v3 checkpoint with an optional explicit `pixtral` `mmproj` path.
    pub fn open_gguf_with_mmproj(
        path: impl AsRef<Path>,
        explicit_mmproj: Option<&Path>,
        options: MistralLarge5RuntimeOptions,
    ) -> Result<Self, MistralLarge5ModelError> {
        let gguf = MistralLarge5GgufWeights::open_with_mmproj(path, explicit_mmproj)?;
        Self::from_gguf_weights(gguf, options)
    }

    /// Build a Metal GPU [`MistralLarge5Model`] from header-validated [`MistralLarge5GgufWeights`].
    ///
    /// Maps backbone shards zero-copy (`MAP_PRIVATE` + `makeBufferWithBytesNoCopy`) when
    /// running `FullResident` (so routed experts use `0 B` duplicate allocation via
    /// `MoePoolBacking::ZeroCopyGgml`), or streams routed experts on-demand into bounded
    /// 2-matrix `SingleRaw` `MoeLayerSlotPool` slots under `F_NOCACHE` when UMA-constrained.
    /// Vision `mmproj` remains completely unmapped (`0 B` UMA) until [`Self::ensure_vision_encoder`].
    pub fn from_gguf_weights(
        gguf: MistralLarge5GgufWeights,
        options: MistralLarge5RuntimeOptions,
    ) -> Result<Self, MistralLarge5ModelError> {
        if options.kv_format == KvFormat::HqK4V3 {
            return Err(MistralLarge5ModelError::InvalidInput(
                "mistral_large5 does not support KvFormat::HqK4V3; use bf16, int8, or fp32".into(),
            ));
        }
        let startup_vm_snapshot = metal::os::host_vm_snapshot();
        let config = gguf.config.clone();
        let tc = &config.text_config;
        let max_batch = options.max_batch_tokens.max(1);

        let kernels = required_mistral_large5_gguf_kernels(
            &gguf.dense_ggml_formats,
            gguf.embed_ggml_format,
            &gguf.moe_ggml_formats,
            true,
            options.include_vision_kernels,
            &options.extra_kernels,
        );
        let device = Device::open(&kernels)?;

        let full_layers = tc.full_attention_layer_count().max(1);
        let kv_layout = KvPoolLayout::new(
            options.kv_format,
            full_layers,
            options.page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        let min_pages = options.max_context.div_ceil(options.page_size).max(2);
        let pool_pages = options
            .kv_pool_pages
            .unwrap_or(min_pages * 2)
            .max(min_pages);
        let kv_pool = KvPagePool::new(&device, kv_layout, pool_pages)?;
        let scratch = allocate_scratch(&device, &config, &options, max_batch, true)?;

        let weights_compat = MistralLarge5Weights::from_gguf(&gguf);
        let mut io_transport = PersistentWeightTransport::open(&device, &weights_compat)?;
        let expert_disk_index = gguf.expert_disk_index.clone();

        // Plan Context-First per-layer MoE slot budgets BEFORE deciding whether to map
        // shards zero-copy (FullResident) vs stream bounded SingleRaw slots.
        let mut moe_layer_specs: Vec<LayerExpertSpec> = Vec::new();
        for (_, bank) in &expert_disk_index.moe_layers {
            moe_layer_specs.push(LayerExpertSpec {
                num_experts: bank.num_experts,
                top_k: tc.num_experts_per_tok,
                bytes_per_expert: bank.bytes_per_expert().max(1),
                visit_weight: 1,
            });
        }
        let mut reserved_prefix_cache_bytes = options.planned_prefix_cache_bytes;
        let planned_gdp_snap_slots = resolve_planned_gdp_snap_slots(&config, &options);
        let gdp_verify_snaps_bytes = if planned_gdp_snap_slots > 0 {
            tc.total_gdp_state_bytes()
                .saturating_mul(planned_gdp_snap_slots)
        } else {
            0
        };
        let total_uma = metal::os::total_memory_bytes()
            .unwrap_or_else(|| device.recommended_max_working_set_bytes());
        let managed_uma = metal::os::managed_memory_bytes().unwrap_or(total_uma);
        let mut ubc_reserve_active = false;
        let planned_slots: Vec<usize> = if moe_layer_specs.is_empty() {
            Vec::new()
        } else {
            let working_set = device.recommended_max_working_set_bytes();
            let os_reserve = blocks::os_reserve_bytes(managed_uma);
            let t_pool_tokens = kv_pool
                .capacity_pages()
                .saturating_mul(options.page_size.max(1));
            let one_lane_state_bytes = tc.total_gdp_state_bytes().saturating_add(
                options
                    .max_context
                    .min(t_pool_tokens)
                    .saturating_mul(tc.dsa_indexer_bytes_per_token()),
            );
            let hard_fixed_non_expert_bytes = gguf
                .non_expert_trunk_bytes
                .saturating_add(scratch.allocated_bytes())
                .saturating_add(usize::try_from(kv_pool.total_bytes()).unwrap_or(usize::MAX))
                .saturating_add(one_lane_state_bytes)
                .saturating_add(gdp_verify_snaps_bytes)
                .saturating_add(options.planned_speculator_bytes)
                .saturating_add(options.planned_extra_uma_bytes);
            let total_routed_bytes: usize = moe_layer_specs.iter().fold(0usize, |acc, s| {
                acc.saturating_add(s.num_experts.saturating_mul(s.bytes_per_expert))
            });
            let safe_budget = blocks::moe_cache::safe_uma_budget_bytes(
                working_set,
                managed_uma,
                blocks::moe_cache::DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
            );
            let non_streaming_live_ceiling = startup_vm_snapshot
                .and_then(|snap| {
                    metal::os::compute_live_wireable_genie_ceiling_for_device(
                        snap,
                        0,
                        os_reserve,
                        Some(working_set),
                        false,
                    )
                })
                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
            let non_streaming_ceiling =
                non_streaming_live_ceiling.map_or(safe_budget, |live| safe_budget.min(live));

            // Zero-copy `MAP_PRIVATE` GGUF shards are read-only file-backed clean
            // pages (`0 B` anonymous `SlotPool`, `0 B` UBC streaming traffic).
            // Check whether full-resident zero-copy fits under the non-streaming
            // physical UMA ceiling BEFORE subtracting `B_ubc_reserve` or clamping
            // file-backed weights to the 60% anonymous `SlotPool` ceiling.
            let zero_copy_full_fits =
                matches!(options.expert_residency, ExpertResidencyPolicy::Auto)
                    && options.streamed_slots_per_layer.is_none()
                    && options
                        .auto_expert_pool_cap_bytes
                        .is_none_or(|cap| cap >= total_routed_bytes)
                    && hard_fixed_non_expert_bytes.saturating_add(total_routed_bytes)
                        <= non_streaming_ceiling;

            if zero_copy_full_fits {
                moe_layer_specs.iter().map(|s| s.num_experts).collect()
            } else {
                let is_streaming_shards =
                    options.expert_residency != ExpertResidencyPolicy::ForceResident;
                let live_genie_ceiling = startup_vm_snapshot
                    .and_then(|snap| {
                        metal::os::compute_live_wireable_genie_ceiling_for_device(
                            snap,
                            0,
                            os_reserve,
                            Some(working_set),
                            is_streaming_shards,
                        )
                    })
                    .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
                ubc_reserve_active = is_streaming_shards && live_genie_ceiling.is_some();
                let b_moe_min = blocks::moe_cache::moe_min_working_set_bytes(&moe_layer_specs, 0)?;
                let elastic_prefix_reserve = if is_streaming_shards {
                    let anon_ceil =
                        blocks::moe_cache::anon_vm_ceiling_bytes(working_set, managed_uma);
                    let mut ceiling = safe_budget.min(anon_ceil);
                    if let Some(live) = live_genie_ceiling {
                        ceiling = ceiling.min(live);
                    }
                    compute_elastic_prefix_cache_reserve_bytes(
                        options.planned_prefix_cache_bytes,
                        ceiling,
                        hard_fixed_non_expert_bytes,
                        b_moe_min,
                    )
                } else {
                    options.planned_prefix_cache_bytes
                };
                reserved_prefix_cache_bytes = elastic_prefix_reserve;
                let fixed_non_expert_bytes =
                    hard_fixed_non_expert_bytes.saturating_add(elastic_prefix_reserve);
                let effective_policy = match options.expert_residency {
                    ExpertResidencyPolicy::CappedBytes(cap) => {
                        ExpertResidencyPolicy::CappedBytes(cap.max(b_moe_min))
                    }
                    other => other,
                };
                let plan_inputs = ContextFirstResidencyInputs::new(
                    working_set,
                    managed_uma,
                    fixed_non_expert_bytes,
                    0,
                    moe_layer_specs,
                    effective_policy,
                )
                .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
                .with_live_genie_ceiling_bytes(live_genie_ceiling);
                let plan = plan_moe_residency_context_first(&plan_inputs)?;
                plan.layer_slots
            }
        };

        let resolved_slots: Vec<usize> = expert_disk_index
            .moe_layers
            .iter()
            .enumerate()
            .map(|(ord, (_, bank))| {
                let planned = planned_slots.get(ord).copied().unwrap_or(bank.num_experts);
                match options.expert_residency {
                    ExpertResidencyPolicy::ForceResident => bank.num_experts,
                    ExpertResidencyPolicy::Auto | ExpertResidencyPolicy::CappedBytes(_) => {
                        match options.streamed_slots_per_layer {
                            Some(explicit) => explicit
                                .min(planned)
                                .clamp(tc.num_experts_per_tok, bank.num_experts),
                            None => planned.clamp(tc.num_experts_per_tok, bank.num_experts),
                        }
                    }
                }
            })
            .collect();
        let is_streamed = resolved_slots
            .iter()
            .zip(expert_disk_index.moe_layers.iter())
            .any(|(&slots, (_, bank))| slots < bank.num_experts);

        // Zero-copy map backbone GGUF shards ONLY when full-resident (`!is_streamed`);
        // in streamed mode, read dense trunk tensors individually so giant multi-shard
        // MoE files are never wired into `MTLResidencySet`.
        let shard_buffers: Vec<Option<Buffer>> = if is_streamed {
            vec![None; gguf.backbone_shard_paths.len()]
        } else {
            gguf.backbone_shard_paths
                .iter()
                .map(|p| map_gguf_shard_zero_copy(&device, p))
                .collect()
        };

        let non_expert_gpu_bytes = std::cell::Cell::new(0usize);
        let upload_gguf_linear = |name: &str,
                                  out_f: usize,
                                  in_f: usize|
         -> Result<GpuLinearWeight, MistralLarge5ModelError> {
            let st = gguf
                .shards
                .tensor(name)
                .ok_or_else(|| MistralLarge5WeightsError::MissingTensor(name.to_string()))?;
            if st.info.dims != [in_f as u64, out_f as u64] {
                return Err(MistralLarge5WeightsError::ShapeMismatch {
                    tensor: name.to_string(),
                    expected: format!("[{in_f}, {out_f}]"),
                    actual: st.info.dims.iter().map(|&d| d as usize).collect(),
                }
                .into());
            }
            let byte_len = usize::try_from(st.info.byte_len).map_err(|_| {
                MistralLarge5ModelError::InvalidInput(format!("{name}: byte_len overflows usize"))
            })?;
            let sb = shard_buffers.get(st.shard_index).and_then(Option::as_ref);
            let weight = match st.info.ggml_type {
                GgmlType::F32 => {
                    let buf = if let Some(shard_buf) = sb {
                        let off = st.info.data_offset as usize;
                        if off.is_multiple_of(16) && off.saturating_add(byte_len) <= shard_buf.len()
                        {
                            shard_buf.byte_slice(off, byte_len)?
                        } else {
                            let raw =
                                gguf.read_file_span(st.shard_index, st.info.data_offset, byte_len)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw =
                            gguf.read_file_span(st.shard_index, st.info.data_offset, byte_len)?;
                        device.buffer_from_bytes(&raw)?
                    };
                    GpuLinearWeight::F32 {
                        weight: buf,
                        out_features: out_f,
                        in_features: in_f,
                    }
                }
                GgmlType::Bf16 => {
                    let buf = if let Some(shard_buf) = sb {
                        let off = st.info.data_offset as usize;
                        if off.is_multiple_of(16) && off.saturating_add(byte_len) <= shard_buf.len()
                        {
                            shard_buf.byte_slice(off, byte_len)?
                        } else {
                            let raw =
                                gguf.read_file_span(st.shard_index, st.info.data_offset, byte_len)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw =
                            gguf.read_file_span(st.shard_index, st.info.data_offset, byte_len)?;
                        device.buffer_from_bytes(&raw)?
                    };
                    GpuLinearWeight::Bf16 {
                        weight: buf,
                        out_features: out_f,
                        in_features: in_f,
                    }
                }
                ty => {
                    let fmt = ggml_type_to_weight_format(ty).ok_or_else(|| {
                        MistralLarge5WeightsError::UnsupportedDtype(format!(
                            "{name}: unsupported GGML linear type {ty:?}"
                        ))
                    })?;
                    let (buf, byte_offset) = if let Some(shard_buf) = sb {
                        let off = usize::try_from(st.info.data_offset).map_err(|_| {
                            MistralLarge5WeightsError::InvalidSafetensors(format!(
                                "{name}: GGUF data offset {} overflows usize",
                                st.info.data_offset
                            ))
                        })?;
                        if off
                            .checked_add(byte_len)
                            .is_none_or(|end| end > shard_buf.len())
                        {
                            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                                "{name}: GGUF span [{off}..+{byte_len}) exceeds mapped shard length {}",
                                shard_buf.len()
                            ))
                            .into());
                        }
                        (shard_buf.clone(), st.info.data_offset)
                    } else {
                        let raw =
                            gguf.read_file_span(st.shard_index, st.info.data_offset, byte_len)?;
                        (device.buffer_from_bytes(&raw)?, 0u64)
                    };
                    GpuLinearWeight::Ggml {
                        format: fmt,
                        weight: buf,
                        byte_offset,
                        byte_len,
                        out_features: out_f,
                        in_features: in_f,
                    }
                }
            };
            non_expert_gpu_bytes.set(
                non_expert_gpu_bytes
                    .get()
                    .saturating_add(weight.gpu_bytes()),
            );
            Ok(weight)
        };

        let upload_f32_vec = |vals: &[f32]| -> Result<Buffer, MistralLarge5ModelError> {
            let buf = device.buffer_from_bytes(&f32_slice_to_bytes(vals))?;
            non_expert_gpu_bytes.set(non_expert_gpu_bytes.get().saturating_add(buf.len()));
            Ok(buf)
        };
        let upload_f32_tensor =
            |name: &str, expected_len: usize| -> Result<Buffer, MistralLarge5ModelError> {
                let vals = gguf.read_tensor_f32(name)?;
                if vals.len() != expected_len {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: name.to_string(),
                        expected: format!("[{expected_len}]"),
                        actual: vec![vals.len()],
                    }
                    .into());
                }
                upload_f32_vec(&vals)
            };
        let upload_text_norm =
            |name: &str, expected_len: usize| -> Result<Buffer, MistralLarge5ModelError> {
                let vals = gguf.read_tensor_f32(name)?;
                if vals.len() != expected_len {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: name.to_string(),
                        expected: format!("[{expected_len}]"),
                        actual: vec![vals.len()],
                    }
                    .into());
                }
                validate_nemochonk_text_norm_scale(name, &vals)?;
                upload_f32_vec(&vals)
            };

        let h = tc.hidden_size;
        let s = tc.num_residual_streams;
        let g_heads = tc.linear_num_key_heads;
        let dk = tc.linear_key_head_dim;
        let dv = tc.linear_value_head_dim;
        let steps = tc.linear_num_householder;
        let q_dim_gdp = g_heads * dk;
        let k_dim_gdp = g_heads * steps * dk;
        let v_dim_gdp = g_heads * steps * dv;
        let gate_dim_gdp = g_heads * dv;
        let beta_dim_gdp = g_heads * steps;
        let conv_k = tc.linear_conv_kernel_dim;
        let full_q_dim = tc.full_attn_q_dim();
        let full_kv_dim = tc.num_key_value_heads * tc.head_dim;

        let embed_tokens = upload_gguf_linear("token_embd.weight", tc.vocab_size, h)?;
        let hc_head_read = invert_gguf_hc_read_weights(
            "hc_head_read.weight",
            &gguf.read_tensor_f32("hc_head_read.weight")?,
            s,
        )?;
        let wide_residual_readout_logit = upload_f32_vec(&hc_head_read)?;
        let final_norm = upload_text_norm("output_norm.weight", h)?;
        let lm_head = if tc.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            upload_gguf_linear("output.weight", tc.vocab_size, h)?
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut moe_ord = 0usize;
        for l in 0..tc.num_hidden_layers {
            let p = format!("blk.{l}.");
            let attn_wide_res = WideResidualGpuWeights {
                read_logit: {
                    let raw = gguf.read_tensor_f32(&format!("{p}hc_attn_read.weight"))?;
                    upload_f32_vec(&invert_gguf_hc_read_weights(
                        &format!("{p}hc_attn_read.weight"),
                        &raw,
                        s,
                    )?)?
                },
                write_logit: {
                    let raw = gguf.read_tensor_f32(&format!("{p}hc_attn_write.weight"))?;
                    upload_f32_vec(&invert_gguf_hc_write_weights(
                        &format!("{p}hc_attn_write.weight"),
                        &raw,
                        s,
                    )?)?
                },
                retention_logit: {
                    let raw = gguf.read_tensor_f32(&format!("{p}hc_attn_mix.weight"))?;
                    upload_f32_vec(&invert_gguf_hc_mix_weights(
                        &format!("{p}hc_attn_mix.weight"),
                        &raw,
                        s,
                    )?)?
                },
            };
            let input_layernorm = upload_text_norm(&format!("{p}attn_norm.weight"), h)?;

            let attn = match tc.layer_types[l] {
                MistralLarge5LayerType::LinearAttention => {
                    let wq = upload_gguf_linear(&format!("{p}attn_q.weight"), q_dim_gdp, h)?;
                    let wk = upload_gguf_linear(&format!("{p}attn_k.weight"), k_dim_gdp, h)?;
                    let wv = upload_gguf_linear(&format!("{p}attn_v.weight"), v_dim_gdp, h)?;
                    let wgate =
                        upload_gguf_linear(&format!("{p}attn_gate.weight"), gate_dim_gdp, h)?;
                    let w_alpha = upload_gguf_linear(&format!("{p}ssm_alpha.weight"), g_heads, h)?;
                    let w_beta =
                        upload_gguf_linear(&format!("{p}ssm_beta.weight"), beta_dim_gdp, h)?;
                    let raw_conv = gguf.read_tensor_f32(&format!("{p}ssm_conv1d.weight"))?;
                    let conv_reordered = unreorder_gguf_ssm_conv1d_weights(
                        &raw_conv, g_heads, steps, dk, dv, conv_k,
                    )?;
                    let conv1d_weight = upload_f32_vec(&conv_reordered)?;
                    let raw_a = gguf.read_tensor_f32(&format!("{p}ssm_a.weight"))?;
                    let a_log_vals =
                        invert_gguf_ssm_a_weights(&format!("{p}ssm_a.weight"), &raw_a, g_heads)?;
                    let a_log = upload_f32_vec(&a_log_vals)?;
                    let dt_bias = upload_f32_tensor(&format!("{p}ssm_dt.bias"), g_heads)?;
                    let o_norm = upload_text_norm(&format!("{p}ssm_norm.weight"), gate_dim_gdp)?;
                    let o_proj =
                        upload_gguf_linear(&format!("{p}attn_output.weight"), h, gate_dim_gdp)?;
                    AttnGpuWeights::Linear(Box::new(GdpGpuWeights {
                        proj: GdpProjGpuWeights::Split(Box::new(GdpSplitProjGpuWeights {
                            wq,
                            wk,
                            wv,
                            wgate,
                            w_alpha,
                            w_beta,
                        })),
                        conv1d_weight,
                        a_log,
                        dt_bias,
                        o_norm,
                        o_proj,
                    }))
                }
                MistralLarge5LayerType::FullAttention => {
                    let wq = upload_gguf_linear(&format!("{p}attn_q.weight"), full_q_dim, h)?;
                    let wk = upload_gguf_linear(&format!("{p}attn_k.weight"), full_kv_dim, h)?;
                    let wv = upload_gguf_linear(&format!("{p}attn_v.weight"), full_kv_dim, h)?;
                    let o_proj =
                        upload_gguf_linear(&format!("{p}attn_output.weight"), h, full_q_dim)?;
                    let indexer = if gguf
                        .shards
                        .tensor(&format!("{p}indexer.attn_q_b.weight"))
                        .is_some()
                    {
                        let wq_b = upload_gguf_linear(
                            &format!("{p}indexer.attn_q_b.weight"),
                            tc.index_n_heads * tc.index_head_dim,
                            h,
                        )?;
                        let idx_wk = upload_gguf_linear(
                            &format!("{p}indexer.attn_k.weight"),
                            tc.index_head_dim,
                            h,
                        )?;
                        let weights_proj = upload_gguf_linear(
                            &format!("{p}indexer.proj.weight"),
                            tc.index_n_heads,
                            h,
                        )?;
                        let q_input_norm_w =
                            upload_f32_tensor(&format!("{p}indexer.q_norm.weight"), h)?;
                        let q_input_norm_b =
                            upload_f32_tensor(&format!("{p}indexer.q_norm.bias"), h)?;
                        let k_norm_w = upload_f32_tensor(
                            &format!("{p}indexer.k_norm.weight"),
                            tc.index_head_dim,
                        )?;
                        let k_norm_b = upload_f32_tensor(
                            &format!("{p}indexer.k_norm.bias"),
                            tc.index_head_dim,
                        )?;
                        Some(DsaIndexerGpuWeights {
                            wq_b,
                            wk: idx_wk,
                            weights_proj,
                            q_input_norm_w,
                            q_input_norm_b,
                            k_norm_w,
                            k_norm_b,
                        })
                    } else {
                        None
                    };
                    AttnGpuWeights::Full(Box::new(FullAttnGpuWeights {
                        qkv: FullAttnQkvGpuWeights::Split(Box::new(FullAttnSplitQkvGpuWeights {
                            wq,
                            wk,
                            wv,
                        })),
                        o_proj,
                        indexer,
                    }))
                }
            };

            let (ffn_wide_res, post_attention_layernorm, ffn) = match tc.ffn_layer_types[l] {
                FfnLayerType::None => (None, None, FfnGpuWeights::None),
                FfnLayerType::Dense => {
                    let fwr = WideResidualGpuWeights {
                        read_logit: {
                            let raw = gguf.read_tensor_f32(&format!("{p}hc_ffn_read.weight"))?;
                            upload_f32_vec(&invert_gguf_hc_read_weights(
                                &format!("{p}hc_ffn_read.weight"),
                                &raw,
                                s,
                            )?)?
                        },
                        write_logit: {
                            let raw = gguf.read_tensor_f32(&format!("{p}hc_ffn_write.weight"))?;
                            upload_f32_vec(&invert_gguf_hc_write_weights(
                                &format!("{p}hc_ffn_write.weight"),
                                &raw,
                                s,
                            )?)?
                        },
                        retention_logit: {
                            let raw = gguf.read_tensor_f32(&format!("{p}hc_ffn_mix.weight"))?;
                            upload_f32_vec(&invert_gguf_hc_mix_weights(
                                &format!("{p}hc_ffn_mix.weight"),
                                &raw,
                                s,
                            )?)?
                        },
                    };
                    let pnl = upload_text_norm(&format!("{p}ffn_norm.weight"), h)?;
                    let w1 =
                        upload_gguf_linear(&format!("{p}ffn_up.weight"), tc.intermediate_size, h)?;
                    let w2 = upload_gguf_linear(
                        &format!("{p}ffn_down.weight"),
                        h,
                        tc.intermediate_size,
                    )?;
                    (
                        Some(fwr),
                        Some(pnl),
                        FfnGpuWeights::Dense(Box::new(DenseFfnGpuWeights { w1, w2 })),
                    )
                }
                FfnLayerType::Moe => {
                    let fwr = WideResidualGpuWeights {
                        read_logit: {
                            let raw = gguf.read_tensor_f32(&format!("{p}hc_ffn_read.weight"))?;
                            upload_f32_vec(&invert_gguf_hc_read_weights(
                                &format!("{p}hc_ffn_read.weight"),
                                &raw,
                                s,
                            )?)?
                        },
                        write_logit: {
                            let raw = gguf.read_tensor_f32(&format!("{p}hc_ffn_write.weight"))?;
                            upload_f32_vec(&invert_gguf_hc_write_weights(
                                &format!("{p}hc_ffn_write.weight"),
                                &raw,
                                s,
                            )?)?
                        },
                        retention_logit: {
                            let raw = gguf.read_tensor_f32(&format!("{p}hc_ffn_mix.weight"))?;
                            upload_f32_vec(&invert_gguf_hc_mix_weights(
                                &format!("{p}hc_ffn_mix.weight"),
                                &raw,
                                s,
                            )?)?
                        },
                    };
                    let pnl = upload_text_norm(&format!("{p}ffn_norm.weight"), h)?;
                    let shortcut_read_logit = {
                        let raw = gguf.read_tensor_f32(&format!("{p}hc_moe_read.weight"))?;
                        upload_f32_vec(&invert_gguf_hc_read_weights(
                            &format!("{p}hc_moe_read.weight"),
                            &raw,
                            s,
                        )?)?
                    };
                    let shortcut_norm =
                        upload_text_norm(&format!("{p}ffn_pre_exp_norm.weight"), h)?;
                    let gate = upload_gguf_linear(
                        &format!("{p}ffn_gate_inp.weight"),
                        tc.n_routed_experts,
                        h,
                    )?;
                    let router_biases =
                        upload_f32_tensor(&format!("{p}exp_probs_b.bias"), tc.n_routed_experts)?;
                    let routed_expert_down_proj = upload_gguf_linear(
                        &format!("{p}ffn_latent_down.weight"),
                        tc.moe_latent_size,
                        h,
                    )?;
                    let routed_expert_norm = upload_text_norm(
                        &format!("{p}ffn_routed_norm.weight"),
                        tc.moe_latent_size,
                    )?;
                    let routed_expert_up_proj = upload_gguf_linear(
                        &format!("{p}ffn_latent_up.weight"),
                        h,
                        tc.moe_latent_size,
                    )?;
                    let shared_inter = tc.moe_intermediate_size * tc.n_shared_experts;
                    let shared_w1 =
                        upload_gguf_linear(&format!("{p}ffn_up_shexp.weight"), shared_inter, h)?;
                    let shared_w2 =
                        upload_gguf_linear(&format!("{p}ffn_down_shexp.weight"), h, shared_inter)?;
                    let bank = expert_disk_index.trunk_layers[l].clone().ok_or_else(|| {
                        MistralLarge5ModelError::InvalidInput(format!(
                            "missing ExpertBankSpans for GGUF MoE layer {l}"
                        ))
                    })?;
                    let slot_count = resolved_slots
                        .get(moe_ord)
                        .copied()
                        .unwrap_or(bank.num_experts);
                    moe_ord += 1;
                    let runtime = init_ggml_moe_layer_runtime(
                        &device,
                        &weights_compat,
                        &mut io_transport,
                        &shard_buffers,
                        bank,
                        slot_count,
                        !is_streamed,
                    )?;
                    (
                        Some(fwr),
                        Some(pnl),
                        FfnGpuWeights::Moe(Box::new(MoeFfnGpuWeights {
                            shortcut_read_logit,
                            shortcut_norm,
                            gate,
                            router_biases,
                            routed_expert_down_proj,
                            routed_expert_norm,
                            routed_expert_up_proj,
                            shared_w1,
                            shared_w2,
                            runtime,
                        })),
                    )
                }
            };

            layers.push(TrunkLayerGpu {
                attn_wide_res,
                input_layernorm,
                attn,
                ffn_wide_res,
                post_attention_layernorm,
                ffn,
            });
        }

        let has_streamed_moe = layers.iter().any(|l| match &l.ffn {
            FfnGpuWeights::Moe(m) => !m.runtime.promoted_full,
            _ => false,
        });
        // Keep XNU UBC enabled on `PreadTransport` shards when `B_ubc_reserve`
        // actively protects `vm_page_filecache_min` on >32 GiB hosts under
        // normal VM pressure so evicted/adjacent ~50 KiB GGML expert slices hit
        // RAM page cache instead of raw NVMe. Enforce `F_NOCACHE` on `<= 32 GiB`
        // hosts, elevated VM pressure, or `GENIE_IO_TRANSPORT=metal`.
        let metal_io_override = std::env::var(metal::io::IO_TRANSPORT_ENV)
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("metal"));
        let keep_ubc_for_streamed = ubc_reserve_active
            && managed_uma > (32u64 << 30)
            && metal::os::vm_pressure_level().unwrap_or(2) == 1
            && !metal_io_override;
        if has_streamed_moe && !keep_ubc_for_streamed {
            io_transport.set_nocache_hint();
        }

        let norm_centering = NormCenteringReport {
            text_centering: NormWeightCentering::OneCentered,
            text_sample_means: vec![1.0],
            vision_attention_centering: None,
            vision_attention_sample_means: Vec::new(),
            vision_ffn_centering: None,
            vision_ffn_sample_means: Vec::new(),
            warnings: Vec::new(),
        };

        Ok(Self {
            device,
            config,
            options,
            weights: weights_compat,
            gguf_weights: Some(gguf),
            io_transport,
            expert_disk_index,
            norm_centering,
            kv_pool,
            embed_tokens,
            layers,
            wide_residual_readout_logit,
            final_norm,
            lm_head,
            scratch,
            vision_encoder: None,
            mtp_module: None,
            q2_draft_lm_head: None,
            planned_mtp_slots: 0,
            reserved_prefix_cache_bytes,
            warm_hit_streak: 0,
            last_step_used_optimistic_1cb: false,
            optimistic_aborts: 0,
            mtp_aborts: 0,
            non_expert_gpu_bytes: non_expert_gpu_bytes.get(),
            routed_tokens_total: 0,
        })
    }

    pub const fn device(&self) -> &Device {
        &self.device
    }

    pub const fn config(&self) -> &MistralLarge5Config {
        &self.config
    }

    pub const fn weights(&self) -> &MistralLarge5Weights {
        &self.weights
    }

    /// Borrow the underlying [`MistralLarge5GgufWeights`] when opened from a GGUF checkpoint.
    pub fn gguf_weights(&self) -> Option<&MistralLarge5GgufWeights> {
        self.gguf_weights.as_ref()
    }

    /// Whether this model instance was loaded from a `nemochonk` GGUF checkpoint.
    pub fn is_gguf(&self) -> bool {
        self.gguf_weights.is_some()
    }

    /// Stable Cold Tier weight identity covering backbone shards and optional companion `mmproj`.
    pub fn weight_identity(&self) -> &str {
        self.weights.weight_identity()
    }

    /// Path to the companion lazy `pixtral` `mmproj` GGUF, when discovered or supplied.
    pub fn mmproj_path(&self) -> Option<&Path> {
        self.weights.mmproj_path()
    }

    /// Export combined header-level and GPU-resident GGML vocabulary descriptors for T9/T10 `DFlash2`.
    pub fn ggml_vocabulary_descriptor(&self) -> MistralLarge5GgmlVocabularyDescriptor<'_> {
        fn wrap_vocab_weight(w: &GpuLinearWeight) -> MistralLarge5GgmlVocabWeight<'_> {
            match w {
                GpuLinearWeight::Ggml {
                    format,
                    weight,
                    byte_offset,
                    byte_len,
                    out_features,
                    in_features,
                } => MistralLarge5GgmlVocabWeight::Ggml {
                    format: *format,
                    buffer: weight,
                    byte_offset: *byte_offset,
                    byte_len: *byte_len,
                    vocab_size: *out_features,
                    hidden_size: *in_features,
                },
                other => MistralLarge5GgmlVocabWeight::Dense(other),
            }
        }
        MistralLarge5GgmlVocabularyDescriptor {
            header: self
                .gguf_weights
                .as_ref()
                .map(MistralLarge5GgufWeights::vocabulary_descriptor),
            token_embd: wrap_vocab_weight(&self.embed_tokens),
            output: wrap_vocab_weight(&self.lm_head),
            final_norm: &self.final_norm,
            tie_word_embeddings: self.config.text_config.tie_word_embeddings,
            vocab_size: self.config.text_config.vocab_size,
            hidden_size: self.config.text_config.hidden_size,
        }
    }

    pub const fn expert_disk_index(&self) -> &ExpertDiskIndex {
        &self.expert_disk_index
    }

    pub const fn norm_centering(&self) -> &NormCenteringReport {
        &self.norm_centering
    }

    pub const fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    /// Native MTP 1-layer KV page pool when [`Self::ensure_mtp`] has loaded `mtp.layers.0`.
    pub fn mtp_kv_pool(&self) -> Option<&Arc<KvPagePool>> {
        self.mtp_module.as_ref().map(|m| &m.kv_pool)
    }

    /// Non-expert GPU bytes loaded at `open()`.
    pub const fn non_expert_gpu_bytes(&self) -> usize {
        self.non_expert_gpu_bytes
    }

    /// GPU weight bytes occupied by `embed_tokens` (inactive except for `M` gathered rows).
    pub fn embed_tokens_gpu_bytes(&self) -> usize {
        self.embed_tokens.gpu_bytes()
    }

    /// GPU weight bytes occupied by `lm_head`.
    pub fn lm_head_gpu_bytes(&self) -> usize {
        self.lm_head.gpu_bytes()
    }

    /// Unified upfront slot count planned for `mtp.layers.0` at `open()` (`0` if
    /// `reserve_native_mtp` was not requested).
    pub const fn planned_mtp_slots(&self) -> usize {
        self.planned_mtp_slots
    }

    /// Elastic prefix-cache UMA bytes reserved during MoE residency planning.
    pub const fn reserved_prefix_cache_bytes(&self) -> usize {
        self.reserved_prefix_cache_bytes
    }

    /// Upfront GDP snapshot slot count to allocate inside [`Self::new_session`].
    pub fn planned_gdp_snap_slots(&self) -> usize {
        let base = resolve_planned_gdp_snap_slots(&self.config, &self.options);
        if base > 0 {
            base
        } else if self.mtp_module.is_some() {
            self.config.mtp_depth().max(1).saturating_add(2)
        } else {
            0
        }
    }

    /// Vision encoder GPU bytes currently allocated (`0` until [`Self::ensure_vision_encoder`] is called).
    pub fn vision_gpu_bytes(&self) -> usize {
        self.vision_encoder
            .as_ref()
            .map_or(0, MistralLarge5VisionEncoder::gpu_bytes)
    }

    /// Native MTP GPU bytes currently allocated (`0` until [`Self::ensure_mtp`] is called).
    pub fn mtp_gpu_bytes(&self) -> usize {
        self.mtp_module
            .as_ref()
            .map_or(0, |m| m.gpu_bytes)
            .saturating_add(self.q2_draft_lm_head_bytes())
    }

    /// GPU bytes occupied by the lazy 2-stage `Q2G64` draft `lm_head` shadow (`0` until built).
    pub fn q2_draft_lm_head_bytes(&self) -> usize {
        self.q2_draft_lm_head
            .as_ref()
            .map_or(0, Q2DraftLmHead::total_bytes)
    }

    /// Consecutive 100%-hit warm decode steps observed in streamed MoE mode.
    pub const fn warm_hit_streak(&self) -> u64 {
        self.warm_hit_streak
    }

    /// Whether the most recent trunk forward pass completed on the zero-miss 1-CB GPU path.
    pub const fn last_step_used_optimistic_1cb(&self) -> bool {
        self.last_step_used_optimistic_1cb
    }

    pub const fn optimistic_aborts(&self) -> u64 {
        self.optimistic_aborts
    }

    pub const fn mtp_aborts(&self) -> u64 {
        self.mtp_aborts
    }

    /// Whether the lazy Pixtral vision encoder has been loaded into UMA.
    pub fn has_loaded_vision_encoder(&self) -> bool {
        self.vision_encoder.is_some()
    }

    /// Whether the lazy native MTP module (`mtp.layers.0`) has been loaded into UMA.
    pub fn has_loaded_mtp(&self) -> bool {
        self.mtp_module.is_some()
    }

    /// Total tokens routed through the trunk (for `ExpertHotsetTracker` v2 save thresholds in `T8`).
    pub const fn routed_tokens_total(&self) -> u64 {
        self.routed_tokens_total
    }

    /// Lazily load the 30-layer Pixtral vision encoder on first multimodal request (`0 B` on text-only).
    pub fn ensure_vision_encoder(
        &mut self,
    ) -> Result<&MistralLarge5VisionEncoder, MistralLarge5ModelError> {
        if self.vision_encoder.is_none() {
            let enc = if let Some(mmproj_path) = self.weights.mmproj_path() {
                MistralLarge5VisionEncoder::load_from_mmproj(
                    &self.device,
                    mmproj_path,
                    self.config.text_config.hidden_size,
                )?
            } else {
                MistralLarge5VisionEncoder::load_with_transport(
                    &self.device,
                    &self.config,
                    &self.weights,
                    &self.norm_centering,
                    &mut self.io_transport,
                )?
            };
            self.vision_encoder = Some(enc);
        }
        Ok(self.vision_encoder.as_ref().expect("just initialized"))
    }

    /// Convenience helper: ensure vision encoder is loaded, preprocess and encode an RGB image.
    pub fn encode_image(
        &mut self,
        input: &PixtralImageInput,
    ) -> Result<(PixtralPreparedImage, Vec<f32>), MistralLarge5ModelError> {
        let _ = self.ensure_vision_encoder()?;
        let enc = self.vision_encoder.as_ref().expect("vision loaded");
        Ok(enc.encode_image(&self.device, input)?)
    }

    /// Lazily load the native 3-token MoE-MTP layer (`mtp.layers.0`) ONLY when native MTP is enabled.
    pub fn ensure_mtp(&mut self) -> Result<(), MistralLarge5ModelError> {
        if self.mtp_module.is_some() {
            return Ok(());
        }
        let tc = &self.config.text_config;
        let bank = self.expert_disk_index.mtp_layer.clone().ok_or_else(|| {
            MistralLarge5ModelError::InvalidInput(
                "checkpoint does not contain native mtp.layers.0 weights".to_string(),
            )
        })?;
        let mtp_prefix = self.weights.prefixes.mtp.clone().ok_or_else(|| {
            MistralLarge5ModelError::InvalidInput("missing mtp tensor prefix".to_string())
        })?;
        let text_c = self.norm_centering.text_centering;
        let mut uploader = MappedMistralLarge5Weights::with_transport(
            &self.device,
            &self.weights,
            &mut self.io_transport,
        );

        let norm_e = uploader.upload_norm_f32(
            &format!("{mtp_prefix}norm_e.weight"),
            tc.hidden_size,
            text_c,
        )?;
        let norm_h = uploader.upload_norm_f32(
            &format!("{mtp_prefix}norm_h.weight"),
            tc.hidden_size,
            text_c,
        )?;
        let eagle_linear = uploader.upload_linear(
            &format!("{mtp_prefix}eagle_linear"),
            tc.hidden_size,
            2 * tc.hidden_size,
        )?;
        let out_norm = uploader.upload_norm_f32(
            &format!("{mtp_prefix}norm.weight"),
            tc.hidden_size,
            text_c,
        )?;

        let l0 = format!("{mtp_prefix}layers.0.");
        let input_layernorm = uploader.upload_norm_f32(
            &format!("{l0}input_layernorm.weight"),
            tc.hidden_size,
            text_c,
        )?;
        let post_attention_layernorm = uploader.upload_norm_f32(
            &format!("{l0}post_attention_layernorm.weight"),
            tc.hidden_size,
            text_c,
        )?;
        let shortcut_norm = uploader.upload_norm_f32(
            &format!("{l0}mlp.shortcut_norm.weight"),
            tc.hidden_size,
            text_c,
        )?;
        let qkv_proj = uploader.upload_linear(
            &format!("{l0}self_attn.qkv_proj"),
            tc.full_attn_qkv_dim(),
            tc.hidden_size,
        )?;
        let o_proj = uploader.upload_linear(
            &format!("{l0}self_attn.o_proj"),
            tc.hidden_size,
            tc.full_attn_q_dim(),
        )?;
        let indexer = upload_dsa_indexer_opt(
            &mut uploader,
            &self.weights,
            &format!("{l0}self_attn.indexer"),
            tc,
        )?;
        let gate = uploader.upload_linear(
            &format!("{l0}mlp.gate"),
            tc.n_routed_experts,
            tc.hidden_size,
        )?;
        let router_biases =
            uploader.upload_f32_tensor(&format!("{l0}mlp.router_biases"), tc.n_routed_experts)?;
        let routed_expert_down_proj = uploader.upload_linear(
            &format!("{l0}mlp.routed_expert_down_proj"),
            tc.moe_latent_size,
            tc.hidden_size,
        )?;
        let routed_expert_norm = uploader.upload_norm_f32(
            &format!("{l0}mlp.routed_expert_norm.weight"),
            tc.moe_latent_size,
            text_c,
        )?;
        let routed_expert_up_proj = uploader.upload_linear(
            &format!("{l0}mlp.routed_expert_up_proj"),
            tc.hidden_size,
            tc.moe_latent_size,
        )?;
        let shared_inter = resolve_shared_expert_intermediate(
            &self.weights,
            &format!("{l0}mlp.shared_experts.w1"),
            tc,
        )?;
        let shared_w1 = uploader.upload_linear(
            &format!("{l0}mlp.shared_experts.w1"),
            shared_inter,
            tc.hidden_size,
        )?;
        let shared_w2 = uploader.upload_linear(
            &format!("{l0}mlp.shared_experts.w2"),
            tc.hidden_size,
            shared_inter,
        )?;

        let mtp_slot_count = match self.options.expert_residency {
            ExpertResidencyPolicy::ForceResident => bank.num_experts,
            ExpertResidencyPolicy::Auto | ExpertResidencyPolicy::CappedBytes(_) => {
                let planned = if self.planned_mtp_slots > 0 {
                    // Use the slot count already budgeted inside the single unified
                    // 29-layer `plan_moe_residency_context_first` call at `open()`.
                    self.planned_mtp_slots
                } else {
                    let already_wired = self.device.current_allocated_bytes() as u64;
                    let total_uma = metal::os::total_memory_bytes()
                        .unwrap_or_else(|| self.device.recommended_max_working_set_bytes());
                    let managed_uma = metal::os::managed_memory_bytes().unwrap_or(total_uma);
                    let working_set = self.device.recommended_max_working_set_bytes();
                    let os_reserve = blocks::os_reserve_bytes(managed_uma);
                    let live_ceil = metal::os::live_wireable_genie_ceiling_for_device(
                        already_wired,
                        os_reserve,
                        Some(working_set),
                        true,
                    )
                    .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
                    let fixed_bytes = usize::try_from(already_wired).unwrap_or(usize::MAX);
                    let spec = LayerExpertSpec {
                        num_experts: bank.num_experts,
                        top_k: tc.num_experts_per_tok,
                        bytes_per_expert: bank.bytes_per_expert().max(1),
                        visit_weight: 1,
                    };
                    plan_moe_residency_context_first(
                        &ContextFirstResidencyInputs::new(
                            working_set,
                            managed_uma,
                            fixed_bytes,
                            0,
                            vec![spec],
                            self.options.expert_residency,
                        )
                        .with_live_genie_ceiling_bytes(live_ceil),
                    )
                    .ok()
                    .and_then(|p| p.layer_slots.first().copied())
                    .unwrap_or(tc.num_experts_per_tok)
                };
                match self.options.streamed_slots_per_layer {
                    Some(explicit) => explicit
                        .min(planned)
                        .clamp(tc.num_experts_per_tok, bank.num_experts),
                    None => planned.clamp(tc.num_experts_per_tok, bank.num_experts),
                }
            }
        };
        let eager_promote_mtp = self.options.expert_residency
            == ExpertResidencyPolicy::ForceResident
            || mtp_slot_count == bank.num_experts;
        let moe_runtime = init_moe_layer_runtime(
            &self.device,
            &mut uploader,
            bank,
            mtp_slot_count,
            eager_promote_mtp,
        )?;
        let uploaded_bytes = uploader.uploaded_bytes();
        drop(uploader);

        let kv_layout = KvPoolLayout::new(
            self.options.kv_format,
            1,
            self.options.page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        let min_pages = self
            .options
            .max_context
            .div_ceil(self.options.page_size)
            .max(2);
        let pool_pages = self
            .options
            .mtp_kv_pool_pages
            .or(self.options.kv_pool_pages)
            .unwrap_or(min_pages * 2)
            .max(min_pages);
        let mtp_kv_pool = KvPagePool::new(&self.device, kv_layout, pool_pages)?;

        let gpu_bytes = uploaded_bytes + moe_runtime.resident_bytes();
        self.mtp_module = Some(MtpGpuModule {
            kv_pool: mtp_kv_pool,
            norm_e,
            norm_h,
            eagle_linear,
            input_layernorm,
            shortcut_norm,
            post_attention_layernorm,
            out_norm,
            attn: FullAttnGpuWeights {
                qkv: FullAttnQkvGpuWeights::Fused(qkv_proj),
                o_proj,
                indexer,
            },
            gate,
            router_biases,
            routed_expert_down_proj,
            routed_expert_norm,
            routed_expert_up_proj,
            shared_w1,
            shared_w2,
            moe_runtime,
            gpu_bytes,
        });

        // Lazily quantize the `Q8G64` `lm_head` once into a compact 2-stage `Q2G64`
        // draft shadow (`candidates_per_tile = 2` for >= 99.8% top-1 recall) so 3-step
        // MTP drafting reads ~0.70 GB instead of 2.61 GB while target verify keeps full Q8.
        if self.q2_draft_lm_head.is_none() && self.device.supports_q2_draft_lm_head() {
            if let GpuLinearWeight::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } = &self.lm_head
            {
                if in_features.is_multiple_of(QUANT_GROUP_64) {
                    let q2_head = Q2DraftLmHead::from_q8(
                        &self.device,
                        packed,
                        scales,
                        biases,
                        *out_features,
                        *in_features,
                        SHARED_SIBLING_MAX_ROWS,
                        2,
                    )?;
                    self.q2_draft_lm_head = Some(q2_head);
                }
            }
        }
        Ok(())
    }

    /// Borrow shared vocabulary/head buffers for zero-copy DFlash2 bridging (`T8`).
    pub fn vocab_parts(&self) -> MistralLarge5VocabParts {
        MistralLarge5VocabParts {
            embed_tokens: self.embed_tokens.clone(),
            lm_head: self.lm_head.clone(),
            final_norm: self.final_norm.clone(),
        }
    }

    /// Export current routed-expert hotset profile across all trunk MoE layers for
    /// `ExpertHotsetTracker` v2 persistence (`T8`).
    pub fn export_hotset_profile(&self) -> ExpertHotsetProfile {
        let caches: Vec<MoeLayerCache> = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnGpuWeights::Moe(m) => Some(m.runtime.cache.clone()),
                _ => None,
            })
            .collect();
        let top_k_per_layer = vec![self.config.text_config.num_experts_per_tok; caches.len()];
        ExpertHotsetProfile::from_caches_with_top_k(
            self.weights.weight_identity(),
            &caches,
            &top_k_per_layer,
        )
    }

    /// Return whether every trunk MoE layer is currently in promoted `FullResident` mode.
    pub fn all_moe_layers_promoted(&self) -> bool {
        self.layers.iter().all(|l| match &l.ffn {
            FfnGpuWeights::Moe(m) => m.runtime.promoted_full,
            _ => true,
        })
    }

    /// Exact total GPU bytes allocated across all trunk MoE layer slot pools.
    pub fn total_moe_pool_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnGpuWeights::Moe(m) => Some(m.runtime.resident_bytes()),
                _ => None,
            })
            .fold(0usize, usize::saturating_add)
    }

    /// Total GPU expert slots allocated across all trunk MoE layers.
    pub fn total_moe_slot_count(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnGpuWeights::Moe(m) => Some(m.runtime.slot_count()),
                _ => None,
            })
            .fold(0usize, usize::saturating_add)
    }

    /// Exact GPU bytes allocated in `ScratchArena` for this model instance.
    pub fn scratch_gpu_bytes(&self) -> usize {
        self.scratch.allocated_bytes()
    }

    /// Exact GPU scratch-arena byte geometry matching [`allocate_scratch`].
    pub fn estimate_scratch_arena_bytes(
        cfg: &MistralLarge5Config,
        max_context: usize,
        max_batch_tokens: usize,
        dsa_micro_batch_rows: usize,
        supports_moe_tensor: bool,
    ) -> usize {
        let tc = &cfg.text_config;
        let max_batch = max_batch_tokens.max(1);
        let f32b = size_of::<f32>();
        let u32b = size_of::<u32>();
        let hidden = tc.hidden_size;
        let channels = tc.gdp_conv_channels();
        let wqkv_dim = tc.gdp_wqkv_gate_dim();
        let db_dim = tc.gdp_decay_beta_dim();
        let gate_dim = tc.linear_num_key_heads * tc.linear_value_head_dim;
        let mqa_qkv_dim = tc.full_attn_qkv_dim();
        let mqa_q_dim = tc.full_attn_q_dim();
        let max_score_stride = max_context.div_ceil(4) * 4;
        let score_rows = max_batch.min(dsa_micro_batch_rows.clamp(16, 64));
        let max_assign = max_batch.saturating_mul(tc.num_experts_per_tok);
        let n_experts = tc.n_routed_experts;
        let max_linear_in = (2 * hidden)
            .max(tc.intermediate_size)
            .max(mqa_q_dim)
            .max(gate_dim)
            .max(tc.moe_latent_size);
        let padded_rows = max_batch.div_ceil(64) * 64;
        let logit_rows = max_batch.min(MAX_LOGITS_CHUNK_ROWS);

        let mut total = 0usize;
        let mut add = |b: usize| {
            total = total.saturating_add(b.max(1));
        };

        // Direct ScratchArena buffers matching `allocate_scratch` 1:1.
        add(max_batch * hidden * f32b); // embed_out
        add(max_batch * tc.num_residual_streams * hidden * f32b); // streams
        add(max_batch * hidden * f32b); // attn_in
        add(max_batch * hidden * f32b); // shortcut_in
        add(max_batch * hidden * f32b); // ffn_in
        add(max_batch * wqkv_dim * f32b); // gdp_qkv_gate
        add(max_batch * channels * f32b); // gdp_qkv_conv
        add(max_batch * db_dim * f32b); // gdp_decay_beta
        add(max_batch * gate_dim * f32b); // gdp_out
        add((max_batch * mqa_qkv_dim + mqa_q_dim) * f32b); // mqa_qkv
        add(max_batch * tc.head_dim * f32b); // mqa_k_slice
        add(max_batch * mqa_q_dim * f32b); // mqa_out
        add(max_batch * hidden * f32b); // idx_q_normed
        add(max_batch * tc.index_n_heads * tc.index_head_dim * f32b); // idx_q
        add(max_batch * tc.index_head_dim * f32b); // idx_k
        add(max_batch * tc.index_n_heads * f32b); // idx_w
        add(score_rows * max_score_stride * f32b); // idx_scores
        add(max_batch * tc.index_topk * size_of::<i32>()); // idx_topk_indices
        add((max_batch * KEY_COUNT_STRIDE_U32).max(16) * u32b); // idx_key_counts (16B stride/row)
        add(max_batch * hidden * f32b); // attn_out
        add(max_batch * n_experts * f32b); // router_logits
        add(max_batch * tc.moe_latent_size * f32b); // moe_latent
        add(max_batch * tc.moe_latent_size * f32b); // moe_mix
        add(max_batch * hidden * f32b); // routed_out
        if can_alias_ffn_hidden_on_moe_inter(tc, max_batch).is_none() {
            add(max_batch * tc.intermediate_size * f32b); // ffn_hidden (unaliased)
        }
        add(max_batch * hidden * f32b); // ffn_out
        add(max_batch * hidden * f32b); // final_hidden
        add(logit_rows * tc.vocab_size * f32b); // logits_buf (capped at 64 rows)
        add(max_batch * u32b); // greedy_ids_buf
        add(max_batch * u32b); // greedy_valid_buf
        add(max_batch * SAMPLE_ARGMAX_TILES * f32b); // argmax_val_partial
        add(max_batch * SAMPLE_ARGMAX_TILES * u32b); // argmax_idx_partial
        add(max_batch * hidden * f32b); // tap_buf
        add(padded_rows * max_linear_in * 2); // linear_act
        let shared_act_rows = q4_tensor_padded_rows(SHARED_SIBLING_MAX_ROWS)
            .max(skinny_padded_rows(SHARED_SIBLING_MAX_ROWS));
        add(shared_act_rows * hidden * size_of::<u16>()); // shared_act_f16
        add(skinny_row_sums_bytes(hidden).max(64)); // shared_act_row_sums
        add(shared_act_rows * hidden * size_of::<u16>()); // shortcut_act_f16
        add(skinny_row_sums_bytes(hidden).max(64)); // shortcut_act_row_sums
        let shortcut_max_out = n_experts
            .max(tc.moe_latent_size)
            .max(tc.intermediate_size)
            .max(hidden);
        let shortcut_linear_act_bytes = (SHARED_SIBLING_MAX_ROWS
            * (hidden.max(tc.moe_latent_size) * size_of::<u16>() + 4 * shortcut_max_out * f32b))
            .max(2 * 1024 * 1024);
        add(shortcut_linear_act_bytes); // shortcut_linear_act
        add(2 * max_assign * u32b); // wave_slot_ids_pair
        add(max_assign * tc.moe_latent_size * f32b); // wave_expert_y
        add(max_assign * u32b); // identity_assign_to_grouped
        let aligned_assign_stride = max_assign.div_ceil(4) * 4;
        add(u32b); // abort_layer_buf
        add((tc.moe_layer_count().max(1) + 1) * aligned_assign_stride * u32b); // all_topk_ids_buf
        add(MAX_GDP_TREE_NODES * SHARED_SIBLING_MAX_ROWS * u32b); // mtp_draft_tokens_buf
        add(max_batch * u32b); // mtp_anchor_tok_buf
        add(SHARED_SIBLING_MAX_ROWS * u32b); // mtp_single_tok_buf
        add(max_batch * hidden * f32b); // mtp_emb
        add(max_batch * hidden * f32b); // mtp_h
        add(max_batch * 2 * hidden * f32b); // mtp_cat
        add(max_batch * hidden * f32b); // mtp_x

        // `MoeGroupedWorkspace` buffers.
        add(max_assign * u32b); // topk_ids
        add(max_assign * f32b); // topk_weights
        add(n_experts * u32b); // active_experts
        add(n_experts * u32b); // expert_counts
        add((n_experts + 1) * u32b); // expert_offsets
        add(max_assign * u32b); // grouped_tokens
        add(max_assign * f32b); // grouped_weights
        add(max_assign * u32b); // assign_to_grouped
        add(((max_assign / 64) + n_experts + 1) * 16); // tiles_64
        add((n_experts + 1) * 16); // tiles_32
        add((n_experts + 1) * 16); // tiles_16
        add(18 * u32b); // indirect_args
        add(max_batch * tc.moe_latent_size * 2); // x_half
        add(max_assign * tc.moe_intermediate_size * f32b); // inter_buf
        add(max_assign * tc.moe_latent_size * f32b); // expert_y

        // Optional Apple10 `MoeTensorPrefillScratch`.
        if supports_moe_tensor {
            let max_inter_cols = tc.moe_intermediate_size.max(4 * tc.moe_latent_size).max(64);
            add(max_assign * tc.moe_latent_size * 2); // x_grouped_half
            add(max_assign * max_inter_cols * 2); // inter_padded_half
            add(((max_assign / 128) + n_experts + 1) * 16); // tiles_128
            add(18 * u32b); // indirect_args_128
            add(max_assign * tc.moe_latent_size); // x_codes
            add(max_assign * (tc.moe_latent_size / 64).max(1) * 2); // x_scales
            add(max_assign * max_inter_cols); // inter_codes
            add(max_assign * (max_inter_cols / 64).max(1) * 2); // inter_scales
        }

        total
    }

    /// Estimate exact fixed non-MoE GPU wired bytes (`non_expert_weight_bytes` +
    /// `ScratchArena` + `KvPagePool` + `max_concurrency` × `[gdp_states + gdp_conv + dsa_k_caches]`).
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_fixed_non_moe_gpu_bytes(
        cfg: &MistralLarge5Config,
        non_expert_weight_bytes: usize,
        max_context: usize,
        max_batch_tokens: usize,
        kv_format: KvFormat,
        page_size: usize,
        kv_pool_pages: usize,
        max_concurrency: usize,
        supports_moe_tensor: bool,
    ) -> usize {
        let tc = &cfg.text_config;
        let scratch_bytes = Self::estimate_scratch_arena_bytes(
            cfg,
            max_context,
            max_batch_tokens,
            DEFAULT_DSA_TOK_MICRO_BATCH,
            supports_moe_tensor,
        );
        let full_layers = tc.full_attention_layer_count().max(1);
        let kv_bytes = KvPoolLayout::new(
            kv_format,
            full_layers,
            page_size.max(1),
            tc.num_key_value_heads,
            tc.head_dim,
        )
        .map_or(0, |layout| {
            layout.slot_bytes().saturating_mul(kv_pool_pages)
        });
        let per_lane_state = tc
            .total_gdp_state_bytes()
            .saturating_add(max_context.saturating_mul(tc.dsa_indexer_bytes_per_token()));
        let lanes_state = per_lane_state.saturating_mul(max_concurrency.max(1));

        non_expert_weight_bytes
            .saturating_add(scratch_bytes)
            .saturating_add(kv_bytes)
            .saturating_add(lanes_state)
    }

    /// Prewarm resident MoE slots from a persisted [`ExpertHotsetProfile`] (for `T8`
    /// startup hydration), returning the total number of experts loaded into free slots.
    pub fn prewarm_expert_hotset(
        &mut self,
        profile: &ExpertHotsetProfile,
    ) -> Result<usize, MistralLarge5ModelError> {
        let mut loaded = 0usize;
        let mut moe_idx = 0usize;
        for layer in &mut self.layers {
            if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                if let Some(layer_profile) = profile.layers.get(moe_idx) {
                    if !m.runtime.promoted_full {
                        let cap = m.runtime.slot_count();
                        let mut wave_loads: Vec<(u32, u32)> = Vec::new();
                        for &eid in layer_profile.hot_experts.iter().take(cap) {
                            if (eid as usize) >= m.runtime.bank.num_experts {
                                continue;
                            }
                            if m.runtime.cache.slot_of(eid).is_some() {
                                continue;
                            }
                            if let Some(dst_slot) = m.runtime.cache.seed_probation(eid)? {
                                wave_loads.push((eid, dst_slot));
                            } else {
                                break;
                            }
                        }
                        if !wave_loads.is_empty() {
                            let pool = m.runtime.backing.slot_pool_mut()?;
                            self.io_transport.stream_bank_wave_into_pool_cached(
                                &self.weights,
                                &m.runtime.bank,
                                &wave_loads,
                                pool,
                                Some(&mut m.runtime.validated_scales),
                            )?;
                            loaded += wave_loads.len();
                        }
                        m.runtime.sync_expert_to_slot_buf()?;
                        maybe_register_moe_pool_residency(&self.device, &mut m.runtime);
                    }
                }
                moe_idx += 1;
            }
        }
        if loaded > 0 {
            self.warm_hit_streak = self.warm_hit_streak.max(1);
        }
        Ok(loaded)
    }

    /// Promote all trunk MoE layers (and embedded MTP MoE layer, if present) in-place
    /// from `Streamed` to `FullResident` (loading any remaining cold experts into identity
    /// slots and pinning in residency).
    pub fn promote_all_moe_to_full_resident(&mut self) -> Result<(), MistralLarge5ModelError> {
        for layer in &mut self.layers {
            if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                promote_moe_runtime_in_place(
                    &self.device,
                    &self.weights,
                    &mut self.io_transport,
                    &mut m.runtime,
                )?;
            }
        }
        if let Some(mtp) = &mut self.mtp_module {
            promote_moe_runtime_in_place(
                &self.device,
                &self.weights,
                &mut self.io_transport,
                &mut mtp.moe_runtime,
            )?;
        }
        Ok(())
    }

    /// Allocate a fresh zero-initialized [`MistralLarge5SessionState`] for one sequence.
    ///
    /// Demand-grows `dsa_k_caches` (starting at `0` capacity tokens, `0 B` of full-context
    /// upfront allocation) and allocates GDP speculative snapshot buffers lazily (`0 B` on
    /// non-speculative serving).
    pub fn new_session(&self) -> Result<MistralLarge5SessionState, MistralLarge5ModelError> {
        let tc = &self.config.text_config;
        let max_ctx = self.options.max_context;
        let max_pages = max_ctx.div_ceil(self.options.page_size).max(1);
        let page_table_buf = self.device.buffer(max_pages * size_of::<u32>())?;

        let full_count = tc.full_attention_layer_count();
        let dsa_k_caches = Vec::with_capacity(full_count);

        let lin_count = tc.linear_layer_count();
        let conv_bytes = tc.gdp_conv_history_elems_per_layer().max(1) * size_of::<f32>();
        let state_bytes = tc.gdp_state_elems_per_layer() * size_of::<f32>();
        let mut gdp_conv_histories = Vec::with_capacity(lin_count);
        let mut gdp_states = Vec::with_capacity(lin_count);
        for _ in 0..lin_count {
            let mut ch = self.device.buffer(conv_bytes)?;
            ch.write_range(0, &vec![0u8; conv_bytes])?;
            let mut st = self.device.buffer(state_bytes)?;
            st.write_range(0, &vec![0u8; state_bytes])?;
            gdp_conv_histories.push(ch);
            gdp_states.push(st);
        }

        let mut gdp_conv_snaps = Vec::new();
        let mut gdp_state_snaps = Vec::new();
        let mut gdp_snap_capacity_slots = 0usize;
        let prealloc_snap_slots = self.planned_gdp_snap_slots();
        if prealloc_snap_slots > 0 && !gdp_states.is_empty() {
            ensure_gdp_snap_capacity(
                &self.device,
                &mut gdp_conv_snaps,
                &mut gdp_state_snaps,
                &mut gdp_snap_capacity_slots,
                gdp_states.len(),
                tc.gdp_conv_history_elems_per_layer(),
                tc.gdp_state_elems_per_layer(),
                prealloc_snap_slots,
            )?;
        }

        let mtp = if let Some(mtp_mod) = &self.mtp_module {
            Some(self.new_mtp_state(mtp_mod)?)
        } else {
            None
        };

        Ok(MistralLarge5SessionState {
            position: 0,
            max_context: max_ctx,
            page_size: self.options.page_size,
            kv_pages: Vec::new(),
            page_table_buf,
            dsa_k_caches,
            dsa_k_capacity_tokens: 0,
            gdp_conv_histories,
            gdp_states,
            gdp_conv_snaps,
            gdp_state_snaps,
            gdp_snap_capacity_slots,
            pending_gdp_rollback: None,
            mtp,
        })
    }

    fn new_mtp_state(
        &self,
        _mtp_mod: &MtpGpuModule,
    ) -> Result<MistralLarge5MtpState, MistralLarge5ModelError> {
        let max_ctx = self.options.max_context;
        let max_pages = max_ctx.div_ceil(self.options.page_size).max(1);
        let page_table_buf = self.device.buffer(max_pages * size_of::<u32>())?;
        let hidden = self.config.text_config.hidden_size;
        let pending_h_gpu = self
            .device
            .buffer(MTP_PENDING_H_GPU_CAP_ROWS * hidden * size_of::<f32>())?;
        Ok(MistralLarge5MtpState {
            committed_pos: 0,
            kv_pages: Vec::new(),
            page_table_buf,
            dsa_k_cache: None,
            dsa_k_capacity_tokens: 0,
            pending_h_gpu,
            pending_h_gpu_len: 0,
            last_target_h_on_gpu: false,
            last_target_h: None,
            pending_tokens: Vec::new(),
            pending_hiddens: Vec::new(),
        })
    }

    /// Materialize any deferred `O(1)` GPU GDP rollback (`session.pending_gdp_rollback`)
    /// immediately into `session.gdp_conv_histories` / `session.gdp_states`.
    pub fn flush_pending_gdp_rollback(
        &self,
        session: &mut MistralLarge5SessionState,
    ) -> Result<(), MistralLarge5ModelError> {
        let Some(commit) = session.pending_gdp_rollback.take() else {
            return Ok(());
        };
        if session.gdp_states.is_empty() {
            return Ok(());
        }
        let enc = self.device.encode()?;
        encode_pending_gdp_rollback_into(&enc, &self.config.text_config, session, commit)?;
        enc.finish()?;
        Ok(())
    }

    /// Ensure `session.mtp` is initialized (calling [`Self::ensure_mtp`] if needed).
    pub fn enable_session_mtp(
        &mut self,
        session: &mut MistralLarge5SessionState,
    ) -> Result<(), MistralLarge5ModelError> {
        self.ensure_mtp()?;
        if session.mtp.is_none() {
            let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
            session.mtp = Some(self.new_mtp_state(mtp_mod)?);
        }
        Ok(())
    }

    /// Capture an immutable [`MistralLarge5SessionSnapshot`] of `session` for UMA prefix cache
    /// or SSD Cold Tier persistence.
    pub fn snapshot_session(
        &self,
        session: &MistralLarge5SessionState,
    ) -> Result<MistralLarge5SessionSnapshot, MistralLarge5ModelError> {
        let tc = &self.config.text_config;
        let mut gdp_layers = Vec::with_capacity(session.gdp_states.len());
        let conv_elems = tc.gdp_conv_history_elems_per_layer();
        let state_elems = tc.gdp_state_elems_per_layer();
        if let Some(commit) = session.pending_gdp_rollback {
            // Read directly from the deferred commit/rollback snapshot slot without
            // needing an extra GPU command buffer.
            for lin_idx in 0..session.gdp_states.len() {
                let conv_history = if conv_elems > 0 {
                    read_f32_buf_at(
                        &session.gdp_conv_snaps[lin_idx],
                        commit.conv_snap_idx * conv_elems,
                        conv_elems,
                    )?
                } else {
                    Vec::new()
                };
                let state = read_f32_buf_at(
                    &session.gdp_state_snaps[lin_idx],
                    commit.state_snap_idx * state_elems,
                    state_elems,
                )?;
                gdp_layers.push(GdpLayerSnapshot {
                    conv_history,
                    state,
                });
            }
        } else {
            for (ch, st) in session
                .gdp_conv_histories
                .iter()
                .zip(session.gdp_states.iter())
            {
                gdp_layers.push(GdpLayerSnapshot {
                    conv_history: read_f32_buf(ch, conv_elems)?,
                    state: read_f32_buf(st, state_elems)?,
                });
            }
        }

        let dsa_bytes_len = session.position * tc.index_head_dim * size_of::<u16>();
        let full_count = tc.full_attention_layer_count();
        let mut dsa_k_caches_bytes = Vec::with_capacity(full_count);
        for l_idx in 0..full_count {
            let raw = if dsa_bytes_len > 0 && l_idx < session.dsa_k_caches.len() {
                session.dsa_k_caches[l_idx].read_range(0, dsa_bytes_len)?
            } else {
                Vec::new()
            };
            dsa_k_caches_bytes.push(raw);
        }

        // Deep-copy physical KV pages so future mutations of the tail page do not alias the snapshot.
        let mut kv_pages = Vec::with_capacity(session.kv_pages.len());
        for page in &session.kv_pages {
            let cloned = Arc::new(self.kv_pool.allocate()?);
            cloned.write_bytes(page.as_bytes())?;
            kv_pages.push(cloned);
        }

        let mtp = if let (Some(ms), Some(mm)) = (&session.mtp, &self.mtp_module) {
            let mut m_pages = Vec::with_capacity(ms.kv_pages.len());
            for page in &ms.kv_pages {
                let cloned = Arc::new(mm.kv_pool.allocate()?);
                cloned.write_bytes(page.as_bytes())?;
                m_pages.push(cloned);
            }
            let idx_len = ms.committed_pos * tc.index_head_dim * size_of::<u16>();
            let idx_bytes = if let Some(buf) = &ms.dsa_k_cache {
                if idx_len > 0 {
                    buf.read_range(0, idx_len)?
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let hidden = tc.hidden_size;
            let (last_target_h, pending_hiddens) =
                if ms.pending_h_gpu_len > 0 || ms.last_target_h_on_gpu {
                    let mut ph = ms.pending_hiddens.clone();
                    if ms.pending_h_gpu_len > 0 {
                        let gpu_ph =
                            read_f32_buf_at(&ms.pending_h_gpu, 0, ms.pending_h_gpu_len * hidden)?;
                        ph.extend_from_slice(&gpu_ph);
                    }
                    let lh = if ms.last_target_h_on_gpu {
                        Some(read_f32_buf_at(
                            &ms.pending_h_gpu,
                            ms.pending_h_gpu_len * hidden,
                            hidden,
                        )?)
                    } else {
                        ms.last_target_h.clone()
                    };
                    (lh, ph)
                } else {
                    (ms.last_target_h.clone(), ms.pending_hiddens.clone())
                };
            Some(MtpLayerSnapshot {
                committed_pos: ms.committed_pos,
                kv_pages: m_pages,
                dsa_k_cache_bytes: idx_bytes,
                last_target_h,
                pending_tokens: ms.pending_tokens.clone(),
                pending_hiddens,
            })
        } else {
            None
        };

        Ok(MistralLarge5SessionSnapshot {
            position: session.position,
            kv_pages,
            dsa_k_caches_bytes,
            gdp_layers,
            mtp,
        })
    }

    /// Restore `session` from a previously captured or Cold-Tier-deserialized
    /// [`MistralLarge5SessionSnapshot`].
    pub fn restore_session(
        &mut self,
        session: &mut MistralLarge5SessionState,
        snap: &MistralLarge5SessionSnapshot,
    ) -> Result<(), MistralLarge5ModelError> {
        let index_head_dim = self.config.text_config.index_head_dim;
        let full_count = self.config.text_config.full_attention_layer_count();
        if snap.position > session.max_context {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "snapshot position {} exceeds session max_context {}",
                snap.position, session.max_context
            )));
        }
        if snap.gdp_layers.len() != session.gdp_states.len() {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "snapshot GDP layer count {} != expected {}",
                snap.gdp_layers.len(),
                session.gdp_states.len()
            )));
        }
        if snap.dsa_k_caches_bytes.len() != full_count {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "snapshot DSA layer count {} != expected {full_count}",
                snap.dsa_k_caches_bytes.len()
            )));
        }
        let needed_pages = snap.position.div_ceil(session.page_size);
        if snap.kv_pages.len() < needed_pages {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "snapshot has {} KV pages, need at least {needed_pages} for pos {}",
                snap.kv_pages.len(),
                snap.position
            )));
        }

        for ((ch, st), g) in session
            .gdp_conv_histories
            .iter_mut()
            .zip(session.gdp_states.iter_mut())
            .zip(snap.gdp_layers.iter())
        {
            if !g.conv_history.is_empty() {
                ch.write_range(0, &f32_slice_to_bytes(&g.conv_history))?;
            }
            st.write_range(0, &f32_slice_to_bytes(&g.state))?;
        }

        let expected_dsa_bytes = snap.position * index_head_dim * size_of::<u16>();
        if snap.position > 0 {
            ensure_dsa_k_caches_capacity(
                &self.device,
                &mut session.dsa_k_caches,
                &mut session.dsa_k_capacity_tokens,
                full_count,
                0,
                snap.position,
                session.max_context,
                index_head_dim,
                session.page_size,
            )?;
        }
        for (l_idx, raw) in snap.dsa_k_caches_bytes.iter().enumerate() {
            if raw.len() != expected_dsa_bytes {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "snapshot DSA byte length {} != expected {expected_dsa_bytes}",
                    raw.len()
                )));
            }
            if !raw.is_empty() {
                session.dsa_k_caches[l_idx].write_range(0, raw)?;
            }
        }

        session.kv_pages.clear();
        for page in &snap.kv_pages[..needed_pages] {
            let cloned = Arc::new(self.kv_pool.allocate()?);
            cloned.write_bytes(page.as_bytes())?;
            session.kv_pages.push(cloned);
        }
        sync_page_table_buf(&mut session.page_table_buf, &session.kv_pages)?;
        session.position = snap.position;
        session.pending_gdp_rollback = None;

        if let Some(ms_snap) = &snap.mtp {
            self.enable_session_mtp(session)?;
            let mm = self.mtp_module.as_ref().expect("mtp loaded");
            let ms = session.mtp.as_mut().expect("session mtp enabled");
            let m_pages = ms_snap.committed_pos.div_ceil(session.page_size);
            ms.kv_pages.clear();
            for page in ms_snap.kv_pages.iter().take(m_pages) {
                let cloned = Arc::new(mm.kv_pool.allocate()?);
                cloned.write_bytes(page.as_bytes())?;
                ms.kv_pages.push(cloned);
            }
            sync_page_table_buf(&mut ms.page_table_buf, &ms.kv_pages)?;
            if mm.attn.indexer.is_some() && !ms_snap.dsa_k_cache_bytes.is_empty() {
                ensure_mtp_dsa_k_capacity(
                    &self.device,
                    &mut ms.dsa_k_cache,
                    &mut ms.dsa_k_capacity_tokens,
                    0,
                    ms_snap.committed_pos,
                    session.max_context,
                    index_head_dim,
                    session.page_size,
                )?;
                if let Some(buf) = &mut ms.dsa_k_cache {
                    buf.write_range(0, &ms_snap.dsa_k_cache_bytes)?;
                }
            }
            ms.committed_pos = ms_snap.committed_pos;
            ms.pending_h_gpu_len = 0;
            ms.last_target_h_on_gpu = false;
            ms.last_target_h = ms_snap.last_target_h.clone();
            ms.pending_tokens = ms_snap.pending_tokens.clone();
            ms.pending_hiddens = ms_snap.pending_hiddens.clone();
        } else if let Some(ms) = &mut session.mtp {
            ms.committed_pos = 0;
            ms.kv_pages.clear();
            ms.pending_h_gpu_len = 0;
            ms.last_target_h_on_gpu = false;
            ms.last_target_h = None;
            ms.pending_tokens.clear();
            ms.pending_hiddens.clear();
        }
        Ok(())
    }

    /// Run a forward pass over `tokens` (automatically chunking into `<= max_batch_tokens`
    /// windows), with optional Pixtral vision embedding injection and DFlash2 `block_readout`
    /// tap capture.
    pub fn forward_tokens(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        logit_mode: LogitMode,
        vision_injections: &[VisionInjection<'_>],
        capture_plan: Option<&MistralLarge5BlockReadoutPlan>,
        return_all_hiddens: bool,
    ) -> Result<MistralLarge5PromptOutput, MistralLarge5ModelError> {
        self.forward_tokens_impl(
            session,
            tokens,
            logit_mode,
            vision_injections,
            capture_plan,
            None,
            return_all_hiddens,
        )
    }

    /// Run a single-chunk forward pass writing DFlash2 `block_readout` taps directly into
    /// caller-provided GPU `Buffer`s (`[tokens.len(), hidden_size]` FP32 each) with zero
    /// mandatory CPU tap readbacks (for `T8` DFlash2 integration).
    pub fn forward_tokens_gpu_taps(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        logit_mode: LogitMode,
        vision_injections: &[VisionInjection<'_>],
        gpu_taps: MistralLarge5GpuTapTarget<'_>,
        return_all_hiddens: bool,
    ) -> Result<MistralLarge5PromptOutput, MistralLarge5ModelError> {
        if tokens.len() > self.scratch.max_batch {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "forward_tokens_gpu_taps requires tokens.len() ({}) <= max_batch_tokens ({})",
                tokens.len(),
                self.scratch.max_batch
            )));
        }
        if gpu_taps.target_layer_ids.len() != gpu_taps.dst_buffers.len() {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "gpu_taps target_layer_ids len ({}) != dst_buffers len ({})",
                gpu_taps.target_layer_ids.len(),
                gpu_taps.dst_buffers.len()
            )));
        }
        self.forward_tokens_impl(
            session,
            tokens,
            logit_mode,
            vision_injections,
            None,
            Some(gpu_taps),
            return_all_hiddens,
        )
    }

    /// Non-destructive GPU speculative verification (`1..=16` nodes) using T1's
    /// `encode_gdp_step_tree` + GPU-direct DFlash2 `block_readout` taps.
    ///
    /// Leaves live GDP states untouched and records per-node snapshots in `session` so
    /// [`Self::commit_tree_state`] commits the accepted leaf in `O(1)` on GPU with zero
    /// replay. Currently validates causal chain parents (`parents[i] == i as i32 - 1`)
    /// matching paged MQA/DSA causal attention.
    pub fn verify_tree_tokens(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        parents: &[i32],
        gpu_taps: Option<MistralLarge5GpuTapTarget<'_>>,
    ) -> Result<MistralLarge5TreeVerifyOut, MistralLarge5ModelError> {
        if tokens.is_empty() || tokens.len() > MAX_GDP_TREE_NODES || tokens.len() != parents.len() {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "verify_tree_tokens requires 1..={MAX_GDP_TREE_NODES} tokens matching parents.len()"
            )));
        }
        if tokens.len() > self.scratch.max_batch {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "verify_tree_tokens tokens ({}) exceeds max_batch_tokens ({})",
                tokens.len(),
                self.scratch.max_batch
            )));
        }
        for (i, &par) in parents.iter().enumerate() {
            if par != (i as i32) - 1 {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "verify_tree_tokens requires linear causal chain parents[i] == i - 1 for paged MQA/DSA (got parents[{i}] = {par})"
                )));
            }
        }
        if session.position + tokens.len() > session.max_context {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "sequence length {} exceeds max_context {}",
                session.position + tokens.len(),
                session.max_context
            )));
        }
        if let Some(gt) = gpu_taps {
            if gt.target_layer_ids.len() != gt.dst_buffers.len() {
                return Err(MistralLarge5ModelError::InvalidInput(
                    "gpu_taps target_layer_ids len != dst_buffers len".into(),
                ));
            }
        }

        let pre_position = session.position;
        let out = self.forward_chunk_internal(
            session,
            tokens,
            0,
            LogitMode::GreedyAllRows,
            &[],
            None,
            gpu_taps,
            false,
            GdpExecMode::TreeNonDestructive(parents),
            None,
        )?;
        // Keep `session.position` at `pre_position` until `commit_tree_state` is called.
        session.position = pre_position;
        Ok(MistralLarge5TreeVerifyOut {
            logits: out.logits,
            greedy_tokens: out.greedy_tokens,
            all_hiddens: out.all_hiddens.unwrap_or_default(),
            pre_position,
            num_nodes: tokens.len(),
        })
    }

    /// Encode the `O(1)` GPU GDP conv/state snapshot commit for `accepted_len` accepted
    /// tree nodes into an existing compute [`Encoder`] (zero extra command buffers; pairs
    /// with [`Self::advance_committed_tree_kv_metadata`] for deferred DFlash2 commit fusion).
    pub fn encode_commit_tree_gdp_into(
        &self,
        enc: &Encoder<'_>,
        session: &MistralLarge5SessionState,
        accepted_len: usize,
    ) -> Result<(), MistralLarge5ModelError> {
        let tc = &self.config.text_config;
        let conv_elems = tc.gdp_conv_history_elems_per_layer();
        let state_elems = tc.gdp_state_elems_per_layer();

        if !session.gdp_states.is_empty() {
            for lin_idx in 0..session.gdp_states.len() {
                if conv_elems > 0 {
                    encode_gdp_commit_state(
                        enc,
                        &session.gdp_conv_snaps[lin_idx],
                        &session.gdp_conv_histories[lin_idx],
                        conv_elems,
                        conv_elems,
                        accepted_len,
                    )?;
                }
                if accepted_len > 0 {
                    encode_gdp_commit_state(
                        enc,
                        &session.gdp_state_snaps[lin_idx],
                        &session.gdp_states[lin_idx],
                        state_elems,
                        state_elems,
                        accepted_len - 1,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Advance host-side KV page table metadata and `session.position` for `accepted_len`
    /// committed tree nodes (`< 1 µs` CPU work; pairs with [`Self::encode_commit_tree_gdp_into`]).
    pub fn advance_committed_tree_kv_metadata(
        &self,
        session: &mut MistralLarge5SessionState,
        pre_position: usize,
        accepted_len: usize,
    ) -> Result<(), MistralLarge5ModelError> {
        let new_pos = pre_position + accepted_len;
        let keep_pages = new_pos.div_ceil(session.page_size);
        session.kv_pages.truncate(keep_pages);
        sync_page_table_buf(&mut session.page_table_buf, &session.kv_pages)?;
        session.position = new_pos;
        Ok(())
    }

    /// Commit the accepted prefix (`accepted_len` in `0..=verify.num_nodes`) from a prior
    /// [`Self::verify_tree_tokens`] call in `O(1)` on GPU via `encode_gdp_commit_state`
    /// and `KvPagePool` page truncation (zero replay).
    pub fn commit_tree_state(
        &mut self,
        session: &mut MistralLarge5SessionState,
        verify: &MistralLarge5TreeVerifyOut,
        accepted_len: usize,
    ) -> Result<(), MistralLarge5ModelError> {
        if accepted_len > verify.num_nodes {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "accepted_len ({accepted_len}) exceeds verified nodes ({})",
                verify.num_nodes
            )));
        }
        if !session.gdp_states.is_empty() {
            let enc = self.device.encode()?;
            self.encode_commit_tree_gdp_into(&enc, session, accepted_len)?;
            enc.finish()?;
        }
        self.advance_committed_tree_kv_metadata(session, verify.pre_position, accepted_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_impl(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        logit_mode: LogitMode,
        vision_injections: &[VisionInjection<'_>],
        capture_plan: Option<&MistralLarge5BlockReadoutPlan>,
        gpu_taps: Option<MistralLarge5GpuTapTarget<'_>>,
        return_all_hiddens: bool,
    ) -> Result<MistralLarge5PromptOutput, MistralLarge5ModelError> {
        if tokens.is_empty() {
            return Err(MistralLarge5ModelError::InvalidInput(
                "forward_tokens requires non-empty token slice".to_string(),
            ));
        }
        if session.position + tokens.len() > session.max_context {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "sequence length {} exceeds max_context {}",
                session.position + tokens.len(),
                session.max_context
            )));
        }
        let tc = self.config.text_config.clone();
        let hidden = tc.hidden_size;
        let max_batch = self.scratch.max_batch;

        // If a previous `verify_mtp` left pending MTP hidden states on GPU,
        // materialize them before host-driven `forward_tokens` appends new chunks.
        materialize_mtp_gpu_hiddens_to_host(session, hidden)?;

        let mut all_logits = Vec::new();
        let mut all_greedy_tokens = Vec::new();
        let mut last_hidden = vec![0.0f32; hidden];
        let mut all_hiddens = if return_all_hiddens {
            Some(Vec::with_capacity(tokens.len() * hidden))
        } else {
            None
        };
        let mut all_taps: Vec<Vec<f32>> = match capture_plan {
            Some(plan) => plan
                .target_layer_ids
                .iter()
                .map(|_| Vec::with_capacity(tokens.len() * hidden))
                .collect(),
            None => Vec::new(),
        };

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(max_batch);
            let chunk = &tokens[offset..offset + chunk_len];
            let is_last_chunk = offset + chunk_len == tokens.len();
            let chunk_logit_mode = match logit_mode {
                LogitMode::None => LogitMode::None,
                LogitMode::LastRow => {
                    if is_last_chunk {
                        LogitMode::LastRow
                    } else {
                        LogitMode::None
                    }
                }
                LogitMode::AllRows => LogitMode::AllRows,
                LogitMode::GreedyLastRow => {
                    if is_last_chunk {
                        LogitMode::GreedyLastRow
                    } else {
                        LogitMode::None
                    }
                }
                LogitMode::GreedyAllRows => LogitMode::GreedyAllRows,
            };

            let chunk_out = self.forward_chunk_internal(
                session,
                chunk,
                offset,
                chunk_logit_mode,
                vision_injections,
                capture_plan,
                gpu_taps,
                return_all_hiddens || session.mtp.is_some(),
                GdpExecMode::Normal,
                None,
            )?;

            match chunk_logit_mode {
                LogitMode::LastRow => all_logits = chunk_out.logits,
                LogitMode::AllRows => all_logits.extend_from_slice(&chunk_out.logits),
                LogitMode::GreedyLastRow => all_greedy_tokens = chunk_out.greedy_tokens,
                LogitMode::GreedyAllRows => {
                    all_greedy_tokens.extend_from_slice(&chunk_out.greedy_tokens)
                }
                LogitMode::None => {}
            }
            last_hidden = chunk_out.last_hidden;
            if let (Some(dst), Some(src)) = (&mut all_hiddens, &chunk_out.all_hiddens) {
                dst.extend_from_slice(src);
            }
            for (dst, src) in all_taps.iter_mut().zip(chunk_out.block_readout_taps.iter()) {
                dst.extend_from_slice(src);
            }

            // Track target hidden states for native MTP when active.
            if let (Some(ms), Some(chunk_h)) = (&mut session.mtp, &chunk_out.all_hiddens) {
                for (i, &tok) in chunk.iter().enumerate() {
                    if let Some(prev_h) = ms.last_target_h.take() {
                        ms.pending_tokens.push(tok);
                        ms.pending_hiddens.extend_from_slice(&prev_h);
                    }
                    ms.last_target_h = Some(chunk_h[i * hidden..(i + 1) * hidden].to_vec());
                }
            }

            offset += chunk_len;
        }

        Ok(MistralLarge5PromptOutput {
            logits: all_logits,
            greedy_tokens: all_greedy_tokens,
            last_hidden,
            all_hiddens,
            block_readout_taps: all_taps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_internal(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        chunk_global_offset: usize,
        logit_mode: LogitMode,
        vision_injections: &[VisionInjection<'_>],
        capture_plan: Option<&MistralLarge5BlockReadoutPlan>,
        gpu_taps: Option<MistralLarge5GpuTapTarget<'_>>,
        need_all_hiddens: bool,
        gdp_mode: GdpExecMode<'_>,
        mtp_h_gpu_dst: Option<&Buffer>,
    ) -> Result<MistralLarge5PromptOutput, MistralLarge5ModelError> {
        let tc = self.config.text_config.clone();
        let n_tok = tokens.len();
        let p0 = session.position;

        for &tok in tokens {
            if (tok as usize) >= tc.vocab_size {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "token id {tok} >= vocab_size {}",
                    tc.vocab_size
                )));
            }
        }

        // Ensure KV pages and demand-grown DSA key caches cover `p0 + n_tok`.
        let needed_pages = (p0 + n_tok).div_ceil(session.page_size);
        while session.kv_pages.len() < needed_pages {
            session.kv_pages.push(Arc::new(self.kv_pool.allocate()?));
        }
        sync_page_table_buf(&mut session.page_table_buf, &session.kv_pages)?;

        let full_count = tc.full_attention_layer_count();
        if full_count > 0 {
            ensure_dsa_k_caches_capacity(
                &self.device,
                &mut session.dsa_k_caches,
                &mut session.dsa_k_capacity_tokens,
                full_count,
                p0,
                p0 + n_tok,
                session.max_context,
                tc.index_head_dim,
                session.page_size,
            )?;
        }

        // Allocate or grow GDP snapshot buffers when speculative snapshot/tree mode is active.
        // If growing would replace the snapshot buffers while a deferred GDP rollback is
        // still pointing at them, flush the rollback first so snapshots are never clobbered.
        let need_gdp_snaps = !matches!(gdp_mode, GdpExecMode::Normal);
        if need_gdp_snaps && !session.gdp_states.is_empty() {
            if session.pending_gdp_rollback.is_some() && session.gdp_snap_capacity_slots < n_tok + 1
            {
                self.flush_pending_gdp_rollback(session)?;
            }
            ensure_gdp_snap_capacity(
                &self.device,
                &mut session.gdp_conv_snaps,
                &mut session.gdp_state_snaps,
                &mut session.gdp_snap_capacity_slots,
                session.gdp_states.len(),
                tc.gdp_conv_history_elems_per_layer(),
                tc.gdp_state_elems_per_layer(),
                n_tok + 1,
            )?;
        }

        let mut pending_gdp_rollback = session.pending_gdp_rollback;
        let all_promoted = self.all_moe_layers_promoted();
        let use_plain = !all_promoted;
        let use_tensor_moe =
            self.device.supports_moe_tensor_gemm() && self.scratch.moe_tensor_scratch.is_some();
        let max_gemv_tokens = if use_tensor_moe { 8 } else { 16 };
        let can_optimistic_1cb = n_tok <= max_gemv_tokens
            && vision_injections.is_empty()
            && capture_plan.is_none()
            && tc.hidden_size.is_multiple_of(4)
            && tc.n_routed_experts <= 512
            && tc.num_experts_per_tok <= 32
            && self
                .device
                .max_threads_per_threadgroup(MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL)
                .is_some()
            && self.layers.iter().all(|l| match &l.ffn {
                FfnGpuWeights::Moe(m) => is_gpu_single_moe_format(m.runtime.bank.format),
                _ => true,
            })
            && (all_promoted || self.warm_hit_streak >= 1);

        let out = if can_optimistic_1cb {
            self.run_forward_chunk_optimistic_1cb(
                session,
                tokens,
                logit_mode,
                gpu_taps,
                need_all_hiddens,
                gdp_mode,
                pending_gdp_rollback,
                mtp_h_gpu_dst,
            )?
        } else {
            let mut active_enc: Option<Encoder<'_>> = None;
            let mut loaded_moe_layers = 0usize;
            let body_res = run_forward_chunk_body(
                &self.device,
                &mut active_enc,
                use_plain,
                &self.config,
                &self.options,
                &self.weights,
                &mut self.io_transport,
                &self.kv_pool,
                &self.embed_tokens,
                &mut self.layers,
                &self.wide_residual_readout_logit,
                &self.final_norm,
                &self.lm_head,
                &mut self.scratch,
                session,
                tokens,
                chunk_global_offset,
                logit_mode,
                vision_injections,
                capture_plan,
                gpu_taps,
                need_all_hiddens,
                gdp_mode,
                pending_gdp_rollback.take(),
                mtp_h_gpu_dst,
                0,
                &mut loaded_moe_layers,
            );
            let gpu_drained = match &body_res {
                Ok(_) => true,
                Err(_) => flush_active_encoder(&mut active_enc).is_ok(),
            };
            if gpu_drained {
                for layer in &mut self.layers {
                    if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                        if let Some(ep) = m.runtime.pending_gpu_epoch.take() {
                            m.runtime.cache.advance_completed_epoch(ep);
                        }
                    }
                }
            }
            let out = body_res?;
            session.pending_gdp_rollback = None;
            self.last_step_used_optimistic_1cb = all_promoted;
            if !all_promoted && n_tok <= max_gemv_tokens {
                // Optimistic 1-CB (`can_resume_1cb`) handles `<= 1` missed layer in `<= 2` CBs;
                // when `>= 2` layers miss, the Stage A/B/C overlapped streamer hides NVMe I/O
                // behind Attention + Shared FFN without predicated re-launches.
                if loaded_moe_layers <= 1 {
                    self.warm_hit_streak = self.warm_hit_streak.saturating_add(1);
                } else {
                    self.warm_hit_streak = 0;
                }
            }
            out
        };
        session.position = p0 + n_tok;
        self.routed_tokens_total = self.routed_tokens_total.saturating_add(n_tok as u64);
        Ok(out)
    }

    /// Transactional 1-CB optimistic forward pass for `n_tok <= max_gemv_tokens`:
    /// - `FullResident`: binds `device.zero_u32_buffer()` and executes all 40 layers +
    ///   fused `moe_route_remap_plan_e512_f32` + fused `moe_gemv_w2_combine_mxfp4_r{1,4,8}`
    ///   in **1 single CB** (zero intermediate `expert_y` DRAM round-trip, zero `moe_combine`).
    /// - `Streamed` (`warm_hit_streak >= 1`): binds `scratch.abort_layer_buf` across all
    ///   MoE routers and state-mutating kernels. On `abort_tag == 0` (`>98%` of warm decode
    ///   steps), finishes all 40 layers in **1 single CB** (zero intermediate CPU syncs!).
    ///   On a rare miss at `miss_layer = abort_tag - 1`, layers `0..miss_layer` already
    ///   committed cleanly and `scratch.streams` holds `miss_layer`'s exact entry residual;
    ///   streams missing experts for `miss_layer`, updates `expert_to_slot_buf`, and resumes
    ///   cleanly from `start_layer = miss_layer` (or hands off `miss_layer..` to the
    ///   multi-wave overlapped streamer if `> 2` layers miss or `unique_needed > slot_count`).
    #[allow(clippy::too_many_arguments)]
    fn run_forward_chunk_optimistic_1cb(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        logit_mode: LogitMode,
        gpu_taps: Option<MistralLarge5GpuTapTarget<'_>>,
        need_all_hiddens: bool,
        gdp_mode: GdpExecMode<'_>,
        mut pending_gdp_rollback: Option<PendingGdpCommit>,
        mtp_h_gpu_dst: Option<&Buffer>,
    ) -> Result<MistralLarge5PromptOutput, MistralLarge5ModelError> {
        let tc = self.config.text_config.clone();
        let n_tok = tokens.len();
        let hidden = tc.hidden_size;
        let streams = tc.num_residual_streams;
        let p0 = session.position;
        let need_gdp_snaps = !matches!(gdp_mode, GdpExecMode::Normal);
        let all_promoted = self.all_moe_layers_promoted();
        let use_plain = !all_promoted;
        let wr_shape = WideResidualShape::new(hidden, n_tok, streams)?;
        let activation = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: tc.activation_tanh_clamp_scale,
        };

        write_u32_slice_zero_alloc(&mut self.scratch.mtp_anchor_tok_buf, tokens)?;

        let mut start_layer = 0usize;
        let mut misses_in_step = 0usize;
        let mut unique_scratch: Vec<u32> = Vec::with_capacity(n_tok * tc.num_experts_per_tok);

        loop {
            if !all_promoted {
                self.scratch
                    .abort_layer_buf
                    .write_range(0, &0u32.to_le_bytes())?;
            }
            let abort_flag = if all_promoted {
                None
            } else {
                Some(&self.scratch.abort_layer_buf)
            };
            let router_abort_buf = abort_flag.unwrap_or_else(|| self.device.zero_u32_buffer());
            let lin_scratch = LinearScratch::new().with_activation(Some(&self.scratch.linear_act));

            let mut active_enc: Option<Encoder<'_>> = None;
            let needs_chunked_head =
                matches!(logit_mode, LogitMode::AllRows | LogitMode::GreedyAllRows)
                    && n_tok > MAX_LOGITS_CHUNK_ROWS;

            let enc_res: Result<(), MistralLarge5ModelError> = (|| {
                if start_layer == 0 {
                    let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                    if let Some(commit) = pending_gdp_rollback.take() {
                        if !session.gdp_states.is_empty() {
                            encode_pending_gdp_rollback_into(enc, &tc, session, commit)?;
                        }
                    }
                    // For Streamed `TreeNonDestructive` (DFlash2 verify), pre-seed
                    // `gdp_conv_snaps[lin][0]` from `gdp_conv_histories[lin]` before layer 0 so
                    // `encode_gdp_commit_state(snap[0] -> history)` stays an exact identity no-op
                    // on any layer `l >= miss_layer` after an abort.
                    if !all_promoted
                        && matches!(gdp_mode, GdpExecMode::TreeNonDestructive(_))
                        && !session.gdp_states.is_empty()
                    {
                        let conv_elems = tc.gdp_conv_history_elems_per_layer();
                        if conv_elems > 0 {
                            for lin_idx in 0..session.gdp_states.len() {
                                encode_gdn_copy_f32_offsets(
                                    enc,
                                    &session.gdp_conv_histories[lin_idx],
                                    0,
                                    &session.gdp_conv_snaps[lin_idx],
                                    0,
                                    conv_elems,
                                )?;
                            }
                        }
                    }
                    encode_embed_gather(
                        enc,
                        n_tok,
                        tc.vocab_size,
                        hidden,
                        self.embed_tokens.as_embed_weight()?,
                        &self.scratch.mtp_anchor_tok_buf,
                        &self.scratch.embed_out,
                    )?;
                    let row_bytes = hidden * size_of::<f32>();
                    for t in 0..n_tok {
                        let src_off = t * row_bytes;
                        for s in 0..streams {
                            let dst_off = (t * streams + s) * row_bytes;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &self.scratch.embed_out,
                                src_off,
                                &self.scratch.streams,
                                dst_off,
                                hidden,
                            )?;
                        }
                    }
                }

                let mut full_idx = 0usize;
                let mut lin_idx = 0usize;
                let mut moe_layer_ord = 0usize;
                for layer in self.layers.iter().take(start_layer) {
                    match &layer.attn {
                        AttnGpuWeights::Linear(_) => lin_idx += 1,
                        AttnGpuWeights::Full(_) => full_idx += 1,
                    }
                    if matches!(layer.ffn, FfnGpuWeights::Moe(_)) {
                        moe_layer_ord += 1;
                    }
                }

                for (l, layer) in self.layers.iter().enumerate().skip(start_layer) {
                    let concurrent_layer = self.options.enable_concurrent_1cb
                        && n_tok <= SHARED_SIBLING_MAX_ROWS
                        && tc.head_dim == 256
                        && matches!(
                            self.kv_pool.layout().format,
                            KvFormat::Bf16 | KvFormat::Int8
                        )
                        && matches!(layer.ffn, FfnGpuWeights::Moe(_));

                    if concurrent_layer {
                        let FfnGpuWeights::Moe(moe) = &layer.ffn else {
                            unreachable!();
                        };
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        let lane_views = [BatchedLaneView {
                            session,
                            p0,
                            row_off: 0,
                            tokens: n_tok,
                            gdp_mode,
                            need_gdp_snaps,
                        }];
                        let (w1_tiles, w2_tiles) = single_moe_gemv_tiles(
                            moe.runtime.bank.format,
                            n_tok,
                            tc.moe_intermediate_size,
                            tc.moe_latent_size,
                        );
                        encode_moe_layer_concurrent_5wave(
                            &self.device,
                            enc,
                            &tc,
                            layer,
                            moe,
                            &self.kv_pool,
                            &self.scratch,
                            &lane_views,
                            lin_idx,
                            full_idx,
                            moe_layer_ord,
                            l,
                            n_tok,
                            self.options.dsa_micro_batch_rows,
                            abort_flag,
                            router_abort_buf,
                            w1_tiles,
                            w2_tiles,
                            activation,
                        )?;
                        match &layer.attn {
                            AttnGpuWeights::Linear(_) => lin_idx += 1,
                            AttnGpuWeights::Full(_) => full_idx += 1,
                        }
                        moe_layer_ord += 1;
                        if let Some(gt) = gpu_taps {
                            for (slot_idx, &target_l) in gt.target_layer_ids.iter().enumerate() {
                                if target_l == l {
                                    let enc = open_active_encoder(
                                        &self.device,
                                        &mut active_enc,
                                        use_plain,
                                    )?;
                                    encode_wide_residual_read(
                                        enc,
                                        wr_shape,
                                        &self.scratch.streams,
                                        &self.wide_residual_readout_logit,
                                        gt.dst_buffers[slot_idx],
                                    )?;
                                }
                            }
                        }
                        continue;
                    }

                    let has_routed = if let FfnGpuWeights::Moe(moe) = &layer.ffn {
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        let shortcut_shared = encode_wide_residual_read_rmsnorm_shared(
                            &self.device,
                            enc,
                            wr_shape,
                            &self.scratch.streams,
                            &moe.shortcut_read_logit,
                            &moe.shortcut_norm,
                            &self.scratch.shortcut_in,
                            &self.scratch.shared_act_f16,
                            &self.scratch.shared_act_row_sums,
                            tc.rms_norm_eps,
                            true,
                        )?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(n_tok, tc.n_routed_experts, hidden),
                            &self.scratch.shortcut_in,
                            &shortcut_shared,
                            &moe.gate,
                            &self.scratch.router_logits,
                            lin_scratch,
                        )?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(n_tok, tc.moe_latent_size, hidden),
                            &self.scratch.shortcut_in,
                            &shortcut_shared,
                            &moe.routed_expert_down_proj,
                            &self.scratch.moe_latent,
                            lin_scratch,
                        )?;
                        let slice_bytes = self.scratch.all_topk_ids_stride_u32 * size_of::<u32>();
                        let raw_topk_slice = self
                            .scratch
                            .all_topk_ids_buf
                            .byte_slice(moe_layer_ord * slice_bytes, slice_bytes)?;
                        let (w1_tiles, w2_tiles) = single_moe_gemv_tiles(
                            moe.runtime.bank.format,
                            n_tok,
                            tc.moe_intermediate_size,
                            tc.moe_latent_size,
                        );
                        encode_moe_route_remap_plan_e512_ws(
                            enc,
                            &self.scratch.router_logits,
                            Some(&moe.router_biases),
                            &moe.runtime.expert_to_slot_buf,
                            router_abort_buf,
                            &raw_topk_slice,
                            &self.scratch.moe_ws,
                            n_tok,
                            moe.runtime.bank.num_experts,
                            tc.num_experts_per_tok,
                            MoeScoringKind::Sigmoid,
                            tc.norm_topk_prob,
                            tc.routed_scaling_factor,
                            w1_tiles,
                            w2_tiles,
                            (l + 1) as u32,
                        )?;
                        dispatch_moe_single_planned_combine(
                            enc,
                            &moe.runtime,
                            &self.scratch.moe_latent,
                            &self.scratch.moe_ws,
                            &self.scratch.moe_mix,
                            n_tok,
                            moe.runtime.slot_count(),
                            tc.num_experts_per_tok,
                            tc.moe_latent_size,
                            tc.moe_intermediate_size,
                            activation,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.moe_mix,
                            &moe.routed_expert_norm,
                            &self.scratch.moe_mix,
                            tc.moe_latent_size,
                            n_tok,
                            tc.rms_norm_eps,
                        )?;
                        encode_gpu_linear(
                            enc,
                            LinearParams::f32_out(n_tok, hidden, tc.moe_latent_size),
                            &self.scratch.moe_mix,
                            &moe.routed_expert_up_proj,
                            &self.scratch.routed_out,
                            lin_scratch,
                        )?;
                        moe_layer_ord += 1;
                        true
                    } else {
                        false
                    };

                    let has_attn_siblings = match &layer.attn {
                        AttnGpuWeights::Linear(_) => true,
                        AttnGpuWeights::Full(full) => full.indexer.is_some(),
                    };
                    let attn_shared = {
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        encode_wide_residual_read_rmsnorm_shared(
                            &self.device,
                            enc,
                            wr_shape,
                            &self.scratch.streams,
                            &layer.attn_wide_res.read_logit,
                            &layer.input_layernorm,
                            &self.scratch.attn_in,
                            &self.scratch.shared_act_f16,
                            &self.scratch.shared_act_row_sums,
                            tc.rms_norm_eps,
                            has_attn_siblings,
                        )?
                    };

                    match &layer.attn {
                        AttnGpuWeights::Linear(gdp) => {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_gdp_attention_into(
                                enc,
                                &tc,
                                gdp,
                                session,
                                &self.scratch,
                                &attn_shared,
                                lin_idx,
                                lin_scratch,
                                n_tok,
                                need_gdp_snaps,
                                gdp_mode,
                                abort_flag,
                            )?;
                            lin_idx += 1;
                        }
                        AttnGpuWeights::Full(full) => {
                            execute_full_mqa_dsa_attention_with_encoder(
                                &self.device,
                                &mut active_enc,
                                use_plain,
                                &self.kv_pool,
                                full_idx,
                                &tc,
                                full,
                                &self.scratch.attn_in,
                                &attn_shared,
                                &session.page_table_buf,
                                &session.dsa_k_caches[full_idx],
                                &self.scratch.mqa_qkv,
                                &self.scratch.mqa_k_slice,
                                self.scratch.split_gguf.as_ref().map(|s| &s.mqa_v_contig),
                                &self.scratch.mqa_out,
                                &self.scratch.idx_q_normed,
                                &self.scratch.idx_q,
                                &self.scratch.idx_k,
                                &self.scratch.idx_w,
                                &self.scratch.idx_scores,
                                &self.scratch.idx_topk_indices,
                                &self.scratch.idx_key_counts,
                                &self.scratch.attn_out,
                                lin_scratch,
                                n_tok,
                                p0,
                                self.options.dsa_micro_batch_rows,
                                abort_flag,
                            )?;
                            full_idx += 1;
                        }
                    }

                    match (
                        &layer.ffn_wide_res,
                        &layer.post_attention_layernorm,
                        &layer.ffn,
                    ) {
                        (None, _, FfnGpuWeights::None) => {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_write_predicated(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.attn_out,
                                None,
                                &layer.attn_wide_res.write_logit,
                                &layer.attn_wide_res.retention_logit,
                                tc.wide_residual_max_forget,
                                abort_flag,
                            )?;
                        }
                        (Some(fwr), Some(post_norm), ffn_w) => {
                            let (w1, w2) = match ffn_w {
                                FfnGpuWeights::Dense(d) => (&d.w1, &d.w2),
                                FfnGpuWeights::Moe(m) => (&m.shared_w1, &m.shared_w2),
                                FfnGpuWeights::None => unreachable!(),
                            };
                            let ffn_inter = w1.out_features();
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_write_read_rmsnorm_predicated(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.attn_out,
                                None,
                                &layer.attn_wide_res.write_logit,
                                &layer.attn_wide_res.retention_logit,
                                &fwr.read_logit,
                                post_norm,
                                &self.scratch.ffn_in,
                                tc.wide_residual_max_forget,
                                tc.rms_norm_eps,
                                abort_flag,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(n_tok, ffn_inter, hidden),
                                &self.scratch.ffn_in,
                                w1,
                                &self.scratch.ffn_hidden,
                                lin_scratch,
                            )?;
                            encode_clamped_squared_relu_f32(
                                enc,
                                &self.scratch.ffn_hidden,
                                n_tok * ffn_inter,
                                tc.activation_tanh_clamp_scale,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(n_tok, hidden, ffn_inter),
                                &self.scratch.ffn_hidden,
                                w2,
                                &self.scratch.ffn_out,
                                lin_scratch,
                            )?;
                            encode_wide_residual_write_predicated(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.ffn_out,
                                if has_routed {
                                    Some(&self.scratch.routed_out)
                                } else {
                                    None
                                },
                                &fwr.write_logit,
                                &fwr.retention_logit,
                                tc.wide_residual_max_forget,
                                abort_flag,
                            )?;
                        }
                        _ => {
                            return Err(MistralLarge5ModelError::InvalidInput(format!(
                                "inconsistent FFN metadata at layer {l}"
                            )))
                        }
                    }

                    if let Some(gt) = gpu_taps {
                        for (slot_idx, &target_l) in gt.target_layer_ids.iter().enumerate() {
                            if target_l == l {
                                let enc =
                                    open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                                encode_wide_residual_read(
                                    enc,
                                    wr_shape,
                                    &self.scratch.streams,
                                    &self.wide_residual_readout_logit,
                                    gt.dst_buffers[slot_idx],
                                )?;
                            }
                        }
                    }
                }

                // Final wide-residual readout + RMSNorm + optional MTP GPU hidden copy + lm_head/argmax.
                let last_h_view = self.scratch.final_hidden.f32_rows(n_tok - 1, 1, hidden)?;
                let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                encode_wide_residual_read_rmsnorm(
                    enc,
                    wr_shape,
                    &self.scratch.streams,
                    &self.wide_residual_readout_logit,
                    &self.final_norm,
                    &self.scratch.final_hidden,
                    tc.rms_norm_eps,
                )?;
                if let Some(dst) = mtp_h_gpu_dst {
                    encode_gdn_copy_f32_offsets(
                        enc,
                        &self.scratch.final_hidden,
                        0,
                        dst,
                        0,
                        n_tok * hidden,
                    )?;
                }
                if !needs_chunked_head {
                    match logit_mode {
                        LogitMode::None => {}
                        LogitMode::LastRow => {
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(1, tc.vocab_size, hidden),
                                &last_h_view,
                                &self.lm_head,
                                &self.scratch.logits_buf,
                                lin_scratch,
                            )?;
                        }
                        LogitMode::AllRows => {
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(n_tok, tc.vocab_size, hidden),
                                &self.scratch.final_hidden,
                                &self.lm_head,
                                &self.scratch.logits_buf,
                                lin_scratch,
                            )?;
                        }
                        LogitMode::GreedyLastRow => {
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(1, tc.vocab_size, hidden),
                                &last_h_view,
                                &self.lm_head,
                                &self.scratch.logits_buf,
                                lin_scratch,
                            )?;
                            encode_argmax_rows_into(enc, &self.scratch, tc.vocab_size, 1)?;
                        }
                        LogitMode::GreedyAllRows => {
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(n_tok, tc.vocab_size, hidden),
                                &self.scratch.final_hidden,
                                &self.lm_head,
                                &self.scratch.logits_buf,
                                lin_scratch,
                            )?;
                            encode_argmax_rows_into(enc, &self.scratch, tc.vocab_size, n_tok)?;
                        }
                    }
                }
                Ok(())
            })();

            let flush_res = flush_active_encoder(&mut active_enc);
            enc_res?;
            flush_res?;
            // CB finished cleanly: release any pending epoch pins from earlier miss resumes
            // and mark deferred rollback as already applied across all GDP layers.
            session.pending_gdp_rollback = None;
            for layer in &mut self.layers {
                if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                    if let Some(ep) = m.runtime.pending_gpu_epoch.take() {
                        m.runtime.cache.advance_completed_epoch(ep);
                    }
                }
            }

            let abort_tag = if all_promoted {
                0u32
            } else {
                read_u32_buf(&self.scratch.abort_layer_buf, 1)?[0]
            };
            if abort_tag == 0 {
                self.last_step_used_optimistic_1cb = misses_in_step == 0;
                if !all_promoted {
                    self.warm_hit_streak = self.warm_hit_streak.saturating_add(1);
                }
                let last_h_view = self.scratch.final_hidden.f32_rows(n_tok - 1, 1, hidden)?;
                let (all_h, last_hidden) = if need_all_hiddens {
                    let all = read_f32_buf(&self.scratch.final_hidden, n_tok * hidden)?;
                    let last = all[(n_tok - 1) * hidden..n_tok * hidden].to_vec();
                    (Some(all), last)
                } else if matches!(
                    logit_mode,
                    LogitMode::GreedyLastRow | LogitMode::GreedyAllRows
                ) && (session.mtp.is_none() || mtp_h_gpu_dst.is_some())
                {
                    (None, Vec::new())
                } else {
                    (None, read_f32_buf(&last_h_view, hidden)?)
                };
                let (logits, greedy_tokens) = match logit_mode {
                    LogitMode::None => (Vec::new(), Vec::new()),
                    LogitMode::LastRow => (
                        read_f32_buf(&self.scratch.logits_buf, tc.vocab_size)?,
                        Vec::new(),
                    ),
                    LogitMode::AllRows => (
                        read_f32_buf(&self.scratch.logits_buf, n_tok * tc.vocab_size)?,
                        Vec::new(),
                    ),
                    LogitMode::GreedyLastRow => {
                        (Vec::new(), read_u32_buf(&self.scratch.greedy_ids_buf, 1)?)
                    }
                    LogitMode::GreedyAllRows => (
                        Vec::new(),
                        read_u32_buf(&self.scratch.greedy_ids_buf, n_tok)?,
                    ),
                };
                return Ok(MistralLarge5PromptOutput {
                    logits,
                    greedy_tokens,
                    last_hidden,
                    all_hiddens: all_h,
                    block_readout_taps: Vec::new(),
                });
            }

            // Transactional miss recovery at `miss_layer = abort_tag - 1`.
            self.optimistic_aborts = self.optimistic_aborts.saturating_add(1);
            let miss_layer = (abort_tag - 1) as usize;
            let miss_moe_ord = self
                .layers
                .iter()
                .take(miss_layer)
                .filter(|layer| matches!(layer.ffn, FfnGpuWeights::Moe(_)))
                .count();
            let total_assign = n_tok * tc.num_experts_per_tok;
            let slice_bytes = self.scratch.all_topk_ids_stride_u32 * size_of::<u32>();
            let raw_topk_slice = self
                .scratch
                .all_topk_ids_buf
                .byte_slice(miss_moe_ord * slice_bytes, slice_bytes)?;
            read_u32_into_scratch(
                &raw_topk_slice,
                total_assign,
                &mut self.scratch.topk_ids_scratch,
            );

            unique_scratch.clear();
            unique_scratch.extend_from_slice(&self.scratch.topk_ids_scratch);
            unique_scratch.sort_unstable();
            unique_scratch.dedup();

            let can_resume_1cb = if let Some(FfnGpuWeights::Moe(moe)) =
                self.layers.get(miss_layer).map(|l| &l.ffn)
            {
                misses_in_step < 1 && unique_scratch.len() <= moe.runtime.slot_count()
            } else {
                false
            };

            if can_resume_1cb {
                let FfnGpuWeights::Moe(moe) = &mut self.layers[miss_layer].ffn else {
                    unreachable!();
                };
                moe.runtime.cache.release_all_pins();
                moe.runtime.epoch = moe.runtime.epoch.saturating_add(1);
                let waves = moe.runtime.cache.plan_step_waves_with_phase(
                    &self.scratch.topk_ids_scratch,
                    n_tok,
                    tc.num_experts_per_tok,
                    moe.runtime.epoch,
                    StepPhase::DecodeOrVerify,
                )?;
                if let Some(last) = waves.last() {
                    moe.runtime.epoch = last.wave_epoch;
                }
                let last_idx = waves.len().saturating_sub(1);
                for (wi, wave) in waves.iter().enumerate() {
                    if !wave.loads.is_empty() {
                        let pool = moe.runtime.backing.slot_pool_mut()?;
                        self.io_transport.stream_bank_wave_into_pool_cached(
                            &self.weights,
                            &moe.runtime.bank,
                            &wave.loads,
                            pool,
                            Some(&mut moe.runtime.validated_scales),
                        )?;
                    }
                    if wi < last_idx {
                        moe.runtime.cache.advance_completed_epoch(wave.wave_epoch);
                    }
                }
                let all_resident = unique_scratch
                    .iter()
                    .all(|&eid| moe.runtime.cache.slot_of(eid).is_some());
                moe.runtime.sync_expert_to_slot_buf()?;
                maybe_register_moe_pool_residency(&self.device, &mut moe.runtime);
                if all_resident {
                    if let Some(last) = waves.last() {
                        moe.runtime.pending_gpu_epoch = Some(last.wave_epoch);
                    }
                    misses_in_step += 1;
                    start_layer = miss_layer;
                    continue;
                }
                if let Some(last) = waves.last() {
                    moe.runtime.cache.advance_completed_epoch(last.wave_epoch);
                }
            }

            // Fallback to overlapped multi-wave streamer cleanly from `start_layer = miss_layer`.
            self.warm_hit_streak = 0;
            self.last_step_used_optimistic_1cb = false;
            let mut fallback_enc: Option<Encoder<'_>> = None;
            let mut loaded_moe_layers = 0usize;
            let fallback_res = run_forward_chunk_body(
                &self.device,
                &mut fallback_enc,
                use_plain,
                &self.config,
                &self.options,
                &self.weights,
                &mut self.io_transport,
                &self.kv_pool,
                &self.embed_tokens,
                &mut self.layers,
                &self.wide_residual_readout_logit,
                &self.final_norm,
                &self.lm_head,
                &mut self.scratch,
                session,
                tokens,
                0,
                logit_mode,
                &[],
                None,
                gpu_taps,
                need_all_hiddens,
                gdp_mode,
                None,
                mtp_h_gpu_dst,
                miss_layer,
                &mut loaded_moe_layers,
            );
            let gpu_drained = match &fallback_res {
                Ok(_) => true,
                Err(_) => flush_active_encoder(&mut fallback_enc).is_ok(),
            };
            if gpu_drained {
                for layer in &mut self.layers {
                    if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                        if let Some(ep) = m.runtime.pending_gpu_epoch.take() {
                            m.runtime.cache.advance_completed_epoch(ep);
                        }
                    }
                }
            }
            return fallback_res;
        }
    }

    /// Flush any accumulated target `(token, hidden)` pairs in `session.mtp` through
    /// the KV-only MTP prefix fast path (`embed -> norm_e/norm_h -> concat2 ->
    /// eagle_linear -> input_layernorm -> qkv_proj -> paged KV + indexer.wk +
    /// dsa_tok_k_norm_store`, skipping 100% of MoE, MQA, `o_proj`, shared experts,
    /// `mtp.norm`, and `lm_head`), clearing `pending_tokens` / `pending_hiddens` while
    /// retaining only the single trailing `last_target_h`.
    ///
    /// Call before taking a prefix checkpoint or periodically on long prefills so MTP KV
    /// and DSA pages are materialized for hot/cold prefix reuse with zero pending-hidden bloat.
    pub fn flush_mtp_pending(
        &mut self,
        session: &mut MistralLarge5SessionState,
    ) -> Result<(), MistralLarge5ModelError> {
        if self.mtp_module.is_none() || session.mtp.is_none() {
            return Ok(());
        }
        let hidden = self.config.text_config.hidden_size;
        let max_batch = self.scratch.max_batch.max(1);

        // Handle GPU-resident pending rows directly without host round-trip for prefix rows.
        let gpu_pending_len = session.mtp.as_ref().map_or(0, |ms| ms.pending_h_gpu_len);
        let last_on_gpu = session
            .mtp
            .as_ref()
            .is_some_and(|ms| ms.last_target_h_on_gpu);
        if gpu_pending_len > 0 || last_on_gpu {
            let ms = session.mtp.as_mut().expect("session mtp enabled");
            if last_on_gpu {
                let tail = read_f32_buf_at(&ms.pending_h_gpu, gpu_pending_len * hidden, hidden)?;
                ms.last_target_h = Some(tail);
                ms.last_target_h_on_gpu = false;
            }
            if gpu_pending_len > 0 && ms.pending_hiddens.is_empty() {
                let pending_toks = std::mem::take(&mut ms.pending_tokens);
                ms.pending_h_gpu_len = 0;
                let h_gpu = ms.pending_h_gpu.clone();
                let mut cursor = 0usize;
                while cursor < pending_toks.len() {
                    let n = (pending_toks.len() - cursor).min(max_batch);
                    let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
                    self.run_mtp_kv_only_prefix(
                        session,
                        &pending_toks[cursor..cursor + n],
                        MtpHiddenSource::GpuRows {
                            buf: &h_gpu,
                            row_offset: cursor,
                        },
                        base_pos,
                    )?;
                    session.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
                    cursor += n;
                }
                return Ok(());
            }
        }

        let (pending_toks, pending_h) = {
            let ms = session.mtp.as_mut().expect("session mtp enabled");
            if ms.pending_tokens.is_empty() {
                return Ok(());
            }
            (
                std::mem::take(&mut ms.pending_tokens),
                std::mem::take(&mut ms.pending_hiddens),
            )
        };
        let mut cursor = 0usize;
        while cursor < pending_toks.len() {
            let n = (pending_toks.len() - cursor).min(max_batch);
            let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
            self.run_mtp_kv_only_prefix(
                session,
                &pending_toks[cursor..cursor + n],
                MtpHiddenSource::Host(&pending_h[cursor * hidden..(cursor + n) * hidden]),
                base_pos,
            )?;
            session.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
            cursor += n;
        }
        Ok(())
    }

    /// Propose up to `max_drafts` (typically `3`) speculative tokens using native MoE-MTP
    /// (`mtp.layers.0`), chaining KV-only prefix rows (`0 .. pending_len - 1`) and all
    /// `max_drafts` autoregressive `M = 1` draft steps inside **1 single Metal command buffer**
    /// via `encode_embed_gather_copy_hidden_r1`, GPU `expert_to_slot_buf` optimistic indirect
    /// MoE + fused `w2_combine`, and 2-stage `Q2G64 -> Q8G64` draft `lm_head` argmax.
    pub fn propose_mtp(
        &mut self,
        session: &mut MistralLarge5SessionState,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<MistralLarge5MtpDraftOut, MistralLarge5ModelError> {
        if max_drafts == 0 {
            return Ok(MistralLarge5MtpDraftOut {
                draft_tokens: Vec::new(),
            });
        }
        self.enable_session_mtp(session)?;
        let tc = self.config.text_config.clone();
        let hidden = tc.hidden_size;
        let max_batch = self.scratch.max_batch;

        let can_mtp_1cb = {
            let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
            is_gpu_single_moe_format(mtp_mod.moe_runtime.bank.format)
                && tc.n_routed_experts <= 512
                && tc.num_experts_per_tok <= 32
                && hidden.is_multiple_of(4)
                && max_drafts <= MAX_GDP_TREE_NODES
                && self
                    .device
                    .max_threads_per_threadgroup(MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL)
                    .is_some()
        };

        // Fast GPU-resident path (100% of steady-state speculative decode rounds after `verify_mtp`).
        let use_gpu_pending = {
            let ms = session.mtp.as_ref().expect("session mtp enabled");
            ms.pending_hiddens.is_empty() && (ms.last_target_h_on_gpu || ms.pending_h_gpu_len > 0)
        };

        if use_gpu_pending {
            let (pending_toks, h_gpu) = {
                let ms = session.mtp.as_mut().expect("session mtp enabled");
                if ms.last_target_h_on_gpu {
                    ms.pending_tokens.push(anchor_token);
                    ms.pending_h_gpu_len += 1;
                    ms.last_target_h_on_gpu = false;
                }
                if ms.pending_tokens.is_empty() {
                    return Ok(MistralLarge5MtpDraftOut {
                        draft_tokens: Vec::new(),
                    });
                }
                ms.pending_h_gpu_len = 0;
                (
                    std::mem::take(&mut ms.pending_tokens),
                    ms.pending_h_gpu.clone(),
                )
            };

            let prefix_len = pending_toks.len().saturating_sub(1);
            let mut prefix_cursor = 0usize;
            if can_mtp_1cb {
                // Flush any overflow prefix chunks above `max_batch - 1` so the final
                // prefix + all `max_drafts` draft steps chain into ONE single CB.
                while prefix_len.saturating_sub(prefix_cursor) >= max_batch {
                    let n = (prefix_len - prefix_cursor).min(max_batch);
                    let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
                    self.run_mtp_kv_only_prefix(
                        session,
                        &pending_toks[prefix_cursor..prefix_cursor + n],
                        MtpHiddenSource::GpuRows {
                            buf: &h_gpu,
                            row_offset: prefix_cursor,
                        },
                        base_pos,
                    )?;
                    session.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
                    prefix_cursor += n;
                }
                return self.propose_mtp_1cb(
                    session,
                    &pending_toks[prefix_cursor..prefix_len],
                    pending_toks[prefix_len],
                    MtpHiddenSource::GpuRows {
                        buf: &h_gpu,
                        row_offset: prefix_cursor,
                    },
                    MtpHiddenSource::GpuRows {
                        buf: &h_gpu,
                        row_offset: prefix_len,
                    },
                    max_drafts,
                );
            }

            if prefix_len > 0 {
                while prefix_cursor < prefix_len {
                    let n = (prefix_len - prefix_cursor).min(max_batch);
                    let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
                    self.run_mtp_kv_only_prefix(
                        session,
                        &pending_toks[prefix_cursor..prefix_cursor + n],
                        MtpHiddenSource::GpuRows {
                            buf: &h_gpu,
                            row_offset: prefix_cursor,
                        },
                        base_pos,
                    )?;
                    session.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
                    prefix_cursor += n;
                }
            }
            let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
            let first_draft = self
                .run_mtp_batch_from_src(
                    session,
                    &pending_toks[prefix_len..=prefix_len],
                    MtpHiddenSource::GpuRows {
                        buf: &h_gpu,
                        row_offset: prefix_len,
                    },
                    base_pos,
                    true,
                )?
                .expect("greedy draft token");
            session.mtp.as_mut().expect("mtp").committed_pos = base_pos + 1;
            return self.finish_mtp_recursive_drafts(session, first_draft, max_drafts);
        }

        // Host pending path (initial step after prefill or snapshot restore).
        {
            let ms = session.mtp.as_mut().expect("session mtp enabled");
            if let Some(prev_h) = ms.last_target_h.take() {
                ms.pending_tokens.push(anchor_token);
                ms.pending_hiddens.extend_from_slice(&prev_h);
            }
            if ms.pending_tokens.is_empty() {
                return Ok(MistralLarge5MtpDraftOut {
                    draft_tokens: Vec::new(),
                });
            }
        }
        let (pending_toks, pending_h) = {
            let ms = session.mtp.as_mut().expect("session mtp enabled");
            (
                std::mem::take(&mut ms.pending_tokens),
                std::mem::take(&mut ms.pending_hiddens),
            )
        };

        let prefix_len = pending_toks.len().saturating_sub(1);
        let mut prefix_cursor = 0usize;
        if can_mtp_1cb {
            while prefix_len.saturating_sub(prefix_cursor) >= max_batch {
                let n = (prefix_len - prefix_cursor).min(max_batch);
                let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
                self.run_mtp_kv_only_prefix(
                    session,
                    &pending_toks[prefix_cursor..prefix_cursor + n],
                    MtpHiddenSource::Host(
                        &pending_h[prefix_cursor * hidden..(prefix_cursor + n) * hidden],
                    ),
                    base_pos,
                )?;
                session.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
                prefix_cursor += n;
            }
            return self.propose_mtp_1cb(
                session,
                &pending_toks[prefix_cursor..prefix_len],
                pending_toks[prefix_len],
                MtpHiddenSource::Host(&pending_h[prefix_cursor * hidden..prefix_len * hidden]),
                MtpHiddenSource::Host(&pending_h[prefix_len * hidden..(prefix_len + 1) * hidden]),
                max_drafts,
            );
        }

        if prefix_len > 0 {
            while prefix_cursor < prefix_len {
                let n = (prefix_len - prefix_cursor).min(max_batch);
                let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
                self.run_mtp_kv_only_prefix(
                    session,
                    &pending_toks[prefix_cursor..prefix_cursor + n],
                    MtpHiddenSource::Host(
                        &pending_h[prefix_cursor * hidden..(prefix_cursor + n) * hidden],
                    ),
                    base_pos,
                )?;
                session.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
                prefix_cursor += n;
            }
        }
        let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
        let first_draft = self
            .run_mtp_batch_from_src(
                session,
                &pending_toks[prefix_len..=prefix_len],
                MtpHiddenSource::Host(&pending_h[prefix_len * hidden..(prefix_len + 1) * hidden]),
                base_pos,
                true,
            )?
            .expect("greedy draft token");
        session.mtp.as_mut().expect("mtp").committed_pos = base_pos + 1;
        self.finish_mtp_recursive_drafts(session, first_draft, max_drafts)
    }

    fn finish_mtp_recursive_drafts(
        &mut self,
        session: &mut MistralLarge5SessionState,
        first_draft: u32,
        max_drafts: usize,
    ) -> Result<MistralLarge5MtpDraftOut, MistralLarge5ModelError> {
        let mut drafts = Vec::with_capacity(max_drafts);
        drafts.push(first_draft);
        let mut cur_tok = first_draft;
        let base_tent_pos = session.mtp.as_ref().expect("mtp").committed_pos;
        for step_offset in 0..max_drafts.saturating_sub(1) {
            let tent_pos = base_tent_pos + step_offset;
            let d = self
                .run_mtp_batch_from_src(
                    session,
                    &[cur_tok],
                    MtpHiddenSource::GpuFinalHiddenRow0,
                    tent_pos,
                    true,
                )?
                .expect("recursive draft token");
            drafts.push(d);
            cur_tok = d;
        }
        Ok(MistralLarge5MtpDraftOut {
            draft_tokens: drafts,
        })
    }

    /// Single-CB autoregressive `max_drafts`-step MTP draft chain:
    /// encodes KV-only prefix (`rem_prefix_toks`) + all `max_drafts` `M = 1` MTP steps
    /// inside ONE single compute encoder using GPU `expert_to_slot_buf` optimistic
    /// indirect MoE + fused `w2_combine`, `encode_embed_gather_copy_hidden_r1` step
    /// bridging, and 2-stage `Q2G64 -> Q8G64` draft `lm_head` argmax (`12 B` readback).
    fn propose_mtp_1cb(
        &mut self,
        session: &mut MistralLarge5SessionState,
        rem_prefix_toks: &[u32],
        anchor_tok: u32,
        h_src_prefix: MtpHiddenSource<'_>,
        h_src_anchor: MtpHiddenSource<'_>,
        max_drafts: usize,
    ) -> Result<MistralLarge5MtpDraftOut, MistralLarge5ModelError> {
        let tc = self.config.text_config.clone();
        let hidden = tc.hidden_size;
        let qkv_dim = tc.full_attn_qkv_dim();
        let q_dim = tc.full_attn_q_dim();
        let hd = tc.head_dim;
        let base_pos = session.mtp.as_ref().expect("mtp").committed_pos;
        let prefix_len = rem_prefix_toks.len();
        let anchor_pos = base_pos + prefix_len;
        let max_end_pos = anchor_pos + max_drafts;

        // Pre-allocate MTP KV pages and DSA key cache capacity once for prefix + all draft steps.
        {
            let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
            let ms = session.mtp.as_mut().expect("session mtp enabled");
            let needed_pages = max_end_pos.div_ceil(session.page_size);
            while ms.kv_pages.len() < needed_pages {
                ms.kv_pages.push(Arc::new(mtp_mod.kv_pool.allocate()?));
            }
            sync_page_table_buf(&mut ms.page_table_buf, &ms.kv_pages)?;
            if mtp_mod.attn.indexer.is_some() {
                ensure_mtp_dsa_k_capacity(
                    &self.device,
                    &mut ms.dsa_k_cache,
                    &mut ms.dsa_k_capacity_tokens,
                    base_pos,
                    max_end_pos,
                    session.max_context,
                    tc.index_head_dim,
                    session.page_size,
                )?;
            }
        }

        if prefix_len > 0 {
            write_u32_slice_zero_alloc(&mut self.scratch.mtp_anchor_tok_buf, rem_prefix_toks)?;
        }
        write_u32_slice_zero_alloc(&mut self.scratch.mtp_single_tok_buf, &[anchor_tok])?;

        let activation = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: tc.activation_tanh_clamp_scale,
        };
        let w1_tiles_r1 = moe_mxfp4_w1_tiles_per_expert(1, tc.moe_intermediate_size);
        let w2_tiles_r1 = moe_mxfp4_w2_combine_tiles_per_expert(tc.moe_latent_size);
        let mtp_topk_ord = tc.moe_layer_count();
        let topk_slice_bytes = self.scratch.all_topk_ids_stride_u32 * size_of::<u32>();
        let use_q2_head = self.q2_draft_lm_head.is_some()
            && matches!(
                self.lm_head,
                GpuLinearWeight::Affine {
                    bits: QuantBits::Q8,
                    ..
                }
            );

        for retry in 0..=2usize {
            let run_prefix = retry == 0 && prefix_len > 0;
            let is_streamed = !self
                .mtp_module
                .as_ref()
                .expect("mtp loaded")
                .moe_runtime
                .promoted_full;
            if is_streamed {
                self.scratch
                    .abort_layer_buf
                    .write_range(0, &0u32.to_le_bytes())?;
            }
            if run_prefix {
                if let MtpHiddenSource::Host(h_pref) = h_src_prefix {
                    self.scratch
                        .mtp_h
                        .write_range(0, &f32_slice_to_bytes(h_pref))?;
                }
                if let MtpHiddenSource::Host(h_anc) = h_src_anchor {
                    self.scratch.mtp_h.write_range(
                        prefix_len * hidden * size_of::<f32>(),
                        &f32_slice_to_bytes(h_anc),
                    )?;
                }
            } else if let MtpHiddenSource::Host(h_anc) = h_src_anchor {
                self.scratch
                    .mtp_h
                    .write_range(0, &f32_slice_to_bytes(h_anc))?;
            }

            let abort_flag = if is_streamed {
                Some(&self.scratch.abort_layer_buf)
            } else {
                None
            };
            let router_abort_buf = abort_flag.unwrap_or_else(|| self.device.zero_u32_buffer());
            let lin_scratch = LinearScratch::new().with_activation(Some(&self.scratch.linear_act));
            let use_plain = is_streamed || !self.all_moe_layers_promoted();
            let mut active_enc: Option<Encoder<'_>> = None;

            let enc_res: Result<(), MistralLarge5ModelError> = (|| {
                let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
                let ms = session.mtp.as_ref().expect("session mtp enabled");

                // 1. Optional KV-only prefix (`0..prefix_len`), coalesced into the SAME CB!
                if run_prefix {
                    let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                    match h_src_prefix {
                        MtpHiddenSource::Host(_) => {}
                        MtpHiddenSource::GpuRows { buf, row_offset } => {
                            encode_gdn_copy_f32_offsets(
                                enc,
                                buf,
                                row_offset * hidden * size_of::<f32>(),
                                &self.scratch.mtp_h,
                                0,
                                prefix_len * hidden,
                            )?;
                        }
                        MtpHiddenSource::GpuFinalHiddenRow0 => {
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &self.scratch.final_hidden,
                                0,
                                &self.scratch.mtp_h,
                                0,
                                prefix_len * hidden,
                            )?;
                        }
                    }
                    encode_embed_gather(
                        enc,
                        prefix_len,
                        tc.vocab_size,
                        hidden,
                        self.embed_tokens.as_embed_weight()?,
                        &self.scratch.mtp_anchor_tok_buf,
                        &self.scratch.mtp_emb,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_emb,
                        &mtp_mod.norm_e,
                        &self.scratch.mtp_emb,
                        hidden,
                        prefix_len,
                        tc.rms_norm_eps,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_h,
                        &mtp_mod.norm_h,
                        &self.scratch.mtp_h,
                        hidden,
                        prefix_len,
                        tc.rms_norm_eps,
                    )?;
                    encode_concat2_f32(
                        enc,
                        prefix_len,
                        hidden,
                        &self.scratch.mtp_emb,
                        &self.scratch.mtp_h,
                        &self.scratch.mtp_cat,
                    )?;
                    encode_linear(
                        enc,
                        LinearParams::f32_out(prefix_len, hidden, 2 * hidden),
                        &self.scratch.mtp_cat,
                        mtp_mod.eagle_linear.as_linear_weight(),
                        &self.scratch.mtp_x,
                        lin_scratch,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_x,
                        &mtp_mod.input_layernorm,
                        &self.scratch.attn_in,
                        hidden,
                        prefix_len,
                        tc.rms_norm_eps,
                    )?;
                    let attn_shared = stage_shared_linear_act(
                        &self.device,
                        enc,
                        &self.scratch.attn_in,
                        &self.scratch.shared_act_f16,
                        &self.scratch.shared_act_row_sums,
                        prefix_len,
                        hidden,
                        mtp_mod.attn.indexer.is_some(),
                    )?;
                    encode_gpu_linear_shared(
                        enc,
                        LinearParams::f32_out(prefix_len, qkv_dim, hidden),
                        &self.scratch.attn_in,
                        &attn_shared,
                        mtp_mod.attn.qkv.fused_weight()?,
                        &self.scratch.mqa_qkv,
                        lin_scratch,
                    )?;
                    let layout = mtp_mod.kv_pool.layout();
                    encode_cache_write_v_paged_strided(
                        enc,
                        layout,
                        0,
                        &self.scratch.mqa_qkv,
                        0,
                        qkv_dim,
                        q_dim + hd,
                        mtp_mod.kv_pool.buffer(),
                        &ms.page_table_buf,
                        prefix_len,
                        base_pos,
                    )?;
                    if prefix_len == 1 {
                        encode_rope_k_paged(
                            enc,
                            layout,
                            0,
                            &self.scratch.mqa_qkv,
                            q_dim * size_of::<f32>(),
                            mtp_mod.kv_pool.buffer(),
                            &ms.page_table_buf,
                            1,
                            base_pos,
                            0,
                            0,
                            1.0,
                        )?;
                    } else {
                        let k_shifted = self.scratch.mqa_qkv.byte_slice(
                            q_dim * size_of::<f32>(),
                            prefix_len * qkv_dim * size_of::<f32>(),
                        )?;
                        encode_slice_cols_f32(
                            enc,
                            &k_shifted,
                            &self.scratch.mqa_k_slice,
                            prefix_len,
                            qkv_dim,
                            hd,
                        )?;
                        encode_rope_k_paged(
                            enc,
                            layout,
                            0,
                            &self.scratch.mqa_k_slice,
                            0,
                            mtp_mod.kv_pool.buffer(),
                            &ms.page_table_buf,
                            prefix_len,
                            base_pos,
                            0,
                            0,
                            1.0,
                        )?;
                    }
                    if let Some(idx) = &mtp_mod.attn.indexer {
                        let dsa_k_cache = ms.dsa_k_cache.as_ref().expect("mtp dsa_k_cache");
                        encode_linear_shared(
                            enc,
                            LinearParams::f32_out(prefix_len, tc.index_head_dim, hidden),
                            &self.scratch.attn_in,
                            &attn_shared,
                            idx.wk.as_linear_weight(),
                            &self.scratch.idx_k,
                            lin_scratch,
                        )?;
                        encode_dsa_tok_k_norm_store(
                            enc,
                            &self.scratch.idx_k,
                            &idx.k_norm_w,
                            &idx.k_norm_b,
                            dsa_k_cache,
                            prefix_len,
                            base_pos,
                            0,
                            tc.indexer_norm_eps,
                        )?;
                    }
                }

                // 2. Autoregressive `M = 1` draft steps `0..max_drafts` in the SAME CB!
                let mtp_topk_slice = self
                    .scratch
                    .all_topk_ids_buf
                    .byte_slice(mtp_topk_ord * topk_slice_bytes, topk_slice_bytes)?;
                let dummy_idx_buf = ms.dsa_k_cache.as_ref().unwrap_or(&self.scratch.idx_k);
                let mtp_shared_inter = mtp_mod.shared_w1.out_features();
                let last_h_view = self.scratch.final_hidden.f32_rows(0, 1, hidden)?;

                for step in 0..max_drafts {
                    let step_pos = anchor_pos + step;
                    {
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        if step == 0 {
                            match h_src_anchor {
                                MtpHiddenSource::Host(_) => {
                                    if run_prefix {
                                        encode_gdn_copy_f32_offsets(
                                            enc,
                                            &self.scratch.mtp_h,
                                            prefix_len * hidden * size_of::<f32>(),
                                            &self.scratch.mtp_h,
                                            0,
                                            hidden,
                                        )?;
                                    }
                                }
                                MtpHiddenSource::GpuRows { buf, row_offset } => {
                                    encode_gdn_copy_f32_offsets(
                                        enc,
                                        buf,
                                        row_offset * hidden * size_of::<f32>(),
                                        &self.scratch.mtp_h,
                                        0,
                                        hidden,
                                    )?;
                                }
                                MtpHiddenSource::GpuFinalHiddenRow0 => {
                                    encode_gdn_copy_f32_offsets(
                                        enc,
                                        &self.scratch.final_hidden,
                                        0,
                                        &self.scratch.mtp_h,
                                        0,
                                        hidden,
                                    )?;
                                }
                            }
                            encode_embed_gather(
                                enc,
                                1,
                                tc.vocab_size,
                                hidden,
                                self.embed_tokens.as_embed_weight()?,
                                &self.scratch.mtp_single_tok_buf,
                                &self.scratch.mtp_emb,
                            )?;
                        } else if use_q2_head {
                            encode_embed_gather_copy_hidden_r1(
                                enc,
                                tc.vocab_size,
                                hidden,
                                self.embed_tokens.as_embed_weight()?,
                                &self.scratch.mtp_draft_tokens_buf,
                                step - 1,
                                &self.scratch.mtp_emb,
                                &self.scratch.final_hidden,
                                0,
                                &self.scratch.mtp_h,
                                0,
                                None,
                            )?;
                        } else {
                            encode_embed_gather_copy_hidden_r1(
                                enc,
                                tc.vocab_size,
                                hidden,
                                self.embed_tokens.as_embed_weight()?,
                                &self.scratch.greedy_ids_buf,
                                0,
                                &self.scratch.mtp_emb,
                                &self.scratch.final_hidden,
                                0,
                                &self.scratch.mtp_h,
                                0,
                                Some((&self.scratch.mtp_draft_tokens_buf, step - 1)),
                            )?;
                        }

                        encode_rmsnorm(
                            enc,
                            &self.scratch.mtp_emb,
                            &mtp_mod.norm_e,
                            &self.scratch.mtp_emb,
                            hidden,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.mtp_h,
                            &mtp_mod.norm_h,
                            &self.scratch.mtp_h,
                            hidden,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        encode_concat2_f32(
                            enc,
                            1,
                            hidden,
                            &self.scratch.mtp_emb,
                            &self.scratch.mtp_h,
                            &self.scratch.mtp_cat,
                        )?;
                        encode_linear(
                            enc,
                            LinearParams::f32_out(1, hidden, 2 * hidden),
                            &self.scratch.mtp_cat,
                            mtp_mod.eagle_linear.as_linear_weight(),
                            &self.scratch.mtp_x,
                            lin_scratch,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.mtp_x,
                            &mtp_mod.input_layernorm,
                            &self.scratch.attn_in,
                            hidden,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.mtp_x,
                            &mtp_mod.shortcut_norm,
                            &self.scratch.shortcut_in,
                            hidden,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        encode_linear(
                            enc,
                            LinearParams::f32_out(1, tc.n_routed_experts, hidden),
                            &self.scratch.shortcut_in,
                            mtp_mod.gate.as_linear_weight(),
                            &self.scratch.router_logits,
                            lin_scratch,
                        )?;
                        encode_linear(
                            enc,
                            LinearParams::f32_out(1, tc.moe_latent_size, hidden),
                            &self.scratch.shortcut_in,
                            mtp_mod.routed_expert_down_proj.as_linear_weight(),
                            &self.scratch.moe_latent,
                            lin_scratch,
                        )?;
                        encode_moe_route_remap_plan_e512_ws(
                            enc,
                            &self.scratch.router_logits,
                            Some(&mtp_mod.router_biases),
                            &mtp_mod.moe_runtime.expert_to_slot_buf,
                            router_abort_buf,
                            &mtp_topk_slice,
                            &self.scratch.moe_ws,
                            1,
                            mtp_mod.moe_runtime.bank.num_experts,
                            tc.num_experts_per_tok,
                            MoeScoringKind::Sigmoid,
                            tc.norm_topk_prob,
                            tc.routed_scaling_factor,
                            w1_tiles_r1,
                            w2_tiles_r1,
                            (step + 1) as u32,
                        )?;
                        dispatch_moe_single_planned_combine(
                            enc,
                            &mtp_mod.moe_runtime,
                            &self.scratch.moe_latent,
                            &self.scratch.moe_ws,
                            &self.scratch.moe_mix,
                            1,
                            mtp_mod.moe_runtime.slot_count(),
                            tc.num_experts_per_tok,
                            tc.moe_latent_size,
                            tc.moe_intermediate_size,
                            activation,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.moe_mix,
                            &mtp_mod.routed_expert_norm,
                            &self.scratch.moe_mix,
                            tc.moe_latent_size,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        encode_linear(
                            enc,
                            LinearParams::f32_out(1, hidden, tc.moe_latent_size),
                            &self.scratch.moe_mix,
                            mtp_mod.routed_expert_up_proj.as_linear_weight(),
                            &self.scratch.routed_out,
                            lin_scratch,
                        )?;
                    }

                    execute_full_mqa_dsa_attention_with_encoder(
                        &self.device,
                        &mut active_enc,
                        use_plain,
                        &mtp_mod.kv_pool,
                        0,
                        &tc,
                        &mtp_mod.attn,
                        &self.scratch.attn_in,
                        &SharedLinearAct::F32Only,
                        &ms.page_table_buf,
                        dummy_idx_buf,
                        &self.scratch.mqa_qkv,
                        &self.scratch.mqa_k_slice,
                        self.scratch.split_gguf.as_ref().map(|s| &s.mqa_v_contig),
                        &self.scratch.mqa_out,
                        &self.scratch.idx_q_normed,
                        &self.scratch.idx_q,
                        &self.scratch.idx_k,
                        &self.scratch.idx_w,
                        &self.scratch.idx_scores,
                        &self.scratch.idx_topk_indices,
                        &self.scratch.idx_key_counts,
                        &self.scratch.attn_out,
                        lin_scratch,
                        1,
                        step_pos,
                        self.options.dsa_micro_batch_rows,
                        abort_flag,
                    )?;

                    {
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        encode_add_f32(
                            enc,
                            &self.scratch.mtp_x,
                            &self.scratch.attn_out,
                            &self.scratch.mtp_x,
                            hidden,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.mtp_x,
                            &mtp_mod.post_attention_layernorm,
                            &self.scratch.ffn_in,
                            hidden,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        encode_linear(
                            enc,
                            LinearParams::f32_out(1, mtp_shared_inter, hidden),
                            &self.scratch.ffn_in,
                            mtp_mod.shared_w1.as_linear_weight(),
                            &self.scratch.ffn_hidden,
                            lin_scratch,
                        )?;
                        encode_clamped_squared_relu_f32(
                            enc,
                            &self.scratch.ffn_hidden,
                            mtp_shared_inter,
                            tc.activation_tanh_clamp_scale,
                        )?;
                        encode_linear(
                            enc,
                            LinearParams::f32_out(1, hidden, mtp_shared_inter),
                            &self.scratch.ffn_hidden,
                            mtp_mod.shared_w2.as_linear_weight(),
                            &self.scratch.ffn_out,
                            lin_scratch,
                        )?;
                        encode_add_f32(
                            enc,
                            &self.scratch.mtp_x,
                            &self.scratch.ffn_out,
                            &self.scratch.mtp_x,
                            hidden,
                        )?;
                        encode_add_f32(
                            enc,
                            &self.scratch.mtp_x,
                            &self.scratch.routed_out,
                            &self.scratch.mtp_x,
                            hidden,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &self.scratch.mtp_x,
                            &mtp_mod.out_norm,
                            &self.scratch.final_hidden,
                            hidden,
                            1,
                            tc.rms_norm_eps,
                        )?;
                        if use_q2_head {
                            let q2_head = self.q2_draft_lm_head.as_ref().expect("checked");
                            let GpuLinearWeight::Affine {
                                bits: QuantBits::Q8,
                                packed,
                                scales,
                                biases,
                                ..
                            } = &self.lm_head
                            else {
                                unreachable!();
                            };
                            encode_q2_q8_draft_argmax_r1(
                                enc,
                                q2_head,
                                &self.scratch.final_hidden,
                                packed,
                                scales,
                                biases,
                                &self.scratch.mtp_draft_tokens_buf,
                                step,
                            )?;
                        } else {
                            encode_linear(
                                enc,
                                LinearParams::f32_out(1, tc.vocab_size, hidden),
                                &last_h_view,
                                self.lm_head.as_linear_weight(),
                                &self.scratch.logits_buf,
                                lin_scratch,
                            )?;
                            encode_argmax_rows_into(enc, &self.scratch, tc.vocab_size, 1)?;
                        }
                    }
                }
                Ok(())
            })();

            let flush_res = flush_active_encoder(&mut active_enc);
            enc_res?;
            flush_res?;

            // Prefix (if any) ran before any MoE step and is unconditionally committed now.
            if run_prefix {
                session.mtp.as_mut().expect("mtp").committed_pos = anchor_pos;
            }

            let abort_tag = if is_streamed {
                read_u32_buf(&self.scratch.abort_layer_buf, 1)?[0]
            } else {
                0u32
            };
            if abort_tag == 0 {
                session.mtp.as_mut().expect("mtp").committed_pos = anchor_pos + 1;
                let drafts = if use_q2_head {
                    read_u32_buf(&self.scratch.mtp_draft_tokens_buf, max_drafts)?
                } else if max_drafts == 1 {
                    read_u32_buf(&self.scratch.greedy_ids_buf, 1)?
                } else {
                    let mut out = read_u32_buf(&self.scratch.mtp_draft_tokens_buf, max_drafts - 1)?;
                    let last = read_u32_buf(&self.scratch.greedy_ids_buf, 1)?[0];
                    out.push(last);
                    out
                };
                return Ok(MistralLarge5MtpDraftOut {
                    draft_tokens: drafts,
                });
            }

            // Rare streamed MTP miss: load missing experts from `mtp_topk_slice` and retry.
            self.mtp_aborts = self.mtp_aborts.saturating_add(1);
            let mtp_topk_slice = self
                .scratch
                .all_topk_ids_buf
                .byte_slice(mtp_topk_ord * topk_slice_bytes, topk_slice_bytes)?;
            read_u32_into_scratch(
                &mtp_topk_slice,
                tc.num_experts_per_tok,
                &mut self.scratch.topk_ids_scratch,
            );
            {
                let mtp_mod = self.mtp_module.as_mut().expect("mtp loaded");
                mtp_mod.moe_runtime.cache.release_all_pins();
                mtp_mod.moe_runtime.epoch = mtp_mod.moe_runtime.epoch.saturating_add(1);
                let waves = mtp_mod.moe_runtime.cache.plan_step_waves_with_phase(
                    &self.scratch.topk_ids_scratch,
                    1,
                    tc.num_experts_per_tok,
                    mtp_mod.moe_runtime.epoch,
                    StepPhase::DecodeOrVerify,
                )?;
                if let Some(last) = waves.last() {
                    mtp_mod.moe_runtime.epoch = last.wave_epoch;
                }
                for wave in &waves {
                    if !wave.loads.is_empty() {
                        let pool = mtp_mod.moe_runtime.backing.slot_pool_mut()?;
                        self.io_transport.stream_bank_wave_into_pool_cached(
                            &self.weights,
                            &mtp_mod.moe_runtime.bank,
                            &wave.loads,
                            pool,
                            Some(&mut mtp_mod.moe_runtime.validated_scales),
                        )?;
                    }
                    mtp_mod
                        .moe_runtime
                        .cache
                        .advance_completed_epoch(wave.wave_epoch);
                }
                mtp_mod.moe_runtime.sync_expert_to_slot_buf()?;
                maybe_register_moe_pool_residency(&self.device, &mut mtp_mod.moe_runtime);
            }
            if retry == 2 {
                break;
            }
        }

        // Multi-miss fallback: run step 0 + recursive drafts via standard per-step MTP.
        let first_draft = self
            .run_mtp_batch_from_src(session, &[anchor_tok], h_src_anchor, anchor_pos, true)?
            .expect("greedy draft token");
        session.mtp.as_mut().expect("mtp").committed_pos = anchor_pos + 1;
        self.finish_mtp_recursive_drafts(session, first_draft, max_drafts)
    }

    /// KV-only MTP prefix fast path for dead prefix rows `0 .. prefix_len`:
    /// encodes ONLY `embed_gather -> norm_e/norm_h -> concat2 -> eagle_linear ->
    /// input_layernorm -> qkv_proj -> paged KV write + indexer.wk + dsa_tok_k_norm_store`,
    /// skipping 100% of MoE routing, routed experts, MQA, `o_proj`, shared experts,
    /// `mtp.norm`, and `lm_head`.
    fn run_mtp_kv_only_prefix(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        h_src: MtpHiddenSource<'_>,
        base_pos: usize,
    ) -> Result<(), MistralLarge5ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let tc = self.config.text_config.clone();
        let n_tok = tokens.len();
        let hidden = tc.hidden_size;
        let qkv_dim = tc.full_attn_qkv_dim();
        let q_dim = tc.full_attn_q_dim();
        let hd = tc.head_dim;
        let lin_scratch = LinearScratch::new().with_activation(Some(&self.scratch.linear_act));

        let trunk_all_promoted = self.all_moe_layers_promoted();
        let mtp_mod = self.mtp_module.as_mut().expect("mtp loaded");
        let ms = session.mtp.as_mut().expect("session mtp enabled");

        let needed_pages = (base_pos + n_tok).div_ceil(session.page_size);
        while ms.kv_pages.len() < needed_pages {
            ms.kv_pages.push(Arc::new(mtp_mod.kv_pool.allocate()?));
        }
        sync_page_table_buf(&mut ms.page_table_buf, &ms.kv_pages)?;

        if mtp_mod.attn.indexer.is_some() {
            ensure_mtp_dsa_k_capacity(
                &self.device,
                &mut ms.dsa_k_cache,
                &mut ms.dsa_k_capacity_tokens,
                base_pos,
                base_pos + n_tok,
                session.max_context,
                tc.index_head_dim,
                session.page_size,
            )?;
        }

        let tok_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = self.device.buffer_from_bytes(&tok_bytes)?;
        if let MtpHiddenSource::Host(h_in) = h_src {
            self.scratch
                .mtp_h
                .write_range(0, &f32_slice_to_bytes(h_in))?;
        }
        let use_plain = !mtp_mod.moe_runtime.promoted_full || !trunk_all_promoted;
        let enc = if use_plain {
            self.device.encode_plain()?
        } else {
            self.device.encode()?
        };
        match h_src {
            MtpHiddenSource::Host(_) => {}
            MtpHiddenSource::GpuRows { buf, row_offset } => {
                encode_gdn_copy_f32_offsets(
                    &enc,
                    buf,
                    row_offset * hidden * size_of::<f32>(),
                    &self.scratch.mtp_h,
                    0,
                    n_tok * hidden,
                )?;
            }
            MtpHiddenSource::GpuFinalHiddenRow0 => {
                encode_gdn_copy_f32_offsets(
                    &enc,
                    &self.scratch.final_hidden,
                    0,
                    &self.scratch.mtp_h,
                    0,
                    n_tok * hidden,
                )?;
            }
        }
        encode_embed_gather(
            &enc,
            n_tok,
            tc.vocab_size,
            hidden,
            self.embed_tokens.as_embed_weight()?,
            &tok_buf,
            &self.scratch.mtp_emb,
        )?;
        encode_rmsnorm(
            &enc,
            &self.scratch.mtp_emb,
            &mtp_mod.norm_e,
            &self.scratch.mtp_emb,
            hidden,
            n_tok,
            tc.rms_norm_eps,
        )?;
        encode_rmsnorm(
            &enc,
            &self.scratch.mtp_h,
            &mtp_mod.norm_h,
            &self.scratch.mtp_h,
            hidden,
            n_tok,
            tc.rms_norm_eps,
        )?;
        encode_concat2_f32(
            &enc,
            n_tok,
            hidden,
            &self.scratch.mtp_emb,
            &self.scratch.mtp_h,
            &self.scratch.mtp_cat,
        )?;
        encode_linear(
            &enc,
            LinearParams::f32_out(n_tok, hidden, 2 * hidden),
            &self.scratch.mtp_cat,
            mtp_mod.eagle_linear.as_linear_weight(),
            &self.scratch.mtp_x,
            lin_scratch,
        )?;
        encode_rmsnorm(
            &enc,
            &self.scratch.mtp_x,
            &mtp_mod.input_layernorm,
            &self.scratch.attn_in,
            hidden,
            n_tok,
            tc.rms_norm_eps,
        )?;
        let attn_shared = stage_shared_linear_act(
            &self.device,
            &enc,
            &self.scratch.attn_in,
            &self.scratch.shared_act_f16,
            &self.scratch.shared_act_row_sums,
            n_tok,
            hidden,
            mtp_mod.attn.indexer.is_some(),
        )?;
        encode_gpu_linear_shared(
            &enc,
            LinearParams::f32_out(n_tok, qkv_dim, hidden),
            &self.scratch.attn_in,
            &attn_shared,
            mtp_mod.attn.qkv.fused_weight()?,
            &self.scratch.mqa_qkv,
            lin_scratch,
        )?;
        let layout = mtp_mod.kv_pool.layout();
        encode_cache_write_v_paged_strided(
            &enc,
            layout,
            0,
            &self.scratch.mqa_qkv,
            0,
            qkv_dim,
            q_dim + hd,
            mtp_mod.kv_pool.buffer(),
            &ms.page_table_buf,
            n_tok,
            base_pos,
        )?;
        if n_tok == 1 {
            encode_rope_k_paged(
                &enc,
                layout,
                0,
                &self.scratch.mqa_qkv,
                q_dim * size_of::<f32>(),
                mtp_mod.kv_pool.buffer(),
                &ms.page_table_buf,
                1,
                base_pos,
                0,
                0,
                1.0,
            )?;
        } else {
            let k_shifted = self
                .scratch
                .mqa_qkv
                .byte_slice(q_dim * size_of::<f32>(), n_tok * qkv_dim * size_of::<f32>())?;
            encode_slice_cols_f32(
                &enc,
                &k_shifted,
                &self.scratch.mqa_k_slice,
                n_tok,
                qkv_dim,
                hd,
            )?;
            encode_rope_k_paged(
                &enc,
                layout,
                0,
                &self.scratch.mqa_k_slice,
                0,
                mtp_mod.kv_pool.buffer(),
                &ms.page_table_buf,
                n_tok,
                base_pos,
                0,
                0,
                1.0,
            )?;
        }
        if let Some(idx) = &mtp_mod.attn.indexer {
            let dsa_k_cache = ms.dsa_k_cache.as_ref().expect("mtp dsa_k_cache allocated");
            encode_linear_shared(
                &enc,
                LinearParams::f32_out(n_tok, tc.index_head_dim, hidden),
                &self.scratch.attn_in,
                &attn_shared,
                idx.wk.as_linear_weight(),
                &self.scratch.idx_k,
                lin_scratch,
            )?;
            encode_dsa_tok_k_norm_store(
                &enc,
                &self.scratch.idx_k,
                &idx.k_norm_w,
                &idx.k_norm_b,
                dsa_k_cache,
                n_tok,
                base_pos,
                0,
                tc.indexer_norm_eps,
            )?;
        }
        enc.finish()?;
        Ok(())
    }

    fn run_mtp_batch_from_src(
        &mut self,
        session: &mut MistralLarge5SessionState,
        tokens: &[u32],
        h_src: MtpHiddenSource<'_>,
        base_pos: usize,
        emit_greedy: bool,
    ) -> Result<Option<u32>, MistralLarge5ModelError> {
        let tc = self.config.text_config.clone();
        let n_tok = tokens.len();
        let hidden = tc.hidden_size;
        let lin_scratch = LinearScratch::new().with_activation(Some(&self.scratch.linear_act));
        let step_phase = if n_tok == 1 {
            StepPhase::DecodeOrVerify
        } else {
            StepPhase::FinalPrefillChunk
        };

        let trunk_all_promoted = self.all_moe_layers_promoted();
        let mtp_mod = self.mtp_module.as_mut().expect("mtp loaded");
        let ms = session.mtp.as_mut().expect("session mtp enabled");

        let needed_pages = (base_pos + n_tok).div_ceil(session.page_size);
        while ms.kv_pages.len() < needed_pages {
            ms.kv_pages.push(Arc::new(mtp_mod.kv_pool.allocate()?));
        }
        sync_page_table_buf(&mut ms.page_table_buf, &ms.kv_pages)?;

        if mtp_mod.attn.indexer.is_some() {
            ensure_mtp_dsa_k_capacity(
                &self.device,
                &mut ms.dsa_k_cache,
                &mut ms.dsa_k_capacity_tokens,
                base_pos,
                base_pos + n_tok,
                session.max_context,
                tc.index_head_dim,
                session.page_size,
            )?;
        }

        // 1. Embed `tokens` and concat `[rms_norm(emb, norm_e), rms_norm(h_in, norm_h)]` -> `eagle_linear` -> `x`
        // Keep the entire MTP step inside ONE coalesced Metal command buffer whenever MoE is FullResident MXFP4!
        let tok_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = self.device.buffer_from_bytes(&tok_bytes)?;
        if let MtpHiddenSource::Host(h_in) = h_src {
            self.scratch
                .mtp_h
                .write_range(0, &f32_slice_to_bytes(h_in))?;
        }
        let use_plain = !mtp_mod.moe_runtime.promoted_full || !trunk_all_promoted;
        let mut active_enc: Option<Encoder<'_>> = None;
        {
            let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
            match h_src {
                MtpHiddenSource::Host(_) => {}
                MtpHiddenSource::GpuRows { buf, row_offset } => {
                    encode_gdn_copy_f32_offsets(
                        enc,
                        buf,
                        row_offset * hidden * size_of::<f32>(),
                        &self.scratch.mtp_h,
                        0,
                        n_tok * hidden,
                    )?;
                }
                MtpHiddenSource::GpuFinalHiddenRow0 => {
                    encode_gdn_copy_f32_offsets(
                        enc,
                        &self.scratch.final_hidden,
                        0,
                        &self.scratch.mtp_h,
                        0,
                        n_tok * hidden,
                    )?;
                }
            }
            encode_embed_gather(
                enc,
                n_tok,
                tc.vocab_size,
                hidden,
                self.embed_tokens.as_embed_weight()?,
                &tok_buf,
                &self.scratch.mtp_emb,
            )?;
            encode_rmsnorm(
                enc,
                &self.scratch.mtp_emb,
                &mtp_mod.norm_e,
                &self.scratch.mtp_emb,
                hidden,
                n_tok,
                tc.rms_norm_eps,
            )?;
            encode_rmsnorm(
                enc,
                &self.scratch.mtp_h,
                &mtp_mod.norm_h,
                &self.scratch.mtp_h,
                hidden,
                n_tok,
                tc.rms_norm_eps,
            )?;
            encode_concat2_f32(
                enc,
                n_tok,
                hidden,
                &self.scratch.mtp_emb,
                &self.scratch.mtp_h,
                &self.scratch.mtp_cat,
            )?;
            encode_linear(
                enc,
                LinearParams::f32_out(n_tok, hidden, 2 * hidden),
                &self.scratch.mtp_cat,
                mtp_mod.eagle_linear.as_linear_weight(),
                &self.scratch.mtp_x,
                lin_scratch,
            )?;
            // 2. input_layernorm(x) and shortcut_norm(x)
            encode_rmsnorm(
                enc,
                &self.scratch.mtp_x,
                &mtp_mod.input_layernorm,
                &self.scratch.attn_in,
                hidden,
                n_tok,
                tc.rms_norm_eps,
            )?;
            encode_rmsnorm(
                enc,
                &self.scratch.mtp_x,
                &mtp_mod.shortcut_norm,
                &self.scratch.shortcut_in,
                hidden,
                n_tok,
                tc.rms_norm_eps,
            )?;
            encode_linear(
                enc,
                LinearParams::f32_out(n_tok, tc.n_routed_experts, hidden),
                &self.scratch.shortcut_in,
                mtp_mod.gate.as_linear_weight(),
                &self.scratch.router_logits,
                lin_scratch,
            )?;
            encode_linear(
                enc,
                LinearParams::f32_out(n_tok, tc.moe_latent_size, hidden),
                &self.scratch.shortcut_in,
                mtp_mod.routed_expert_down_proj.as_linear_weight(),
                &self.scratch.moe_latent,
                lin_scratch,
            )?;
            encode_moe_route_topk(
                enc,
                &self.scratch.router_logits,
                Some(&mtp_mod.router_biases),
                &self.scratch.moe_ws.topk_ids,
                &self.scratch.moe_ws.topk_weights,
                n_tok,
                tc.n_routed_experts,
                tc.num_experts_per_tok,
                MoeScoringKind::Sigmoid,
                tc.routed_scaling_factor,
                tc.norm_topk_prob,
            )?;
            // 3. Routed MoE (stays in same encoder when FullResident MXFP4!)
            if is_gpu_single_moe_format(mtp_mod.moe_runtime.bank.format)
                && mtp_mod.moe_runtime.promoted_full
            {
                encode_moe_single_full_resident_into(
                    &self.device,
                    enc,
                    &mtp_mod.moe_runtime,
                    &self.scratch.moe_latent,
                    &self.scratch.moe_mix,
                    &self.scratch.moe_ws,
                    self.scratch.moe_tensor_scratch.as_ref(),
                    n_tok,
                    tc.num_experts_per_tok,
                    tc.activation_tanh_clamp_scale,
                )?;
            } else {
                flush_active_encoder(&mut active_enc)?;
                let _ = execute_moe_routed_experts(
                    &self.device,
                    &self.weights,
                    &mut self.io_transport,
                    &mut mtp_mod.moe_runtime,
                    &self.scratch.moe_latent,
                    &self.scratch.moe_mix,
                    &self.scratch.moe_ws,
                    self.scratch.moe_tensor_scratch.as_ref(),
                    &mut self.scratch.wave_slot_ids_pair[0],
                    &self.scratch.wave_expert_y,
                    &self.scratch.identity_assign_to_grouped,
                    &mut self.scratch.topk_ids_scratch,
                    n_tok,
                    tc.moe_latent_size,
                    tc.moe_intermediate_size,
                    tc.num_experts_per_tok,
                    tc.activation_tanh_clamp_scale,
                    step_phase,
                )?;
            }
            let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
            encode_rmsnorm(
                enc,
                &self.scratch.moe_mix,
                &mtp_mod.routed_expert_norm,
                &self.scratch.moe_mix,
                tc.moe_latent_size,
                n_tok,
                tc.rms_norm_eps,
            )?;
            encode_linear(
                enc,
                LinearParams::f32_out(n_tok, hidden, tc.moe_latent_size),
                &self.scratch.moe_mix,
                mtp_mod.routed_expert_up_proj.as_linear_weight(),
                &self.scratch.routed_out,
                lin_scratch,
            )?;
        }

        // 4. MTP Sparse-MQA + optional DSA (coalesced into `active_enc`)
        let dummy_idx_buf = ms.dsa_k_cache.as_ref().unwrap_or(&self.scratch.idx_k);
        execute_full_mqa_dsa_attention_with_encoder(
            &self.device,
            &mut active_enc,
            use_plain,
            &mtp_mod.kv_pool,
            0,
            &tc,
            &mtp_mod.attn,
            &self.scratch.attn_in,
            &SharedLinearAct::F32Only,
            &ms.page_table_buf,
            dummy_idx_buf,
            &self.scratch.mqa_qkv,
            &self.scratch.mqa_k_slice,
            self.scratch.split_gguf.as_ref().map(|s| &s.mqa_v_contig),
            &self.scratch.mqa_out,
            &self.scratch.idx_q_normed,
            &self.scratch.idx_q,
            &self.scratch.idx_k,
            &self.scratch.idx_w,
            &self.scratch.idx_scores,
            &self.scratch.idx_topk_indices,
            &self.scratch.idx_key_counts,
            &self.scratch.attn_out,
            lin_scratch,
            n_tok,
            base_pos,
            self.options.dsa_micro_batch_rows,
            None,
        )?;

        // 5. x += attn_out -> post_attention_layernorm -> shared_w1 -> GPU ClampedSquaredRelu -> shared_w2 -> x += shared + routed -> mtp.norm -> lm_head + GPU argmax
        let last_h_view = self.scratch.final_hidden.f32_rows(n_tok - 1, 1, hidden)?;
        {
            let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
            encode_add_f32(
                enc,
                &self.scratch.mtp_x,
                &self.scratch.attn_out,
                &self.scratch.mtp_x,
                n_tok * hidden,
            )?;
            encode_rmsnorm(
                enc,
                &self.scratch.mtp_x,
                &mtp_mod.post_attention_layernorm,
                &self.scratch.ffn_in,
                hidden,
                n_tok,
                tc.rms_norm_eps,
            )?;
            let mtp_shared_inter = mtp_mod.shared_w1.out_features();
            encode_linear(
                enc,
                LinearParams::f32_out(n_tok, mtp_shared_inter, hidden),
                &self.scratch.ffn_in,
                mtp_mod.shared_w1.as_linear_weight(),
                &self.scratch.ffn_hidden,
                lin_scratch,
            )?;
            encode_clamped_squared_relu_f32(
                enc,
                &self.scratch.ffn_hidden,
                n_tok * mtp_shared_inter,
                tc.activation_tanh_clamp_scale,
            )?;
            encode_linear(
                enc,
                LinearParams::f32_out(n_tok, hidden, mtp_shared_inter),
                &self.scratch.ffn_hidden,
                mtp_mod.shared_w2.as_linear_weight(),
                &self.scratch.ffn_out,
                lin_scratch,
            )?;
            encode_add_f32(
                enc,
                &self.scratch.mtp_x,
                &self.scratch.ffn_out,
                &self.scratch.mtp_x,
                n_tok * hidden,
            )?;
            encode_add_f32(
                enc,
                &self.scratch.mtp_x,
                &self.scratch.routed_out,
                &self.scratch.mtp_x,
                n_tok * hidden,
            )?;
            encode_rmsnorm(
                enc,
                &self.scratch.mtp_x,
                &mtp_mod.out_norm,
                &self.scratch.final_hidden,
                hidden,
                n_tok,
                tc.rms_norm_eps,
            )?;
            if emit_greedy {
                encode_linear(
                    enc,
                    LinearParams::f32_out(1, tc.vocab_size, hidden),
                    &last_h_view,
                    self.lm_head.as_linear_weight(),
                    &self.scratch.logits_buf,
                    lin_scratch,
                )?;
                encode_argmax_rows_into(enc, &self.scratch, tc.vocab_size, 1)?;
            }
        }
        flush_active_encoder(&mut active_enc)?;

        let greedy = if emit_greedy {
            let ids = read_u32_buf(&self.scratch.greedy_ids_buf, 1)?;
            Some(ids[0])
        } else {
            None
        };

        Ok(greedy)
    }

    /// Verify `[anchor_token, draft_1, ..., draft_k]` greedily against the target trunk with
    /// **`O(1)` zero-replay GPU rollback** on partial rejection (via T1's `gdp_conv1d_silu_f32`
    /// & `gdp_step_f32` transactional snapshots + deferred `encode_gdp_commit_state`, plus
    /// `KvPagePool` tail-page truncation — never copying immutable prefix pages or replaying
    /// 40 layers!).
    pub fn verify_mtp(
        &mut self,
        session: &mut MistralLarge5SessionState,
        verify_tokens: &[u32],
    ) -> Result<MistralLarge5MtpVerifyOut, MistralLarge5ModelError> {
        self.verify_mtp_with_keep_hook(session, verify_tokens, |emitted| emitted.len())
    }

    /// Like [`Self::verify_mtp`], invoking `keep_hook(&raw_emitted)` to optionally truncate
    /// the committed prefix (clamped to `1..=raw_emitted.len()`) before deferred GDP/KV
    /// rollback and GPU-resident MTP pending-pair recording (e.g., to enforce
    /// `ThinkingBudgetState` closure or `max_tokens` boundaries cleanly without leaking
    /// unemitted tokens into session state).
    pub fn verify_mtp_with_keep_hook<F>(
        &mut self,
        session: &mut MistralLarge5SessionState,
        verify_tokens: &[u32],
        mut keep_hook: F,
    ) -> Result<MistralLarge5MtpVerifyOut, MistralLarge5ModelError>
    where
        F: FnMut(&[u32]) -> usize,
    {
        if verify_tokens.len() < 2 {
            return Err(MistralLarge5ModelError::InvalidInput(
                "verify_mtp requires at least [anchor, draft_1]".to_string(),
            ));
        }
        if verify_tokens.len() > self.scratch.max_batch {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "verify_mtp window ({}) exceeds max_batch_tokens ({})",
                verify_tokens.len(),
                self.scratch.max_batch
            )));
        }
        if session.position + verify_tokens.len() > session.max_context {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "sequence length {} exceeds max_context {}",
                session.position + verify_tokens.len(),
                session.max_context
            )));
        }

        let tc = self.config.text_config.clone();
        let hidden = tc.hidden_size;
        let p0 = session.position;

        // When MTP pending buffers are clean (100% of steady-state speculative decode rounds
        // after `propose_mtp`), keep verify hidden states 100% GPU-resident via an on-GPU copy
        // into `ms.pending_h_gpu` (`need_all_hiddens = false`, zero 48 KiB GPU->CPU->GPU bounce).
        let gpu_mtp_dst: Option<Buffer> = session.mtp.as_ref().and_then(|ms| {
            if ms.pending_tokens.is_empty()
                && ms.pending_hiddens.is_empty()
                && ms.last_target_h.is_none()
                && !ms.last_target_h_on_gpu
                && ms.pending_h_gpu_len == 0
                && verify_tokens.len() <= MTP_PENDING_H_GPU_CAP_ROWS
            {
                Some(ms.pending_h_gpu.clone())
            } else {
                None
            }
        });
        let need_host_hiddens = session.mtp.is_some() && gpu_mtp_dst.is_none();

        let use_tree_gdp = verify_tokens.len() <= MAX_GDP_TREE_NODES;
        let tree_parents = self.scratch.linear_tree_parents;
        let gdp_mode = if use_tree_gdp {
            GdpExecMode::TreeNonDestructive(&tree_parents[..verify_tokens.len()])
        } else {
            GdpExecMode::RecordSequentialSnaps
        };

        // Run ONE single 40-layer pass recording per-token GDP snapshots with GPU greedy argmax
        // (`verify_tokens.len() * 4` bytes host readback). For `<= MAX_GDP_TREE_NODES` (all
        // steady-state MTP verify rounds `m_i in 2..=4`), uses single-launch linear-chain
        // `encode_gdp_step_tree` (`parents = [-1, 0, 1, ...]`), reading/writing GDP state once!
        let out = self.forward_chunk_internal(
            session,
            verify_tokens,
            0,
            LogitMode::GreedyAllRows,
            &[],
            None,
            None,
            need_host_hiddens,
            gdp_mode,
            gpu_mtp_dst.as_ref(),
        )?;

        let greedy_ids = out.greedy_tokens;

        let raw_accepted = greedy_ids
            .iter()
            .zip(verify_tokens[1..].iter())
            .take_while(|(a, b)| a == b)
            .count();
        let raw_keep = raw_accepted + 1;
        let keep = keep_hook(&greedy_ids[..raw_keep]).clamp(1, raw_keep);
        let accepted_drafts = keep - 1;
        let emitted_tokens = greedy_ids[..keep].to_vec();

        if use_tree_gdp {
            // `TreeNonDestructive` leaves live `gdp_states` at `p0`, so always defer
            // committing `conv_snaps[keep]` and `state_snaps[keep - 1]` onto the start
            // of the next trunk CB (zero extra sync CB!).
            if !session.gdp_states.is_empty() {
                session.pending_gdp_rollback = Some(PendingGdpCommit {
                    conv_snap_idx: keep,
                    state_snap_idx: keep - 1,
                });
            }
        } else if keep < verify_tokens.len() && !session.gdp_states.is_empty() {
            session.pending_gdp_rollback = Some(PendingGdpCommit {
                conv_snap_idx: keep,
                state_snap_idx: keep,
            });
        }

        if keep < verify_tokens.len() {
            // Truncate position & release ONLY newly allocated pages past `p0 + keep`
            // (rejected slots in `dsa_k_caches` and the tail KV page are ignored and overwritten).
            let kept_pos = p0 + keep;
            session
                .kv_pages
                .truncate(kept_pos.div_ceil(session.page_size));
            sync_page_table_buf(&mut session.page_table_buf, &session.kv_pages)?;
            session.position = kept_pos;
        }

        // Update MTP pending target `(token, hidden)` pairs cleanly for ONLY `verify_tokens[..keep]`.
        if gpu_mtp_dst.is_some() {
            if let Some(ms) = &mut session.mtp {
                // `verify_tokens[1..keep]` pair with `pending_h_gpu[0..keep - 1]`,
                // and `last_target_h` lives on GPU at `pending_h_gpu[keep - 1]`.
                ms.pending_tokens.extend_from_slice(&verify_tokens[1..keep]);
                ms.pending_h_gpu_len = keep - 1;
                ms.last_target_h_on_gpu = true;
            }
        } else if let (Some(ms), Some(all_h)) = (&mut session.mtp, &out.all_hiddens) {
            for (i, &tok) in verify_tokens[..keep].iter().enumerate() {
                if let Some(prev_h) = ms.last_target_h.take() {
                    ms.pending_tokens.push(tok);
                    ms.pending_hiddens.extend_from_slice(&prev_h);
                }
                ms.last_target_h = Some(all_h[i * hidden..(i + 1) * hidden].to_vec());
            }
        }

        Ok(MistralLarge5MtpVerifyOut {
            emitted_tokens,
            accepted_drafts,
        })
    }

    /// Batched `L in 2..=8` equal-depth native MTP draft proposal in **1 single command buffer**:
    /// coalesces any per-lane GPU-resident KV-only prefix updates + all `max_drafts` autoregressive
    /// `M = L` draft steps across `mtp.layers.0` + `Q2DraftLmHead` (`encode_q2_q8_draft_argmax_r8`
    /// -> register-clean `q2_matmul_tile_winners_g64_r2`/`_r8`), reading `mtp.layers.0` and `lm_head`
    /// once per draft step with zero intermediate CPU syncs or hidden-state host bounces.
    pub fn propose_mtp_batched_1cb(
        &mut self,
        lanes: &mut [(&mut MistralLarge5SessionState, u32)],
        max_drafts: usize,
    ) -> Result<Vec<MistralLarge5MtpDraftOut>, MistralLarge5ModelError> {
        let num_lanes = lanes.len();
        if !(2..=SHARED_SIBLING_MAX_ROWS).contains(&num_lanes) || max_drafts == 0 {
            let mut out = Vec::with_capacity(num_lanes);
            for (sess, anc) in lanes.iter_mut() {
                out.push(self.propose_mtp(sess, *anc, max_drafts)?);
            }
            return Ok(out);
        }

        for (sess, _) in lanes.iter_mut() {
            self.enable_session_mtp(sess)?;
        }

        let tc = self.config.text_config.clone();
        let hidden = tc.hidden_size;
        let max_batch = self.scratch.max_batch;
        let all_have_state = lanes.iter().all(|(sess, _)| {
            let ms = sess.mtp.as_ref().expect("session mtp enabled");
            !ms.pending_tokens.is_empty()
                || ms.last_target_h.is_some()
                || ms.last_target_h_on_gpu
                || ms.pending_h_gpu_len > 0
        });
        let can_batched_1cb = all_have_state && {
            let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
            is_gpu_single_moe_format(mtp_mod.moe_runtime.bank.format)
                && tc.n_routed_experts <= 512
                && tc.num_experts_per_tok <= 32
                && hidden.is_multiple_of(4)
                && max_drafts <= MAX_GDP_TREE_NODES
                && max_batch >= num_lanes
                && tc.head_dim == 256
                && matches!(
                    mtp_mod.kv_pool.layout().format,
                    KvFormat::Bf16 | KvFormat::Int8
                )
                && self
                    .device
                    .max_threads_per_threadgroup(MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL)
                    .is_some()
        };
        if !can_batched_1cb {
            let mut out = Vec::with_capacity(num_lanes);
            for (sess, anc) in lanes.iter_mut() {
                out.push(self.propose_mtp(sess, *anc, max_drafts)?);
            }
            return Ok(out);
        }

        enum LaneAnchorH {
            Gpu { buf: Buffer, row_offset: usize },
            Host(Vec<f32>),
        }
        struct LanePrefixCoalesce {
            tokens: Vec<u32>,
            h_gpu: Buffer,
            base_pos: usize,
        }

        let mut anchor_toks = vec![0u32; num_lanes];
        let mut base_positions = vec![0usize; num_lanes];
        let mut anchor_positions = vec![0usize; num_lanes];
        let mut coalesced_prefixes: Vec<Option<LanePrefixCoalesce>> =
            (0..num_lanes).map(|_| None).collect();
        let mut anchor_h_sources: Vec<Option<LaneAnchorH>> = (0..num_lanes).map(|_| None).collect();

        for (i, (sess, anc)) in lanes.iter_mut().enumerate() {
            let use_gpu_pending = {
                let ms = sess.mtp.as_ref().expect("session mtp enabled");
                ms.pending_hiddens.is_empty()
                    && (ms.last_target_h_on_gpu || ms.pending_h_gpu_len > 0)
            };
            if use_gpu_pending {
                let (pending_toks, h_gpu) = {
                    let ms = sess.mtp.as_mut().expect("session mtp enabled");
                    if ms.last_target_h_on_gpu {
                        ms.pending_tokens.push(*anc);
                        ms.pending_h_gpu_len += 1;
                        ms.last_target_h_on_gpu = false;
                    }
                    ms.pending_h_gpu_len = 0;
                    (
                        std::mem::take(&mut ms.pending_tokens),
                        ms.pending_h_gpu.clone(),
                    )
                };
                let prefix_len = pending_toks.len().saturating_sub(1);
                let mut base_pos = sess.mtp.as_ref().expect("mtp").committed_pos;
                if prefix_len > max_batch {
                    let mut cursor = 0usize;
                    while cursor + max_batch < prefix_len {
                        let n = max_batch;
                        self.run_mtp_kv_only_prefix(
                            sess,
                            &pending_toks[cursor..cursor + n],
                            MtpHiddenSource::GpuRows {
                                buf: &h_gpu,
                                row_offset: cursor,
                            },
                            base_pos,
                        )?;
                        base_pos += n;
                        sess.mtp.as_mut().expect("mtp").committed_pos = base_pos;
                        cursor += n;
                    }
                    let rem = prefix_len - cursor;
                    if rem > 0 {
                        self.run_mtp_kv_only_prefix(
                            sess,
                            &pending_toks[cursor..prefix_len],
                            MtpHiddenSource::GpuRows {
                                buf: &h_gpu,
                                row_offset: cursor,
                            },
                            base_pos,
                        )?;
                        base_pos += rem;
                        sess.mtp.as_mut().expect("mtp").committed_pos = base_pos;
                    }
                    base_positions[i] = base_pos;
                    anchor_positions[i] = base_pos;
                } else if prefix_len > 0 {
                    base_positions[i] = base_pos;
                    anchor_positions[i] = base_pos + prefix_len;
                    coalesced_prefixes[i] = Some(LanePrefixCoalesce {
                        tokens: pending_toks[..prefix_len].to_vec(),
                        h_gpu: h_gpu.clone(),
                        base_pos,
                    });
                } else {
                    base_positions[i] = base_pos;
                    anchor_positions[i] = base_pos;
                }
                anchor_toks[i] = pending_toks[prefix_len];
                anchor_h_sources[i] = Some(LaneAnchorH::Gpu {
                    buf: h_gpu,
                    row_offset: prefix_len,
                });
            } else {
                {
                    let ms = sess.mtp.as_mut().expect("session mtp enabled");
                    if let Some(prev_h) = ms.last_target_h.take() {
                        ms.pending_tokens.push(*anc);
                        ms.pending_hiddens.extend_from_slice(&prev_h);
                    }
                }
                let (pending_toks, pending_h) = {
                    let ms = sess.mtp.as_mut().expect("session mtp enabled");
                    (
                        std::mem::take(&mut ms.pending_tokens),
                        std::mem::take(&mut ms.pending_hiddens),
                    )
                };
                let prefix_len = pending_toks.len().saturating_sub(1);
                let mut cursor = 0usize;
                while cursor < prefix_len {
                    let n = (prefix_len - cursor).min(max_batch);
                    let base_pos = sess.mtp.as_ref().expect("mtp").committed_pos;
                    self.run_mtp_kv_only_prefix(
                        sess,
                        &pending_toks[cursor..cursor + n],
                        MtpHiddenSource::Host(&pending_h[cursor * hidden..(cursor + n) * hidden]),
                        base_pos,
                    )?;
                    sess.mtp.as_mut().expect("mtp").committed_pos = base_pos + n;
                    cursor += n;
                }
                let pos = sess.mtp.as_ref().expect("mtp").committed_pos;
                base_positions[i] = pos;
                anchor_positions[i] = pos;
                anchor_toks[i] = pending_toks[prefix_len];
                anchor_h_sources[i] = Some(LaneAnchorH::Host(
                    pending_h[prefix_len * hidden..(prefix_len + 1) * hidden].to_vec(),
                ));
            }
        }

        // If the sum of all lanes' coalesced GPU prefixes exceeds `max_batch`, flush trailing
        // prefixes separately so the combined `mtp_anchor_tok_buf` write fits in `max_batch`.
        let mut combined_prefix_len: usize = coalesced_prefixes
            .iter()
            .map(|p| p.as_ref().map_or(0, |c| c.tokens.len()))
            .sum();
        if combined_prefix_len > max_batch {
            for (i, pref_opt) in coalesced_prefixes.iter_mut().enumerate() {
                if let Some(pref) = pref_opt.take() {
                    let n = pref.tokens.len();
                    self.run_mtp_kv_only_prefix(
                        lanes[i].0,
                        &pref.tokens,
                        MtpHiddenSource::GpuRows {
                            buf: &pref.h_gpu,
                            row_offset: 0,
                        },
                        pref.base_pos,
                    )?;
                    let new_pos = pref.base_pos + n;
                    lanes[i].0.mtp.as_mut().expect("mtp").committed_pos = new_pos;
                    base_positions[i] = new_pos;
                    combined_prefix_len -= n;
                    if combined_prefix_len <= max_batch {
                        break;
                    }
                }
            }
        }

        // Pre-allocate MTP KV pages and DSA capacity for `base_pos .. anchor_pos + max_drafts` per lane.
        {
            let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
            for (i, (sess, _)) in lanes.iter_mut().enumerate() {
                let base_pos = base_positions[i];
                let max_end_pos = anchor_positions[i] + max_drafts;
                let ms = sess.mtp.as_mut().expect("session mtp enabled");
                let needed_pages = max_end_pos.div_ceil(sess.page_size);
                while ms.kv_pages.len() < needed_pages {
                    ms.kv_pages.push(Arc::new(mtp_mod.kv_pool.allocate()?));
                }
                sync_page_table_buf(&mut ms.page_table_buf, &ms.kv_pages)?;
                if mtp_mod.attn.indexer.is_some() {
                    ensure_mtp_dsa_k_capacity(
                        &self.device,
                        &mut ms.dsa_k_cache,
                        &mut ms.dsa_k_capacity_tokens,
                        base_pos,
                        max_end_pos,
                        sess.max_context,
                        tc.index_head_dim,
                        sess.page_size,
                    )?;
                }
            }
        }

        let u32b = size_of::<u32>();
        let f32b = size_of::<f32>();
        let mut prefix_tok_offsets = vec![0usize; num_lanes];
        if combined_prefix_len > 0 {
            let mut all_pref_toks = Vec::with_capacity(combined_prefix_len);
            for (i, pref_opt) in coalesced_prefixes.iter().enumerate() {
                prefix_tok_offsets[i] = all_pref_toks.len();
                if let Some(pref) = pref_opt {
                    all_pref_toks.extend_from_slice(&pref.tokens);
                }
            }
            write_u32_slice_zero_alloc(&mut self.scratch.mtp_anchor_tok_buf, &all_pref_toks)?;
        }
        write_u32_slice_zero_alloc(&mut self.scratch.mtp_single_tok_buf, &anchor_toks)?;

        // Stage any host-side anchor hidden states directly into `tap_buf[i * hidden]`.
        for (i, src_opt) in anchor_h_sources.iter().enumerate() {
            if let Some(LaneAnchorH::Host(h_host)) = src_opt {
                self.scratch
                    .tap_buf
                    .write_range(i * hidden * f32b, &f32_slice_to_bytes(h_host))?;
            }
        }

        let qkv_dim = tc.full_attn_qkv_dim();
        let q_dim = tc.full_attn_q_dim();
        let hd = tc.head_dim;
        let activation = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: tc.activation_tanh_clamp_scale,
        };
        let w1_tiles = moe_mxfp4_w1_tiles_per_expert(num_lanes, tc.moe_intermediate_size);
        let w2_tiles = moe_mxfp4_w2_combine_tiles_per_expert(tc.moe_latent_size);
        let mtp_topk_ord = tc.moe_layer_count();
        let topk_slice_bytes = self.scratch.all_topk_ids_stride_u32 * u32b;
        let use_q2_head = self.q2_draft_lm_head.as_ref().is_some_and(|q2| {
            q2.max_rows >= num_lanes
                && matches!(
                    self.lm_head,
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q8,
                        ..
                    }
                )
        });
        let non_q2_stride = num_lanes.next_multiple_of(4);

        for retry in 0..=2usize {
            let run_prefixes = retry == 0;
            let is_streamed = !self
                .mtp_module
                .as_ref()
                .expect("mtp loaded")
                .moe_runtime
                .promoted_full;
            if is_streamed {
                self.scratch
                    .abort_layer_buf
                    .write_range(0, &0u32.to_le_bytes())?;
            }
            let abort_flag = if is_streamed {
                Some(&self.scratch.abort_layer_buf)
            } else {
                None
            };
            let router_abort_buf = abort_flag.unwrap_or_else(|| self.device.zero_u32_buffer());
            let lin_scratch = LinearScratch::new().with_activation(Some(&self.scratch.linear_act));
            let use_plain = is_streamed || !self.all_moe_layers_promoted();
            let mut active_enc: Option<Encoder<'_>> = None;

            let enc_res: Result<(), MistralLarge5ModelError> = (|| {
                let mtp_mod = self.mtp_module.as_ref().expect("mtp loaded");
                let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                let layout = mtp_mod.kv_pool.layout();
                let scale = (hd as f32).sqrt().recip();

                // 1. On retry 0, coalesce any per-lane GPU-resident KV-only prefixes and copy
                // GPU-resident `anchor_h` into `tap_buf[0..num_lanes*hidden]` inside the SAME CB!
                if run_prefixes {
                    for (i, pref_opt) in coalesced_prefixes.iter().enumerate() {
                        if let Some(pref) = pref_opt {
                            let ms = lanes[i].0.mtp.as_ref().expect("session mtp enabled");
                            let plen = pref.tokens.len();
                            let tok_slice = self
                                .scratch
                                .mtp_anchor_tok_buf
                                .byte_slice(prefix_tok_offsets[i] * u32b, plen * u32b)?;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &pref.h_gpu,
                                0,
                                &self.scratch.mtp_h,
                                0,
                                plen * hidden,
                            )?;
                            encode_embed_gather(
                                enc,
                                plen,
                                tc.vocab_size,
                                hidden,
                                self.embed_tokens.as_embed_weight()?,
                                &tok_slice,
                                &self.scratch.mtp_emb,
                            )?;
                            encode_rmsnorm(
                                enc,
                                &self.scratch.mtp_emb,
                                &mtp_mod.norm_e,
                                &self.scratch.mtp_emb,
                                hidden,
                                plen,
                                tc.rms_norm_eps,
                            )?;
                            encode_rmsnorm(
                                enc,
                                &self.scratch.mtp_h,
                                &mtp_mod.norm_h,
                                &self.scratch.mtp_h,
                                hidden,
                                plen,
                                tc.rms_norm_eps,
                            )?;
                            encode_concat2_f32(
                                enc,
                                plen,
                                hidden,
                                &self.scratch.mtp_emb,
                                &self.scratch.mtp_h,
                                &self.scratch.mtp_cat,
                            )?;
                            encode_linear(
                                enc,
                                LinearParams::f32_out(plen, hidden, 2 * hidden),
                                &self.scratch.mtp_cat,
                                mtp_mod.eagle_linear.as_linear_weight(),
                                &self.scratch.mtp_x,
                                lin_scratch,
                            )?;
                            encode_rmsnorm(
                                enc,
                                &self.scratch.mtp_x,
                                &mtp_mod.input_layernorm,
                                &self.scratch.attn_in,
                                hidden,
                                plen,
                                tc.rms_norm_eps,
                            )?;
                            let attn_shared = stage_shared_linear_act(
                                &self.device,
                                enc,
                                &self.scratch.attn_in,
                                &self.scratch.shared_act_f16,
                                &self.scratch.shared_act_row_sums,
                                plen,
                                hidden,
                                mtp_mod.attn.indexer.is_some(),
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(plen, qkv_dim, hidden),
                                &self.scratch.attn_in,
                                &attn_shared,
                                mtp_mod.attn.qkv.fused_weight()?,
                                &self.scratch.mqa_qkv,
                                lin_scratch,
                            )?;
                            encode_cache_write_v_paged_strided(
                                enc,
                                layout,
                                0,
                                &self.scratch.mqa_qkv,
                                0,
                                qkv_dim,
                                q_dim + hd,
                                mtp_mod.kv_pool.buffer(),
                                &ms.page_table_buf,
                                plen,
                                pref.base_pos,
                            )?;
                            if plen == 1 {
                                encode_rope_k_paged(
                                    enc,
                                    layout,
                                    0,
                                    &self.scratch.mqa_qkv,
                                    q_dim * f32b,
                                    mtp_mod.kv_pool.buffer(),
                                    &ms.page_table_buf,
                                    1,
                                    pref.base_pos,
                                    0,
                                    0,
                                    1.0,
                                )?;
                            } else {
                                let k_shifted = self
                                    .scratch
                                    .mqa_qkv
                                    .byte_slice(q_dim * f32b, plen * qkv_dim * f32b)?;
                                encode_slice_cols_f32(
                                    enc,
                                    &k_shifted,
                                    &self.scratch.mqa_k_slice,
                                    plen,
                                    qkv_dim,
                                    hd,
                                )?;
                                encode_rope_k_paged(
                                    enc,
                                    layout,
                                    0,
                                    &self.scratch.mqa_k_slice,
                                    0,
                                    mtp_mod.kv_pool.buffer(),
                                    &ms.page_table_buf,
                                    plen,
                                    pref.base_pos,
                                    0,
                                    0,
                                    1.0,
                                )?;
                            }
                            if let Some(idx) = &mtp_mod.attn.indexer {
                                let dsa_k_cache = ms.dsa_k_cache.as_ref().expect("mtp dsa_k_cache");
                                encode_linear_shared(
                                    enc,
                                    LinearParams::f32_out(plen, tc.index_head_dim, hidden),
                                    &self.scratch.attn_in,
                                    &attn_shared,
                                    idx.wk.as_linear_weight(),
                                    &self.scratch.idx_k,
                                    lin_scratch,
                                )?;
                                encode_dsa_tok_k_norm_store(
                                    enc,
                                    &self.scratch.idx_k,
                                    &idx.k_norm_w,
                                    &idx.k_norm_b,
                                    dsa_k_cache,
                                    plen,
                                    pref.base_pos,
                                    0,
                                    tc.indexer_norm_eps,
                                )?;
                            }
                        }
                    }

                    for (i, src_opt) in anchor_h_sources.iter().enumerate() {
                        if let Some(LaneAnchorH::Gpu { buf, row_offset }) = src_opt {
                            encode_gdn_copy_f32_offsets(
                                enc,
                                buf,
                                row_offset * hidden * f32b,
                                &self.scratch.tap_buf,
                                i * hidden * f32b,
                                hidden,
                            )?;
                        }
                    }
                }

                // 2. Autoregressive `M = num_lanes` draft steps `0..max_drafts` in the SAME CB!
                let mtp_topk_slice = self
                    .scratch
                    .all_topk_ids_buf
                    .byte_slice(mtp_topk_ord * topk_slice_bytes, topk_slice_bytes)?;
                let mtp_shared_inter = mtp_mod.shared_w1.out_features();

                for step in 0..max_drafts {
                    if step == 0 {
                        encode_gdn_copy_f32_offsets(
                            enc,
                            &self.scratch.tap_buf,
                            0,
                            &self.scratch.mtp_h,
                            0,
                            num_lanes * hidden,
                        )?;
                        let tok_slice = self
                            .scratch
                            .mtp_single_tok_buf
                            .byte_slice(0, num_lanes * u32b)?;
                        encode_embed_gather(
                            enc,
                            num_lanes,
                            tc.vocab_size,
                            hidden,
                            self.embed_tokens.as_embed_weight()?,
                            &tok_slice,
                            &self.scratch.mtp_emb,
                        )?;
                    } else {
                        encode_gdn_copy_f32_offsets(
                            enc,
                            &self.scratch.final_hidden,
                            0,
                            &self.scratch.mtp_h,
                            0,
                            num_lanes * hidden,
                        )?;
                        if use_q2_head {
                            let prev_toks = self
                                .scratch
                                .mtp_draft_tokens_buf
                                .byte_slice((step - 1) * num_lanes * u32b, num_lanes * u32b)?;
                            encode_embed_gather(
                                enc,
                                num_lanes,
                                tc.vocab_size,
                                hidden,
                                self.embed_tokens.as_embed_weight()?,
                                &prev_toks,
                                &self.scratch.mtp_emb,
                            )?;
                        } else {
                            let tok_slice = self
                                .scratch
                                .greedy_ids_buf
                                .byte_slice(0, num_lanes * u32b)?;
                            encode_embed_gather(
                                enc,
                                num_lanes,
                                tc.vocab_size,
                                hidden,
                                self.embed_tokens.as_embed_weight()?,
                                &tok_slice,
                                &self.scratch.mtp_emb,
                            )?;
                        }
                    }

                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_emb,
                        &mtp_mod.norm_e,
                        &self.scratch.mtp_emb,
                        hidden,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_h,
                        &mtp_mod.norm_h,
                        &self.scratch.mtp_h,
                        hidden,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    encode_concat2_f32(
                        enc,
                        num_lanes,
                        hidden,
                        &self.scratch.mtp_emb,
                        &self.scratch.mtp_h,
                        &self.scratch.mtp_cat,
                    )?;
                    encode_linear(
                        enc,
                        LinearParams::f32_out(num_lanes, hidden, 2 * hidden),
                        &self.scratch.mtp_cat,
                        mtp_mod.eagle_linear.as_linear_weight(),
                        &self.scratch.mtp_x,
                        lin_scratch,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_x,
                        &mtp_mod.input_layernorm,
                        &self.scratch.attn_in,
                        hidden,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_x,
                        &mtp_mod.shortcut_norm,
                        &self.scratch.shortcut_in,
                        hidden,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    let shortcut_shared = stage_shared_linear_act(
                        &self.device,
                        enc,
                        &self.scratch.shortcut_in,
                        &self.scratch.shortcut_act_f16,
                        &self.scratch.shortcut_act_row_sums,
                        num_lanes,
                        hidden,
                        true,
                    )?;
                    encode_linear_shared(
                        enc,
                        LinearParams::f32_out(num_lanes, tc.n_routed_experts, hidden),
                        &self.scratch.shortcut_in,
                        &shortcut_shared,
                        mtp_mod.gate.as_linear_weight(),
                        &self.scratch.router_logits,
                        lin_scratch,
                    )?;
                    encode_linear_shared(
                        enc,
                        LinearParams::f32_out(num_lanes, tc.moe_latent_size, hidden),
                        &self.scratch.shortcut_in,
                        &shortcut_shared,
                        mtp_mod.routed_expert_down_proj.as_linear_weight(),
                        &self.scratch.moe_latent,
                        lin_scratch,
                    )?;
                    encode_moe_route_remap_plan_e512_ws(
                        enc,
                        &self.scratch.router_logits,
                        Some(&mtp_mod.router_biases),
                        &mtp_mod.moe_runtime.expert_to_slot_buf,
                        router_abort_buf,
                        &mtp_topk_slice,
                        &self.scratch.moe_ws,
                        num_lanes,
                        mtp_mod.moe_runtime.bank.num_experts,
                        tc.num_experts_per_tok,
                        MoeScoringKind::Sigmoid,
                        tc.norm_topk_prob,
                        tc.routed_scaling_factor,
                        w1_tiles,
                        w2_tiles,
                        (step + 1) as u32,
                    )?;
                    dispatch_moe_single_planned_combine(
                        enc,
                        &mtp_mod.moe_runtime,
                        &self.scratch.moe_latent,
                        &self.scratch.moe_ws,
                        &self.scratch.moe_mix,
                        num_lanes,
                        mtp_mod.moe_runtime.slot_count(),
                        tc.num_experts_per_tok,
                        tc.moe_latent_size,
                        tc.moe_intermediate_size,
                        activation,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.moe_mix,
                        &mtp_mod.routed_expert_norm,
                        &self.scratch.moe_mix,
                        tc.moe_latent_size,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    encode_linear(
                        enc,
                        LinearParams::f32_out(num_lanes, hidden, tc.moe_latent_size),
                        &self.scratch.moe_mix,
                        mtp_mod.routed_expert_up_proj.as_linear_weight(),
                        &self.scratch.routed_out,
                        lin_scratch,
                    )?;

                    let attn_shared = stage_shared_linear_act(
                        &self.device,
                        enc,
                        &self.scratch.attn_in,
                        &self.scratch.shared_act_f16,
                        &self.scratch.shared_act_row_sums,
                        num_lanes,
                        hidden,
                        mtp_mod.attn.indexer.is_some(),
                    )?;
                    encode_gpu_linear_shared(
                        enc,
                        LinearParams::f32_out(num_lanes, qkv_dim, hidden),
                        &self.scratch.attn_in,
                        &attn_shared,
                        mtp_mod.attn.qkv.fused_weight()?,
                        &self.scratch.mqa_qkv,
                        lin_scratch,
                    )?;
                    let k_shifted = self
                        .scratch
                        .mqa_qkv
                        .byte_slice(q_dim * f32b, num_lanes * qkv_dim * f32b)?;
                    encode_slice_cols_f32(
                        enc,
                        &k_shifted,
                        &self.scratch.mqa_k_slice,
                        num_lanes,
                        qkv_dim,
                        hd,
                    )?;

                    let any_need_sparse = mtp_mod.attn.indexer.is_some()
                        && anchor_positions
                            .iter()
                            .any(|&pos| pos + step + 1 > tc.index_topk);
                    if let Some(idx) = &mtp_mod.attn.indexer {
                        encode_linear_shared(
                            enc,
                            LinearParams::f32_out(num_lanes, tc.index_head_dim, hidden),
                            &self.scratch.attn_in,
                            &attn_shared,
                            idx.wk.as_linear_weight(),
                            &self.scratch.idx_k,
                            lin_scratch,
                        )?;
                        if any_need_sparse {
                            encode_dsa_tok_layernorm(
                                enc,
                                &self.scratch.attn_in,
                                &idx.q_input_norm_w,
                                &idx.q_input_norm_b,
                                &self.scratch.idx_q_normed,
                                num_lanes,
                                hidden,
                                tc.indexer_norm_eps,
                            )?;
                            encode_linear(
                                enc,
                                LinearParams::f32_out(
                                    num_lanes,
                                    tc.index_n_heads * tc.index_head_dim,
                                    hidden,
                                ),
                                &self.scratch.idx_q_normed,
                                idx.wq_b.as_linear_weight(),
                                &self.scratch.idx_q,
                                lin_scratch,
                            )?;
                            encode_linear_shared(
                                enc,
                                LinearParams::f32_out(num_lanes, tc.index_n_heads, hidden),
                                &self.scratch.attn_in,
                                &attn_shared,
                                idx.weights_proj.as_linear_weight(),
                                &self.scratch.idx_w,
                                lin_scratch,
                            )?;
                        }
                    }

                    for (lane_idx, (sess, _)) in lanes.iter().enumerate() {
                        let ms = sess.mtp.as_ref().expect("mtp enabled");
                        let step_pos = anchor_positions[lane_idx] + step;
                        let qkv_lane = self
                            .scratch
                            .mqa_qkv
                            .byte_slice(lane_idx * qkv_dim * f32b, qkv_dim * f32b)?;
                        let k_lane = self
                            .scratch
                            .mqa_k_slice
                            .byte_slice(lane_idx * hd * f32b, hd * f32b)?;
                        let out_lane = self
                            .scratch
                            .mqa_out
                            .byte_slice(lane_idx * q_dim * f32b, q_dim * f32b)?;
                        if abort_flag.is_some() {
                            encode_cache_write_v_paged_strided_predicated(
                                enc,
                                layout,
                                0,
                                &qkv_lane,
                                0,
                                qkv_dim,
                                q_dim + hd,
                                mtp_mod.kv_pool.buffer(),
                                &ms.page_table_buf,
                                1,
                                step_pos,
                                abort_flag,
                            )?;
                            encode_rope_k_paged_predicated(
                                enc,
                                layout,
                                0,
                                &k_lane,
                                0,
                                mtp_mod.kv_pool.buffer(),
                                &ms.page_table_buf,
                                1,
                                step_pos,
                                0,
                                0,
                                1.0,
                                abort_flag,
                            )?;
                        } else {
                            encode_cache_write_v_paged_strided(
                                enc,
                                layout,
                                0,
                                &qkv_lane,
                                0,
                                qkv_dim,
                                q_dim + hd,
                                mtp_mod.kv_pool.buffer(),
                                &ms.page_table_buf,
                                1,
                                step_pos,
                            )?;
                            encode_rope_k_paged(
                                enc,
                                layout,
                                0,
                                &k_lane,
                                0,
                                mtp_mod.kv_pool.buffer(),
                                &ms.page_table_buf,
                                1,
                                step_pos,
                                0,
                                0,
                                1.0,
                            )?;
                        }
                        let mut lane_sparse = false;
                        if let Some(idx) = &mtp_mod.attn.indexer {
                            let dsa_k_cache = ms.dsa_k_cache.as_ref().expect("mtp dsa_k_cache");
                            let idx_k_lane = self.scratch.idx_k.byte_slice(
                                lane_idx * tc.index_head_dim * f32b,
                                tc.index_head_dim * f32b,
                            )?;
                            if abort_flag.is_some() {
                                encode_dsa_tok_k_norm_store_predicated(
                                    enc,
                                    &idx_k_lane,
                                    &idx.k_norm_w,
                                    &idx.k_norm_b,
                                    dsa_k_cache,
                                    1,
                                    step_pos,
                                    0,
                                    tc.indexer_norm_eps,
                                    abort_flag,
                                )?;
                            } else {
                                encode_dsa_tok_k_norm_store(
                                    enc,
                                    &idx_k_lane,
                                    &idx.k_norm_w,
                                    &idx.k_norm_b,
                                    dsa_k_cache,
                                    1,
                                    step_pos,
                                    0,
                                    tc.indexer_norm_eps,
                                )?;
                            }
                            if step_pos + 1 > tc.index_topk {
                                lane_sparse = true;
                                let idx_q_lane = self.scratch.idx_q.byte_slice(
                                    lane_idx * tc.index_n_heads * tc.index_head_dim * f32b,
                                    tc.index_n_heads * tc.index_head_dim * f32b,
                                )?;
                                let idx_w_lane = self.scratch.idx_w.byte_slice(
                                    lane_idx * tc.index_n_heads * f32b,
                                    tc.index_n_heads * f32b,
                                )?;
                                let idx_topk_lane = self.scratch.idx_topk_indices.byte_slice(
                                    lane_idx * tc.index_topk * size_of::<i32>(),
                                    tc.index_topk * size_of::<i32>(),
                                )?;
                                let idx_cnt_lane = self
                                    .scratch
                                    .idx_key_counts
                                    .byte_slice(lane_idx * KEY_COUNT_STRIDE_U32 * u32b, u32b)?;
                                let dsa_shape = DsaTokNopeShape::new(
                                    1,
                                    tc.index_n_heads,
                                    step_pos,
                                    0,
                                    tc.index_topk,
                                    self.options.dsa_micro_batch_rows,
                                )?;
                                encode_dsa_tok_nope_score_and_select(
                                    enc,
                                    dsa_shape,
                                    &idx_q_lane,
                                    &idx_w_lane,
                                    dsa_k_cache,
                                    &self.scratch.idx_scores,
                                    &idx_topk_lane,
                                    &idx_cnt_lane,
                                )?;
                            }
                        }
                        let idx_topk_lane = self.scratch.idx_topk_indices.byte_slice(
                            lane_idx * tc.index_topk * size_of::<i32>(),
                            tc.index_topk * size_of::<i32>(),
                        )?;
                        let idx_cnt_lane = self
                            .scratch
                            .idx_key_counts
                            .byte_slice(lane_idx * KEY_COUNT_STRIDE_U32 * u32b, u32b)?;
                        encode_dsa_mqa_paged_hd256(
                            enc,
                            &layout,
                            DsaMqaPagedLaunch {
                                layer: 0,
                                qheads: tc.num_attention_heads,
                                tokens: 1,
                                q_stride: qkv_dim,
                                out_stride: q_dim,
                                p0: step_pos,
                                topk: tc.index_topk,
                                use_indices: lane_sparse,
                                scale,
                            },
                            &qkv_lane,
                            mtp_mod.kv_pool.buffer(),
                            &ms.page_table_buf,
                            &idx_topk_lane,
                            &idx_cnt_lane,
                            &out_lane,
                        )?;
                    }

                    encode_linear(
                        enc,
                        LinearParams::f32_out(num_lanes, hidden, q_dim),
                        &self.scratch.mqa_out,
                        mtp_mod.attn.o_proj.as_linear_weight(),
                        &self.scratch.attn_out,
                        lin_scratch,
                    )?;
                    encode_add_f32(
                        enc,
                        &self.scratch.mtp_x,
                        &self.scratch.attn_out,
                        &self.scratch.mtp_x,
                        num_lanes * hidden,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_x,
                        &mtp_mod.post_attention_layernorm,
                        &self.scratch.ffn_in,
                        hidden,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    encode_linear(
                        enc,
                        LinearParams::f32_out(num_lanes, mtp_shared_inter, hidden),
                        &self.scratch.ffn_in,
                        mtp_mod.shared_w1.as_linear_weight(),
                        &self.scratch.ffn_hidden,
                        lin_scratch,
                    )?;
                    encode_clamped_squared_relu_f32(
                        enc,
                        &self.scratch.ffn_hidden,
                        num_lanes * mtp_shared_inter,
                        tc.activation_tanh_clamp_scale,
                    )?;
                    encode_linear(
                        enc,
                        LinearParams::f32_out(num_lanes, hidden, mtp_shared_inter),
                        &self.scratch.ffn_hidden,
                        mtp_mod.shared_w2.as_linear_weight(),
                        &self.scratch.ffn_out,
                        lin_scratch,
                    )?;
                    encode_add_f32(
                        enc,
                        &self.scratch.mtp_x,
                        &self.scratch.ffn_out,
                        &self.scratch.mtp_x,
                        num_lanes * hidden,
                    )?;
                    encode_add_f32(
                        enc,
                        &self.scratch.mtp_x,
                        &self.scratch.routed_out,
                        &self.scratch.mtp_x,
                        num_lanes * hidden,
                    )?;
                    encode_rmsnorm(
                        enc,
                        &self.scratch.mtp_x,
                        &mtp_mod.out_norm,
                        &self.scratch.final_hidden,
                        hidden,
                        num_lanes,
                        tc.rms_norm_eps,
                    )?;
                    if use_q2_head {
                        let q2_head = self.q2_draft_lm_head.as_ref().expect("checked");
                        let GpuLinearWeight::Affine {
                            bits: QuantBits::Q8,
                            packed,
                            scales,
                            biases,
                            ..
                        } = &self.lm_head
                        else {
                            unreachable!();
                        };
                        encode_q2_q8_draft_argmax_r8(
                            enc,
                            q2_head,
                            num_lanes,
                            &self.scratch.final_hidden,
                            packed,
                            scales,
                            biases,
                            &self.scratch.mtp_draft_tokens_buf,
                            step,
                        )?;
                    } else {
                        encode_linear(
                            enc,
                            LinearParams::f32_out(num_lanes, tc.vocab_size, hidden),
                            &self.scratch.final_hidden,
                            self.lm_head.as_linear_weight(),
                            &self.scratch.logits_buf,
                            lin_scratch,
                        )?;
                        encode_argmax_rows_into(enc, &self.scratch, tc.vocab_size, num_lanes)?;
                        encode_gdn_copy_f32_offsets(
                            enc,
                            &self.scratch.greedy_ids_buf,
                            0,
                            &self.scratch.mtp_draft_tokens_buf,
                            step * non_q2_stride * u32b,
                            num_lanes,
                        )?;
                    }
                }
                Ok(())
            })();

            let flush_res = flush_active_encoder(&mut active_enc);
            enc_res?;
            flush_res?;

            if run_prefixes {
                for (i, (sess, _)) in lanes.iter_mut().enumerate() {
                    if coalesced_prefixes[i].is_some() {
                        sess.mtp.as_mut().expect("mtp").committed_pos = anchor_positions[i];
                    }
                }
            }

            let abort_tag = if is_streamed {
                read_u32_buf(&self.scratch.abort_layer_buf, 1)?[0]
            } else {
                0u32
            };
            if abort_tag == 0 {
                for (i, (sess, _)) in lanes.iter_mut().enumerate() {
                    sess.mtp.as_mut().expect("mtp").committed_pos = anchor_positions[i] + 1;
                }
                let stride = if use_q2_head {
                    num_lanes
                } else {
                    non_q2_stride
                };
                let raw = read_u32_buf(&self.scratch.mtp_draft_tokens_buf, max_drafts * stride)?;
                let mut per_lane: Vec<Vec<u32>> = (0..num_lanes)
                    .map(|_| Vec::with_capacity(max_drafts))
                    .collect();
                for step in 0..max_drafts {
                    for (lane_idx, dst) in per_lane.iter_mut().enumerate() {
                        dst.push(raw[step * stride + lane_idx]);
                    }
                }
                return Ok(per_lane
                    .into_iter()
                    .map(|draft_tokens| MistralLarge5MtpDraftOut { draft_tokens })
                    .collect());
            }

            // Rare streamed MTP miss: load missing experts and retry all steps in 1 CB.
            self.mtp_aborts = self.mtp_aborts.saturating_add(1);
            let mtp_topk_slice = self
                .scratch
                .all_topk_ids_buf
                .byte_slice(mtp_topk_ord * topk_slice_bytes, topk_slice_bytes)?;
            read_u32_into_scratch(
                &mtp_topk_slice,
                num_lanes * tc.num_experts_per_tok,
                &mut self.scratch.topk_ids_scratch,
            );
            {
                let mtp_mod = self.mtp_module.as_mut().expect("mtp loaded");
                mtp_mod.moe_runtime.cache.release_all_pins();
                mtp_mod.moe_runtime.epoch = mtp_mod.moe_runtime.epoch.saturating_add(1);
                let waves = mtp_mod.moe_runtime.cache.plan_step_waves_with_phase(
                    &self.scratch.topk_ids_scratch,
                    num_lanes,
                    tc.num_experts_per_tok,
                    mtp_mod.moe_runtime.epoch,
                    StepPhase::DecodeOrVerify,
                )?;
                if let Some(last) = waves.last() {
                    mtp_mod.moe_runtime.epoch = last.wave_epoch;
                }
                for wave in &waves {
                    if !wave.loads.is_empty() {
                        let pool = mtp_mod.moe_runtime.backing.slot_pool_mut()?;
                        self.io_transport.stream_bank_wave_into_pool_cached(
                            &self.weights,
                            &mtp_mod.moe_runtime.bank,
                            &wave.loads,
                            pool,
                            Some(&mut mtp_mod.moe_runtime.validated_scales),
                        )?;
                    }
                    mtp_mod
                        .moe_runtime
                        .cache
                        .advance_completed_epoch(wave.wave_epoch);
                }
                mtp_mod.moe_runtime.sync_expert_to_slot_buf()?;
                maybe_register_moe_pool_residency(&self.device, &mut mtp_mod.moe_runtime);
            }
            if retry == 2 {
                break;
            }
        }

        // Multi-miss fallback: run step 0 + recursive drafts per lane cleanly from `tap_buf`.
        let h_tap = read_f32_buf(&self.scratch.tap_buf, num_lanes * hidden)?;
        let mut outs = Vec::with_capacity(num_lanes);
        for (i, (sess, _)) in lanes.iter_mut().enumerate() {
            let h_slice = &h_tap[i * hidden..(i + 1) * hidden];
            let pos = anchor_positions[i];
            let first = self
                .run_mtp_batch_from_src(
                    sess,
                    &[anchor_toks[i]],
                    MtpHiddenSource::Host(h_slice),
                    pos,
                    true,
                )?
                .expect("greedy draft token");
            sess.mtp.as_mut().expect("mtp").committed_pos = pos + 1;
            outs.push(self.finish_mtp_recursive_drafts(sess, first, max_drafts)?);
        }
        Ok(outs)
    }

    /// Execute one batched forward pass across `L >= 1` active decode/verify lanes
    /// (`M = sum(m_i) <= 8` when any lane has `m_i > 1` for MTP verify, or `<= 16` for pure
    /// 1-token decode).
    ///
    /// Shared trunk projections, 3-stream wide residuals, `28` MXFP4 MoE layers (`_r4`/`_r8`),
    /// and `[M, vocab]` `lm_head` execute **once** across all `M` rows; only stateful
    /// 32-layer GDP (via linear-chain `encode_gdp_step_tree` for `m_i > 1`) and 8-layer
    /// FullAttention operators iterate per lane on `16B`-aligned `Buffer::byte_slice` views.
    pub fn forward_lanes_batched(
        &mut self,
        lanes: &mut [MistralDecodeLaneSlice<'_>],
        logit_mode: BatchedLogitMode,
    ) -> Result<MistralBatchedStepOut, MistralLarge5ModelError> {
        self.forward_lanes_batched_with_tail(lanes, logit_mode, |_, _, _| Ok(()))
    }

    /// Variant of [`Self::forward_lanes_batched`] that invokes
    /// `on_logits(enc, logits_buf, row_offsets)` inside the same command buffer
    /// immediately after `lm_head`, enabling zero-copy GPU sampling
    /// (`sampling::Sampler::encode_draw_rows`) without reading `[M, vocab]` back to host.
    pub fn forward_lanes_batched_with_tail<F>(
        &mut self,
        lanes: &mut [MistralDecodeLaneSlice<'_>],
        logit_mode: BatchedLogitMode,
        mut on_logits: F,
    ) -> Result<MistralBatchedStepOut, MistralLarge5ModelError>
    where
        F: FnMut(&Encoder<'_>, &Buffer, &[usize]) -> Result<(), GpuError>,
    {
        if lanes.is_empty() {
            return Err(MistralLarge5ModelError::InvalidInput(
                "forward_lanes_batched requires at least one lane".to_string(),
            ));
        }
        let tc = self.config.text_config.clone();
        let hidden = tc.hidden_size;
        let streams = tc.num_residual_streams;
        let mut total_tokens = 0usize;
        let mut any_multi_token = false;
        let mut all_tokens: Vec<u32> = Vec::new();
        for lane in lanes.iter() {
            let m_i = lane.tokens.len();
            if m_i == 0 {
                return Err(MistralLarge5ModelError::InvalidInput(
                    "forward_lanes_batched lane tokens must be non-empty".to_string(),
                ));
            }
            if m_i > 1 {
                any_multi_token = true;
            }
            for &tok in lane.tokens {
                if (tok as usize) >= tc.vocab_size {
                    return Err(MistralLarge5ModelError::InvalidInput(format!(
                        "token id {tok} >= vocab_size {}",
                        tc.vocab_size
                    )));
                }
            }
            if lane.session.position + m_i > lane.session.max_context {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "sequence length {} exceeds max_context {}",
                    lane.session.position + m_i,
                    lane.session.max_context
                )));
            }
            total_tokens += m_i;
            all_tokens.extend_from_slice(lane.tokens);
        }

        let max_batched_tokens = if any_multi_token {
            SHARED_SIBLING_MAX_ROWS
        } else {
            16
        };
        if total_tokens > max_batched_tokens || total_tokens > self.scratch.max_batch {
            return Err(MistralLarge5ModelError::InvalidInput(format!(
                "forward_lanes_batched total_tokens ({total_tokens}) exceeds limit ({})",
                max_batched_tokens.min(self.scratch.max_batch)
            )));
        }

        let full_count = tc.full_attention_layer_count();
        let mut pre_positions = Vec::with_capacity(lanes.len());
        let mut row_offsets = Vec::with_capacity(lanes.len());
        let mut pending_commits: Vec<Option<PendingGdpCommit>> = Vec::with_capacity(lanes.len());
        let mut mtp_h_gpu_dsts: Vec<Option<Buffer>> = Vec::with_capacity(lanes.len());

        let mut running_off = 0usize;
        for lane in lanes.iter_mut() {
            let m_i = lane.tokens.len();
            let p0_i = lane.session.position;
            pre_positions.push(p0_i);
            row_offsets.push(running_off);
            running_off += m_i;

            let needed_pages = (p0_i + m_i).div_ceil(lane.session.page_size);
            while lane.session.kv_pages.len() < needed_pages {
                lane.session
                    .kv_pages
                    .push(Arc::new(self.kv_pool.allocate()?));
            }
            sync_page_table_buf(&mut lane.session.page_table_buf, &lane.session.kv_pages)?;

            if full_count > 0 {
                ensure_dsa_k_caches_capacity(
                    &self.device,
                    &mut lane.session.dsa_k_caches,
                    &mut lane.session.dsa_k_capacity_tokens,
                    full_count,
                    p0_i,
                    p0_i + m_i,
                    lane.session.max_context,
                    tc.index_head_dim,
                    lane.session.page_size,
                )?;
            }

            if lane.capture_gdp_tree_snaps && m_i > 1 && !lane.session.gdp_states.is_empty() {
                if lane.session.pending_gdp_rollback.is_some()
                    && lane.session.gdp_snap_capacity_slots < m_i + 1
                {
                    self.flush_pending_gdp_rollback(lane.session)?;
                }
                ensure_gdp_snap_capacity(
                    &self.device,
                    &mut lane.session.gdp_conv_snaps,
                    &mut lane.session.gdp_state_snaps,
                    &mut lane.session.gdp_snap_capacity_slots,
                    lane.session.gdp_states.len(),
                    tc.gdp_conv_history_elems_per_layer(),
                    tc.gdp_state_elems_per_layer(),
                    m_i + 1,
                )?;
            }

            pending_commits.push(lane.session.pending_gdp_rollback);

            let mtp_dst = if lane.capture_mtp_h_gpu {
                lane.session.mtp.as_ref().and_then(|ms| {
                    if ms.pending_tokens.is_empty()
                        && ms.pending_hiddens.is_empty()
                        && ms.last_target_h.is_none()
                        && !ms.last_target_h_on_gpu
                        && ms.pending_h_gpu_len == 0
                        && m_i <= MTP_PENDING_H_GPU_CAP_ROWS
                    {
                        Some(ms.pending_h_gpu.clone())
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            mtp_h_gpu_dsts.push(mtp_dst);
        }

        let all_promoted = self.all_moe_layers_promoted();
        let use_plain = !all_promoted;
        let use_tensor_moe =
            self.device.supports_moe_tensor_gemm() && self.scratch.moe_tensor_scratch.is_some();
        let max_gemv_tokens = if use_tensor_moe { 8 } else { 16 };
        let can_optimistic_1cb = total_tokens <= max_gemv_tokens
            && tc.hidden_size.is_multiple_of(4)
            && tc.n_routed_experts <= 512
            && tc.num_experts_per_tok <= 32
            && self
                .device
                .max_threads_per_threadgroup(MOE_ROUTE_REMAP_PLAN_E512_F32_KERNEL)
                .is_some()
            && self.layers.iter().all(|l| match &l.ffn {
                FfnGpuWeights::Moe(m) => is_gpu_single_moe_format(m.runtime.bank.format),
                _ => true,
            })
            && (all_promoted || self.warm_hit_streak >= 1);

        let tree_parents = self.scratch.linear_tree_parents;
        fn build_lane_views<'a>(
            lanes_slice: &'a [MistralDecodeLaneSlice<'a>],
            pre_positions: &[usize],
            row_offsets: &[usize],
            tree_parents: &'a [i32; MAX_GDP_TREE_NODES],
        ) -> Vec<BatchedLaneView<'a>> {
            lanes_slice
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let m_i = l.tokens.len();
                    let need_snaps = l.capture_gdp_tree_snaps && m_i > 1;
                    let gdp_mode = if need_snaps {
                        GdpExecMode::TreeNonDestructive(&tree_parents[..m_i])
                    } else {
                        GdpExecMode::Normal
                    };
                    BatchedLaneView {
                        session: l.session,
                        p0: pre_positions[i],
                        row_off: row_offsets[i],
                        tokens: m_i,
                        gdp_mode,
                        need_gdp_snaps: need_snaps,
                    }
                })
                .collect()
        }

        let wr_shape = WideResidualShape::new(hidden, total_tokens, streams)?;
        let activation = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: tc.activation_tanh_clamp_scale,
        };
        write_u32_slice_zero_alloc(&mut self.scratch.mtp_anchor_tok_buf, &all_tokens)?;

        let last_row_offsets: Vec<usize> = (0..lanes.len()).collect();
        let mut encode_batched_final_head = |enc: &Encoder<'_>,
                                             lanes_slice: &[MistralDecodeLaneSlice<'_>],
                                             scratch: &ScratchArena|
         -> Result<(), MistralLarge5ModelError> {
            encode_wide_residual_read_rmsnorm(
                enc,
                wr_shape,
                &scratch.streams,
                &self.wide_residual_readout_logit,
                &self.final_norm,
                &scratch.final_hidden,
                tc.rms_norm_eps,
            )?;
            for (i, dst_opt) in mtp_h_gpu_dsts.iter().enumerate() {
                if let Some(dst) = dst_opt {
                    let m_i = lanes_slice[i].tokens.len();
                    encode_gdn_copy_f32_offsets(
                        enc,
                        &scratch.final_hidden,
                        row_offsets[i] * hidden * size_of::<f32>(),
                        dst,
                        0,
                        m_i * hidden,
                    )?;
                }
            }
            let num_lanes = lanes_slice.len();
            match logit_mode {
                BatchedLogitMode::GreedyAllRows => {
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(total_tokens, tc.vocab_size, hidden),
                        &scratch.final_hidden,
                        &self.lm_head,
                        &scratch.logits_buf,
                        LinearScratch::new().with_activation(Some(&scratch.linear_act)),
                    )?;
                    encode_argmax_rows_into(enc, scratch, tc.vocab_size, total_tokens)?;
                }
                BatchedLogitMode::AllRows | BatchedLogitMode::GpuOnlyAllRows => {
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(total_tokens, tc.vocab_size, hidden),
                        &scratch.final_hidden,
                        &self.lm_head,
                        &scratch.logits_buf,
                        LinearScratch::new().with_activation(Some(&scratch.linear_act)),
                    )?;
                    if matches!(logit_mode, BatchedLogitMode::GpuOnlyAllRows) {
                        on_logits(enc, &scratch.logits_buf, &row_offsets)?;
                    }
                }
                BatchedLogitMode::GreedyLastRowPerLane
                | BatchedLogitMode::LastRowPerLane
                | BatchedLogitMode::GpuOnlyLastRowPerLane => {
                    let h_in = if !any_multi_token {
                        &scratch.final_hidden
                    } else {
                        for (i, l) in lanes_slice.iter().enumerate() {
                            let src_row = row_offsets[i] + l.tokens.len() - 1;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &scratch.final_hidden,
                                src_row * hidden * size_of::<f32>(),
                                &scratch.tap_buf,
                                i * hidden * size_of::<f32>(),
                                hidden,
                            )?;
                        }
                        &scratch.tap_buf
                    };
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(num_lanes, tc.vocab_size, hidden),
                        h_in,
                        &self.lm_head,
                        &scratch.logits_buf,
                        LinearScratch::new().with_activation(Some(&scratch.linear_act)),
                    )?;
                    if matches!(logit_mode, BatchedLogitMode::GreedyLastRowPerLane) {
                        encode_argmax_rows_into(enc, scratch, tc.vocab_size, num_lanes)?;
                    } else if matches!(logit_mode, BatchedLogitMode::GpuOnlyLastRowPerLane) {
                        on_logits(enc, &scratch.logits_buf, &last_row_offsets)?;
                    }
                }
            }
            Ok(())
        };

        let mut start_layer = 0usize;
        let mut misses_in_step = 0usize;
        let mut used_fallback = !can_optimistic_1cb;
        let mut unique_scratch: Vec<u32> =
            Vec::with_capacity(total_tokens * tc.num_experts_per_tok);

        if can_optimistic_1cb {
            loop {
                if !all_promoted {
                    self.scratch
                        .abort_layer_buf
                        .write_range(0, &0u32.to_le_bytes())?;
                }
                let abort_flag = if all_promoted {
                    None
                } else {
                    Some(&self.scratch.abort_layer_buf)
                };
                let router_abort_buf = abort_flag.unwrap_or_else(|| self.device.zero_u32_buffer());
                let lin_scratch =
                    LinearScratch::new().with_activation(Some(&self.scratch.linear_act));
                let lane_views =
                    build_lane_views(lanes, &pre_positions, &row_offsets, &tree_parents);
                let mut active_enc: Option<Encoder<'_>> = None;

                let enc_res: Result<(), MistralLarge5ModelError> = (|| {
                    if start_layer == 0 {
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        for (i, commit_opt) in pending_commits.iter_mut().enumerate() {
                            if let Some(commit) = commit_opt.take() {
                                if !lane_views[i].session.gdp_states.is_empty() {
                                    encode_pending_gdp_rollback_into(
                                        enc,
                                        &tc,
                                        lane_views[i].session,
                                        commit,
                                    )?;
                                }
                            }
                            if !all_promoted
                                && lane_views[i].need_gdp_snaps
                                && !lane_views[i].session.gdp_states.is_empty()
                            {
                                let conv_elems = tc.gdp_conv_history_elems_per_layer();
                                if conv_elems > 0 {
                                    for lin_idx in 0..lane_views[i].session.gdp_states.len() {
                                        encode_gdn_copy_f32_offsets(
                                            enc,
                                            &lane_views[i].session.gdp_conv_histories[lin_idx],
                                            0,
                                            &lane_views[i].session.gdp_conv_snaps[lin_idx],
                                            0,
                                            conv_elems,
                                        )?;
                                    }
                                }
                            }
                        }
                        encode_embed_gather(
                            enc,
                            total_tokens,
                            tc.vocab_size,
                            hidden,
                            self.embed_tokens.as_embed_weight()?,
                            &self.scratch.mtp_anchor_tok_buf,
                            &self.scratch.embed_out,
                        )?;
                        let row_bytes = hidden * size_of::<f32>();
                        for t in 0..total_tokens {
                            let src_off = t * row_bytes;
                            for s in 0..streams {
                                let dst_off = (t * streams + s) * row_bytes;
                                encode_gdn_copy_f32_offsets(
                                    enc,
                                    &self.scratch.embed_out,
                                    src_off,
                                    &self.scratch.streams,
                                    dst_off,
                                    hidden,
                                )?;
                            }
                        }
                    }

                    let mut full_idx = 0usize;
                    let mut lin_idx = 0usize;
                    let mut moe_layer_ord = 0usize;
                    for layer in self.layers.iter().take(start_layer) {
                        match &layer.attn {
                            AttnGpuWeights::Linear(_) => lin_idx += 1,
                            AttnGpuWeights::Full(_) => full_idx += 1,
                        }
                        if matches!(layer.ffn, FfnGpuWeights::Moe(_)) {
                            moe_layer_ord += 1;
                        }
                    }

                    for (l, layer) in self.layers.iter().enumerate().skip(start_layer) {
                        let concurrent_layer = self.options.enable_concurrent_1cb
                            && total_tokens <= SHARED_SIBLING_MAX_ROWS
                            && tc.head_dim == 256
                            && matches!(
                                self.kv_pool.layout().format,
                                KvFormat::Bf16 | KvFormat::Int8
                            )
                            && matches!(layer.ffn, FfnGpuWeights::Moe(_));

                        if concurrent_layer {
                            let FfnGpuWeights::Moe(moe) = &layer.ffn else {
                                unreachable!();
                            };
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            let (w1_tiles, w2_tiles) = single_moe_gemv_tiles(
                                moe.runtime.bank.format,
                                total_tokens,
                                tc.moe_intermediate_size,
                                tc.moe_latent_size,
                            );
                            encode_moe_layer_concurrent_5wave(
                                &self.device,
                                enc,
                                &tc,
                                layer,
                                moe,
                                &self.kv_pool,
                                &self.scratch,
                                &lane_views,
                                lin_idx,
                                full_idx,
                                moe_layer_ord,
                                l,
                                total_tokens,
                                self.options.dsa_micro_batch_rows,
                                abort_flag,
                                router_abort_buf,
                                w1_tiles,
                                w2_tiles,
                                activation,
                            )?;
                            match &layer.attn {
                                AttnGpuWeights::Linear(_) => lin_idx += 1,
                                AttnGpuWeights::Full(_) => full_idx += 1,
                            }
                            moe_layer_ord += 1;
                            continue;
                        }

                        let has_routed = if let FfnGpuWeights::Moe(moe) = &layer.ffn {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            let shortcut_shared = encode_wide_residual_read_rmsnorm_shared(
                                &self.device,
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &moe.shortcut_read_logit,
                                &moe.shortcut_norm,
                                &self.scratch.shortcut_in,
                                &self.scratch.shared_act_f16,
                                &self.scratch.shared_act_row_sums,
                                tc.rms_norm_eps,
                                true,
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(total_tokens, tc.n_routed_experts, hidden),
                                &self.scratch.shortcut_in,
                                &shortcut_shared,
                                &moe.gate,
                                &self.scratch.router_logits,
                                lin_scratch,
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(total_tokens, tc.moe_latent_size, hidden),
                                &self.scratch.shortcut_in,
                                &shortcut_shared,
                                &moe.routed_expert_down_proj,
                                &self.scratch.moe_latent,
                                lin_scratch,
                            )?;
                            let slice_bytes =
                                self.scratch.all_topk_ids_stride_u32 * size_of::<u32>();
                            let raw_topk_slice = self
                                .scratch
                                .all_topk_ids_buf
                                .byte_slice(moe_layer_ord * slice_bytes, slice_bytes)?;
                            let (w1_tiles, w2_tiles) = single_moe_gemv_tiles(
                                moe.runtime.bank.format,
                                total_tokens,
                                tc.moe_intermediate_size,
                                tc.moe_latent_size,
                            );
                            encode_moe_route_remap_plan_e512_ws(
                                enc,
                                &self.scratch.router_logits,
                                Some(&moe.router_biases),
                                &moe.runtime.expert_to_slot_buf,
                                router_abort_buf,
                                &raw_topk_slice,
                                &self.scratch.moe_ws,
                                total_tokens,
                                moe.runtime.bank.num_experts,
                                tc.num_experts_per_tok,
                                MoeScoringKind::Sigmoid,
                                tc.norm_topk_prob,
                                tc.routed_scaling_factor,
                                w1_tiles,
                                w2_tiles,
                                (l + 1) as u32,
                            )?;
                            dispatch_moe_single_planned_combine(
                                enc,
                                &moe.runtime,
                                &self.scratch.moe_latent,
                                &self.scratch.moe_ws,
                                &self.scratch.moe_mix,
                                total_tokens,
                                moe.runtime.slot_count(),
                                tc.num_experts_per_tok,
                                tc.moe_latent_size,
                                tc.moe_intermediate_size,
                                activation,
                            )?;
                            encode_rmsnorm(
                                enc,
                                &self.scratch.moe_mix,
                                &moe.routed_expert_norm,
                                &self.scratch.moe_mix,
                                tc.moe_latent_size,
                                total_tokens,
                                tc.rms_norm_eps,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(total_tokens, hidden, tc.moe_latent_size),
                                &self.scratch.moe_mix,
                                &moe.routed_expert_up_proj,
                                &self.scratch.routed_out,
                                lin_scratch,
                            )?;
                            moe_layer_ord += 1;
                            true
                        } else {
                            false
                        };

                        let has_attn_siblings = match &layer.attn {
                            AttnGpuWeights::Linear(_) => true,
                            AttnGpuWeights::Full(full) => full.indexer.is_some(),
                        };
                        let attn_shared = {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_read_rmsnorm_shared(
                                &self.device,
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &layer.attn_wide_res.read_logit,
                                &layer.input_layernorm,
                                &self.scratch.attn_in,
                                &self.scratch.shared_act_f16,
                                &self.scratch.shared_act_row_sums,
                                tc.rms_norm_eps,
                                has_attn_siblings,
                            )?
                        };

                        match &layer.attn {
                            AttnGpuWeights::Linear(gdp) => {
                                let enc =
                                    open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                                encode_gdp_attention_batched_into(
                                    enc,
                                    &tc,
                                    gdp,
                                    &self.scratch,
                                    &lane_views,
                                    &attn_shared,
                                    lin_idx,
                                    lin_scratch,
                                    total_tokens,
                                    abort_flag,
                                )?;
                                lin_idx += 1;
                            }
                            AttnGpuWeights::Full(full) => {
                                execute_full_mqa_dsa_attention_batched_with_encoder(
                                    &self.device,
                                    &mut active_enc,
                                    use_plain,
                                    &self.kv_pool,
                                    full_idx,
                                    &tc,
                                    full,
                                    &self.scratch,
                                    &lane_views,
                                    &attn_shared,
                                    lin_scratch,
                                    total_tokens,
                                    self.options.dsa_micro_batch_rows,
                                    abort_flag,
                                )?;
                                full_idx += 1;
                            }
                        }

                        match (
                            &layer.ffn_wide_res,
                            &layer.post_attention_layernorm,
                            &layer.ffn,
                        ) {
                            (None, _, FfnGpuWeights::None) => {
                                let enc =
                                    open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                                encode_wide_residual_write_predicated(
                                    enc,
                                    wr_shape,
                                    &self.scratch.streams,
                                    &self.scratch.attn_out,
                                    None,
                                    &layer.attn_wide_res.write_logit,
                                    &layer.attn_wide_res.retention_logit,
                                    tc.wide_residual_max_forget,
                                    abort_flag,
                                )?;
                            }
                            (Some(fwr), Some(post_norm), ffn_w) => {
                                let (w1, w2) = match ffn_w {
                                    FfnGpuWeights::Dense(d) => (&d.w1, &d.w2),
                                    FfnGpuWeights::Moe(m) => (&m.shared_w1, &m.shared_w2),
                                    FfnGpuWeights::None => unreachable!(),
                                };
                                let ffn_inter = w1.out_features();
                                let enc =
                                    open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                                encode_wide_residual_write_read_rmsnorm_predicated(
                                    enc,
                                    wr_shape,
                                    &self.scratch.streams,
                                    &self.scratch.attn_out,
                                    None,
                                    &layer.attn_wide_res.write_logit,
                                    &layer.attn_wide_res.retention_logit,
                                    &fwr.read_logit,
                                    post_norm,
                                    &self.scratch.ffn_in,
                                    tc.wide_residual_max_forget,
                                    tc.rms_norm_eps,
                                    abort_flag,
                                )?;
                                encode_gpu_linear(
                                    enc,
                                    LinearParams::f32_out(total_tokens, ffn_inter, hidden),
                                    &self.scratch.ffn_in,
                                    w1,
                                    &self.scratch.ffn_hidden,
                                    lin_scratch,
                                )?;
                                encode_clamped_squared_relu_f32(
                                    enc,
                                    &self.scratch.ffn_hidden,
                                    total_tokens * ffn_inter,
                                    tc.activation_tanh_clamp_scale,
                                )?;
                                encode_gpu_linear(
                                    enc,
                                    LinearParams::f32_out(total_tokens, hidden, ffn_inter),
                                    &self.scratch.ffn_hidden,
                                    w2,
                                    &self.scratch.ffn_out,
                                    lin_scratch,
                                )?;
                                encode_wide_residual_write_predicated(
                                    enc,
                                    wr_shape,
                                    &self.scratch.streams,
                                    &self.scratch.ffn_out,
                                    if has_routed {
                                        Some(&self.scratch.routed_out)
                                    } else {
                                        None
                                    },
                                    &fwr.write_logit,
                                    &fwr.retention_logit,
                                    tc.wide_residual_max_forget,
                                    abort_flag,
                                )?;
                            }
                            _ => {
                                return Err(MistralLarge5ModelError::InvalidInput(format!(
                                    "inconsistent FFN metadata at layer {l}"
                                )))
                            }
                        }
                    }

                    let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                    encode_batched_final_head(enc, lanes, &self.scratch)?;
                    Ok(())
                })();

                let flush_res = flush_active_encoder(&mut active_enc);
                enc_res?;
                flush_res?;

                for lane in lanes.iter_mut() {
                    lane.session.pending_gdp_rollback = None;
                }
                for layer in &mut self.layers {
                    if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                        if let Some(ep) = m.runtime.pending_gpu_epoch.take() {
                            m.runtime.cache.advance_completed_epoch(ep);
                        }
                    }
                }

                let abort_tag = if all_promoted {
                    0u32
                } else {
                    read_u32_buf(&self.scratch.abort_layer_buf, 1)?[0]
                };
                if abort_tag == 0 {
                    if !all_promoted {
                        self.warm_hit_streak = self.warm_hit_streak.saturating_add(1);
                    }
                    break;
                }

                self.optimistic_aborts = self.optimistic_aborts.saturating_add(1);
                let miss_layer = (abort_tag - 1) as usize;
                let miss_moe_ord = self
                    .layers
                    .iter()
                    .take(miss_layer)
                    .filter(|layer| matches!(layer.ffn, FfnGpuWeights::Moe(_)))
                    .count();
                let total_assign = total_tokens * tc.num_experts_per_tok;
                let slice_bytes = self.scratch.all_topk_ids_stride_u32 * size_of::<u32>();
                let raw_topk_slice = self
                    .scratch
                    .all_topk_ids_buf
                    .byte_slice(miss_moe_ord * slice_bytes, slice_bytes)?;
                read_u32_into_scratch(
                    &raw_topk_slice,
                    total_assign,
                    &mut self.scratch.topk_ids_scratch,
                );
                unique_scratch.clear();
                unique_scratch.extend_from_slice(&self.scratch.topk_ids_scratch);
                unique_scratch.sort_unstable();
                unique_scratch.dedup();

                let can_resume_1cb = if let Some(FfnGpuWeights::Moe(moe)) =
                    self.layers.get(miss_layer).map(|l| &l.ffn)
                {
                    misses_in_step < 1 && unique_scratch.len() <= moe.runtime.slot_count()
                } else {
                    false
                };
                if can_resume_1cb {
                    let FfnGpuWeights::Moe(moe) = &mut self.layers[miss_layer].ffn else {
                        unreachable!();
                    };
                    moe.runtime.cache.release_all_pins();
                    moe.runtime.epoch = moe.runtime.epoch.saturating_add(1);
                    let waves = moe.runtime.cache.plan_step_waves_with_phase(
                        &self.scratch.topk_ids_scratch,
                        total_tokens,
                        tc.num_experts_per_tok,
                        moe.runtime.epoch,
                        StepPhase::DecodeOrVerify,
                    )?;
                    if let Some(last) = waves.last() {
                        moe.runtime.epoch = last.wave_epoch;
                    }
                    let last_idx = waves.len().saturating_sub(1);
                    for (wi, wave) in waves.iter().enumerate() {
                        if !wave.loads.is_empty() {
                            let pool = moe.runtime.backing.slot_pool_mut()?;
                            self.io_transport.stream_bank_wave_into_pool_cached(
                                &self.weights,
                                &moe.runtime.bank,
                                &wave.loads,
                                pool,
                                Some(&mut moe.runtime.validated_scales),
                            )?;
                        }
                        if wi < last_idx {
                            moe.runtime.cache.advance_completed_epoch(wave.wave_epoch);
                        }
                    }
                    let all_resident = unique_scratch
                        .iter()
                        .all(|&eid| moe.runtime.cache.slot_of(eid).is_some());
                    moe.runtime.sync_expert_to_slot_buf()?;
                    maybe_register_moe_pool_residency(&self.device, &mut moe.runtime);
                    if all_resident {
                        if let Some(last) = waves.last() {
                            moe.runtime.pending_gpu_epoch = Some(last.wave_epoch);
                        }
                        misses_in_step += 1;
                        start_layer = miss_layer;
                        continue;
                    }
                    if let Some(last) = waves.last() {
                        moe.runtime.cache.advance_completed_epoch(last.wave_epoch);
                    }
                }

                self.warm_hit_streak = 0;
                start_layer = miss_layer;
                used_fallback = true;
                break;
            }
        }

        if used_fallback {
            let mut active_enc: Option<Encoder<'_>> = None;
            let mut loaded_moe_layers = 0usize;
            let lin_act_buf = self.scratch.linear_act.clone();
            let lin_scratch = LinearScratch::new().with_activation(Some(&lin_act_buf));
            let mut wave_slot_ids_pair = self.scratch.wave_slot_ids_pair.clone();
            let mut topk_ids_scratch = std::mem::take(&mut self.scratch.topk_ids_scratch);
            let mut remapped_slot_ids_scratch =
                std::mem::take(&mut self.scratch.remapped_slot_ids_scratch);
            let lane_views = build_lane_views(lanes, &pre_positions, &row_offsets, &tree_parents);
            let mut full_idx = 0usize;
            let mut lin_idx = 0usize;
            let mut moe_layer_ord = 0usize;
            for layer in self.layers.iter().take(start_layer) {
                match &layer.attn {
                    AttnGpuWeights::Linear(_) => lin_idx += 1,
                    AttnGpuWeights::Full(_) => full_idx += 1,
                }
                if matches!(layer.ffn, FfnGpuWeights::Moe(_)) {
                    moe_layer_ord += 1;
                }
            }

            let body_res: Result<(), MistralLarge5ModelError> = (|| {
                if start_layer == 0 {
                    let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                    for (i, commit_opt) in pending_commits.iter_mut().enumerate() {
                        if let Some(commit) = commit_opt.take() {
                            if !lane_views[i].session.gdp_states.is_empty() {
                                encode_pending_gdp_rollback_into(
                                    enc,
                                    &tc,
                                    lane_views[i].session,
                                    commit,
                                )?;
                            }
                        }
                    }
                    encode_embed_gather(
                        enc,
                        total_tokens,
                        tc.vocab_size,
                        hidden,
                        self.embed_tokens.as_embed_weight()?,
                        &self.scratch.mtp_anchor_tok_buf,
                        &self.scratch.embed_out,
                    )?;
                    let row_bytes = hidden * size_of::<f32>();
                    for t in 0..total_tokens {
                        let src_off = t * row_bytes;
                        for s in 0..streams {
                            let dst_off = (t * streams + s) * row_bytes;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &self.scratch.embed_out,
                                src_off,
                                &self.scratch.streams,
                                dst_off,
                                hidden,
                            )?;
                        }
                    }
                }

                for (l, layer) in self.layers.iter_mut().enumerate().skip(start_layer) {
                    let is_overlapped_streamed_gpu_moe = matches!(
                        &layer.ffn,
                        FfnGpuWeights::Moe(moe)
                            if is_gpu_single_moe_format(moe.runtime.bank.format)
                                && !moe.runtime.promoted_full
                    );

                    if is_overlapped_streamed_gpu_moe {
                        // Overlapped Streamed MXFP4 Shortcut MoE || (Batched Attention + Shared Expert):
                        //   Stage A (CB_A): pre-norms + router + down_proj + topk -> `flush_checkpoint()`
                        //   Stage B (CB_B): Batched Attention + post-attn wide-residual + Shared Expert
                        //                   -> `flush_nonblocking()`
                        //   Stage C (CPU || CB_B): `wait_checkpoint(CB_A)` -> wave plan + overlapped
                        //                          NVMe loads -> MoE GEMV/combine into CB_C
                        //   Stage D (CB_C): routed_expert_norm + up_proj + final wide-residual write
                        let (Some(fwr), Some(post_norm), FfnGpuWeights::Moe(moe)) = (
                            &layer.ffn_wide_res,
                            &layer.post_attention_layernorm,
                            &mut layer.ffn,
                        ) else {
                            return Err(MistralLarge5ModelError::InvalidInput(format!(
                                "inconsistent MoE metadata at layer {l}"
                            )));
                        };

                        let router_ckpt: FlushCheckpoint = {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_read_rmsnorm(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &layer.attn_wide_res.read_logit,
                                &layer.input_layernorm,
                                &self.scratch.attn_in,
                                tc.rms_norm_eps,
                            )?;
                            encode_wide_residual_read_rmsnorm(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &moe.shortcut_read_logit,
                                &moe.shortcut_norm,
                                &self.scratch.shortcut_in,
                                tc.rms_norm_eps,
                            )?;
                            let shortcut_shared = stage_shared_linear_act(
                                &self.device,
                                enc,
                                &self.scratch.shortcut_in,
                                &self.scratch.shared_act_f16,
                                &self.scratch.shared_act_row_sums,
                                total_tokens,
                                hidden,
                                true,
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(total_tokens, tc.n_routed_experts, hidden),
                                &self.scratch.shortcut_in,
                                &shortcut_shared,
                                &moe.gate,
                                &self.scratch.router_logits,
                                lin_scratch,
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(total_tokens, tc.moe_latent_size, hidden),
                                &self.scratch.shortcut_in,
                                &shortcut_shared,
                                &moe.routed_expert_down_proj,
                                &self.scratch.moe_latent,
                                lin_scratch,
                            )?;
                            encode_moe_route_topk(
                                enc,
                                &self.scratch.router_logits,
                                Some(&moe.router_biases),
                                &self.scratch.moe_ws.topk_ids,
                                &self.scratch.moe_ws.topk_weights,
                                total_tokens,
                                tc.n_routed_experts,
                                tc.num_experts_per_tok,
                                MoeScoringKind::Sigmoid,
                                tc.routed_scaling_factor,
                                tc.norm_topk_prob,
                            )?;
                            enc.flush_checkpoint()?
                        };

                        match &layer.attn {
                            AttnGpuWeights::Linear(gdp) => {
                                let enc =
                                    open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                                let attn_shared = stage_shared_linear_act(
                                    &self.device,
                                    enc,
                                    &self.scratch.attn_in,
                                    &self.scratch.shared_act_f16,
                                    &self.scratch.shared_act_row_sums,
                                    total_tokens,
                                    hidden,
                                    true,
                                )?;
                                encode_gdp_attention_batched_into(
                                    enc,
                                    &tc,
                                    gdp,
                                    &self.scratch,
                                    &lane_views,
                                    &attn_shared,
                                    lin_idx,
                                    lin_scratch,
                                    total_tokens,
                                    None,
                                )?;
                                lin_idx += 1;
                            }
                            AttnGpuWeights::Full(full) => {
                                let attn_shared = {
                                    let enc = open_active_encoder(
                                        &self.device,
                                        &mut active_enc,
                                        use_plain,
                                    )?;
                                    stage_shared_linear_act(
                                        &self.device,
                                        enc,
                                        &self.scratch.attn_in,
                                        &self.scratch.shared_act_f16,
                                        &self.scratch.shared_act_row_sums,
                                        total_tokens,
                                        hidden,
                                        full.indexer.is_some(),
                                    )?
                                };
                                execute_full_mqa_dsa_attention_batched_with_encoder(
                                    &self.device,
                                    &mut active_enc,
                                    use_plain,
                                    &self.kv_pool,
                                    full_idx,
                                    &tc,
                                    full,
                                    &self.scratch,
                                    &lane_views,
                                    &attn_shared,
                                    lin_scratch,
                                    total_tokens,
                                    self.options.dsa_micro_batch_rows,
                                    None,
                                )?;
                                full_idx += 1;
                            }
                        }

                        {
                            let ffn_inter = moe.shared_w1.out_features();
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_write_read_rmsnorm(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.attn_out,
                                None,
                                &layer.attn_wide_res.write_logit,
                                &layer.attn_wide_res.retention_logit,
                                &fwr.read_logit,
                                post_norm,
                                &self.scratch.ffn_in,
                                tc.wide_residual_max_forget,
                                tc.rms_norm_eps,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(total_tokens, ffn_inter, hidden),
                                &self.scratch.ffn_in,
                                &moe.shared_w1,
                                &self.scratch.ffn_hidden,
                                lin_scratch,
                            )?;
                            encode_clamped_squared_relu_f32(
                                enc,
                                &self.scratch.ffn_hidden,
                                total_tokens * ffn_inter,
                                tc.activation_tanh_clamp_scale,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(total_tokens, hidden, ffn_inter),
                                &self.scratch.ffn_hidden,
                                &moe.shared_w2,
                                &self.scratch.ffn_out,
                                lin_scratch,
                            )?;
                            enc.flush_nonblocking()?;
                            enc.wait_checkpoint(router_ckpt)?;
                        }

                        if let Some(prev_ep) = moe.runtime.pending_gpu_epoch.take() {
                            moe.runtime.cache.advance_completed_epoch(prev_ep);
                        }
                        let num_experts = moe.runtime.bank.num_experts;
                        let top_k = tc.num_experts_per_tok;
                        let total_assign = total_tokens * top_k;
                        read_u32_into_scratch(
                            &self.scratch.moe_ws.topk_ids,
                            total_assign,
                            &mut topk_ids_scratch,
                        );
                        moe.runtime.epoch = moe.runtime.epoch.saturating_add(1);
                        let waves = moe.runtime.cache.plan_step_waves_with_phase(
                            &topk_ids_scratch,
                            total_tokens,
                            top_k,
                            moe.runtime.epoch,
                            StepPhase::DecodeOrVerify,
                        )?;
                        if let Some(last) = waves.last() {
                            moe.runtime.epoch = last.wave_epoch;
                        }
                        let slot_count = moe.runtime.slot_count();
                        let last_wave_idx = waves.len().saturating_sub(1);
                        let mut combined_in_wave = false;
                        let mut layer_loaded = false;
                        let mut pending_wave_ckpt: Option<(FlushCheckpoint, u64)> = None;

                        for (wave_idx, wave) in waves.iter().enumerate() {
                            let slot_buf_idx = wave_idx & 1;
                            if wave.requires_fence_before_load {
                                if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                                    let enc = open_active_encoder(
                                        &self.device,
                                        &mut active_enc,
                                        use_plain,
                                    )?;
                                    enc.wait_checkpoint(ckpt)?;
                                    moe.runtime.cache.advance_completed_epoch(prev_epoch);
                                }
                            }
                            if !wave.loads.is_empty() {
                                if !layer_loaded {
                                    layer_loaded = true;
                                    loaded_moe_layers += 1;
                                }
                                let stream_res =
                                    moe.runtime.backing.slot_pool_mut().and_then(|pool| {
                                        self.io_transport
                                            .stream_bank_wave_into_pool_cached(
                                                &self.weights,
                                                &moe.runtime.bank,
                                                &wave.loads,
                                                pool,
                                                Some(&mut moe.runtime.validated_scales),
                                            )
                                            .map_err(MistralLarge5ModelError::from)
                                    });
                                if let Err(err) = stream_res {
                                    if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                                        if let Ok(enc) = open_active_encoder(
                                            &self.device,
                                            &mut active_enc,
                                            use_plain,
                                        ) {
                                            let _ = enc.wait_checkpoint(ckpt);
                                        }
                                        moe.runtime.cache.advance_completed_epoch(prev_epoch);
                                    }
                                    return Err(err);
                                }
                            }
                            let (remapped, wave_assign) =
                                wave.remap_topk_ids(&topk_ids_scratch, num_experts);
                            if wave_assign > 0 {
                                remapped_slot_ids_scratch.clear();
                                remapped_slot_ids_scratch.extend_from_slice(&remapped);
                                if let Err(err) = write_u32_slice_zero_alloc(
                                    &mut wave_slot_ids_pair[slot_buf_idx],
                                    &remapped_slot_ids_scratch,
                                ) {
                                    if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                                        if let Ok(enc) = open_active_encoder(
                                            &self.device,
                                            &mut active_enc,
                                            use_plain,
                                        ) {
                                            let _ = enc.wait_checkpoint(ckpt);
                                        }
                                        moe.runtime.cache.advance_completed_epoch(prev_epoch);
                                    }
                                    return Err(err.into());
                                }
                            }
                            if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                                let enc =
                                    open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                                enc.wait_checkpoint(ckpt)?;
                                moe.runtime.cache.advance_completed_epoch(prev_epoch);
                            }
                            if wave_assign == 0 {
                                continue;
                            }
                            let wave_ids_buf = &wave_slot_ids_pair[slot_buf_idx];
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            if waves.len() == 1 && wave_assign == total_assign {
                                dispatch_moe_single_with_ids(
                                    enc,
                                    &moe.runtime,
                                    wave_ids_buf,
                                    &self.scratch.moe_latent,
                                    &self.scratch.moe_ws,
                                    self.scratch.moe_tensor_scratch.as_ref(),
                                    &self.scratch.moe_mix,
                                    total_tokens,
                                    slot_count,
                                    top_k,
                                    tc.moe_latent_size,
                                    tc.moe_intermediate_size,
                                    activation,
                                    max_gemv_tokens,
                                    use_tensor_moe,
                                )?;
                                combined_in_wave = true;
                                moe.runtime.pending_gpu_epoch = Some(wave.wave_epoch);
                            } else {
                                dispatch_moe_single_wave(
                                    enc,
                                    &moe.runtime,
                                    wave_ids_buf,
                                    &self.scratch.moe_latent,
                                    &self.scratch.moe_ws,
                                    self.scratch.moe_tensor_scratch.as_ref(),
                                    total_tokens,
                                    slot_count,
                                    top_k,
                                    wave_assign,
                                    tc.moe_latent_size,
                                    tc.moe_intermediate_size,
                                    activation,
                                    max_gemv_tokens,
                                    use_tensor_moe,
                                )?;
                                encode_moe_scatter_wave_y(
                                    enc,
                                    wave_ids_buf,
                                    &self.scratch.moe_ws.assign_to_grouped,
                                    &self.scratch.moe_ws.expert_y,
                                    &self.scratch.wave_expert_y,
                                    total_assign,
                                    tc.moe_latent_size,
                                    false,
                                )?;
                                if wave_idx < last_wave_idx {
                                    if !waves[wave_idx + 1].requires_fence_before_load {
                                        let ckpt = enc.flush_checkpoint()?;
                                        pending_wave_ckpt = Some((ckpt, wave.wave_epoch));
                                    } else {
                                        enc.flush_and_wait()?;
                                        moe.runtime.cache.advance_completed_epoch(wave.wave_epoch);
                                    }
                                } else {
                                    encode_moe_combine_canonical(
                                        enc,
                                        &self.scratch.wave_expert_y,
                                        &self.scratch.identity_assign_to_grouped,
                                        total_tokens,
                                        tc.moe_latent_size,
                                        top_k,
                                        false,
                                        MoeCombineEpilogue::PlainOut(&self.scratch.moe_mix),
                                    )?;
                                    combined_in_wave = true;
                                    moe.runtime.pending_gpu_epoch = Some(wave.wave_epoch);
                                }
                            }
                        }

                        if !combined_in_wave {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_moe_combine_canonical(
                                enc,
                                &self.scratch.wave_expert_y,
                                &self.scratch.identity_assign_to_grouped,
                                total_tokens,
                                tc.moe_latent_size,
                                top_k,
                                false,
                                MoeCombineEpilogue::PlainOut(&self.scratch.moe_mix),
                            )?;
                        }
                        moe.runtime.sync_expert_to_slot_buf()?;
                        maybe_register_moe_pool_residency(&self.device, &mut moe.runtime);

                        {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_rmsnorm(
                                enc,
                                &self.scratch.moe_mix,
                                &moe.routed_expert_norm,
                                &self.scratch.moe_mix,
                                tc.moe_latent_size,
                                total_tokens,
                                tc.rms_norm_eps,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(total_tokens, hidden, tc.moe_latent_size),
                                &self.scratch.moe_mix,
                                &moe.routed_expert_up_proj,
                                &self.scratch.routed_out,
                                lin_scratch,
                            )?;
                            encode_wide_residual_write(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.ffn_out,
                                Some(&self.scratch.routed_out),
                                &fwr.write_logit,
                                &fwr.retention_logit,
                                tc.wide_residual_max_forget,
                            )?;
                        }
                        moe_layer_ord += 1;
                        continue;
                    }

                    let has_routed = if let FfnGpuWeights::Moe(moe) = &mut layer.ffn {
                        {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_read_rmsnorm(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &moe.shortcut_read_logit,
                                &moe.shortcut_norm,
                                &self.scratch.shortcut_in,
                                tc.rms_norm_eps,
                            )?;
                            let shortcut_shared = stage_shared_linear_act(
                                &self.device,
                                enc,
                                &self.scratch.shortcut_in,
                                &self.scratch.shortcut_act_f16,
                                &self.scratch.shortcut_act_row_sums,
                                total_tokens,
                                hidden,
                                true,
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(total_tokens, tc.n_routed_experts, hidden),
                                &self.scratch.shortcut_in,
                                &shortcut_shared,
                                &moe.gate,
                                &self.scratch.router_logits,
                                lin_scratch,
                            )?;
                            encode_gpu_linear_shared(
                                enc,
                                LinearParams::f32_out(total_tokens, tc.moe_latent_size, hidden),
                                &self.scratch.shortcut_in,
                                &shortcut_shared,
                                &moe.routed_expert_down_proj,
                                &self.scratch.moe_latent,
                                lin_scratch,
                            )?;
                            encode_moe_route_topk(
                                enc,
                                &self.scratch.router_logits,
                                Some(&moe.router_biases),
                                &self.scratch.moe_ws.topk_ids,
                                &self.scratch.moe_ws.topk_weights,
                                total_tokens,
                                tc.n_routed_experts,
                                tc.num_experts_per_tok,
                                MoeScoringKind::Sigmoid,
                                tc.routed_scaling_factor,
                                tc.norm_topk_prob,
                            )?;
                            if is_gpu_single_moe_format(moe.runtime.bank.format)
                                && moe.runtime.promoted_full
                            {
                                encode_moe_single_full_resident_into(
                                    &self.device,
                                    enc,
                                    &moe.runtime,
                                    &self.scratch.moe_latent,
                                    &self.scratch.moe_mix,
                                    &self.scratch.moe_ws,
                                    self.scratch.moe_tensor_scratch.as_ref(),
                                    total_tokens,
                                    tc.num_experts_per_tok,
                                    tc.activation_tanh_clamp_scale,
                                )?;
                            } else {
                                flush_active_encoder(&mut active_enc)?;
                                if execute_moe_routed_experts(
                                    &self.device,
                                    &self.weights,
                                    &mut self.io_transport,
                                    &mut moe.runtime,
                                    &self.scratch.moe_latent,
                                    &self.scratch.moe_mix,
                                    &self.scratch.moe_ws,
                                    self.scratch.moe_tensor_scratch.as_ref(),
                                    &mut wave_slot_ids_pair[moe_layer_ord & 1],
                                    &self.scratch.wave_expert_y,
                                    &self.scratch.identity_assign_to_grouped,
                                    &mut topk_ids_scratch,
                                    total_tokens,
                                    tc.moe_latent_size,
                                    tc.moe_intermediate_size,
                                    tc.num_experts_per_tok,
                                    tc.activation_tanh_clamp_scale,
                                    StepPhase::DecodeOrVerify,
                                )? {
                                    loaded_moe_layers += 1;
                                }
                            }
                            let enc2 =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_rmsnorm(
                                enc2,
                                &self.scratch.moe_mix,
                                &moe.routed_expert_norm,
                                &self.scratch.moe_mix,
                                tc.moe_latent_size,
                                total_tokens,
                                tc.rms_norm_eps,
                            )?;
                            encode_gpu_linear(
                                enc2,
                                LinearParams::f32_out(total_tokens, hidden, tc.moe_latent_size),
                                &self.scratch.moe_mix,
                                &moe.routed_expert_up_proj,
                                &self.scratch.routed_out,
                                lin_scratch,
                            )?;
                        }
                        moe_layer_ord += 1;
                        true
                    } else {
                        false
                    };

                    let has_attn_siblings = match &layer.attn {
                        AttnGpuWeights::Linear(_) => true,
                        AttnGpuWeights::Full(full) => full.indexer.is_some(),
                    };
                    let attn_shared = {
                        let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                        encode_wide_residual_read_rmsnorm_shared(
                            &self.device,
                            enc,
                            wr_shape,
                            &self.scratch.streams,
                            &layer.attn_wide_res.read_logit,
                            &layer.input_layernorm,
                            &self.scratch.attn_in,
                            &self.scratch.shared_act_f16,
                            &self.scratch.shared_act_row_sums,
                            tc.rms_norm_eps,
                            has_attn_siblings,
                        )?
                    };

                    match &layer.attn {
                        AttnGpuWeights::Linear(gdp) => {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_gdp_attention_batched_into(
                                enc,
                                &tc,
                                gdp,
                                &self.scratch,
                                &lane_views,
                                &attn_shared,
                                lin_idx,
                                lin_scratch,
                                total_tokens,
                                None,
                            )?;
                            lin_idx += 1;
                        }
                        AttnGpuWeights::Full(full) => {
                            execute_full_mqa_dsa_attention_batched_with_encoder(
                                &self.device,
                                &mut active_enc,
                                use_plain,
                                &self.kv_pool,
                                full_idx,
                                &tc,
                                full,
                                &self.scratch,
                                &lane_views,
                                &attn_shared,
                                lin_scratch,
                                total_tokens,
                                self.options.dsa_micro_batch_rows,
                                None,
                            )?;
                            full_idx += 1;
                        }
                    }

                    match (
                        &layer.ffn_wide_res,
                        &layer.post_attention_layernorm,
                        &layer.ffn,
                    ) {
                        (None, _, FfnGpuWeights::None) => {
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_write(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.attn_out,
                                None,
                                &layer.attn_wide_res.write_logit,
                                &layer.attn_wide_res.retention_logit,
                                tc.wide_residual_max_forget,
                            )?;
                        }
                        (Some(fwr), Some(post_norm), ffn_w) => {
                            let (w1, w2) = match ffn_w {
                                FfnGpuWeights::Dense(d) => (&d.w1, &d.w2),
                                FfnGpuWeights::Moe(m) => (&m.shared_w1, &m.shared_w2),
                                FfnGpuWeights::None => unreachable!(),
                            };
                            let ffn_inter = w1.out_features();
                            let enc =
                                open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                            encode_wide_residual_write_read_rmsnorm(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.attn_out,
                                None,
                                &layer.attn_wide_res.write_logit,
                                &layer.attn_wide_res.retention_logit,
                                &fwr.read_logit,
                                post_norm,
                                &self.scratch.ffn_in,
                                tc.wide_residual_max_forget,
                                tc.rms_norm_eps,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(total_tokens, ffn_inter, hidden),
                                &self.scratch.ffn_in,
                                w1,
                                &self.scratch.ffn_hidden,
                                lin_scratch,
                            )?;
                            encode_clamped_squared_relu_f32(
                                enc,
                                &self.scratch.ffn_hidden,
                                total_tokens * ffn_inter,
                                tc.activation_tanh_clamp_scale,
                            )?;
                            encode_gpu_linear(
                                enc,
                                LinearParams::f32_out(total_tokens, hidden, ffn_inter),
                                &self.scratch.ffn_hidden,
                                w2,
                                &self.scratch.ffn_out,
                                lin_scratch,
                            )?;
                            encode_wide_residual_write(
                                enc,
                                wr_shape,
                                &self.scratch.streams,
                                &self.scratch.ffn_out,
                                if has_routed {
                                    Some(&self.scratch.routed_out)
                                } else {
                                    None
                                },
                                &fwr.write_logit,
                                &fwr.retention_logit,
                                tc.wide_residual_max_forget,
                            )?;
                        }
                        _ => {
                            return Err(MistralLarge5ModelError::InvalidInput(format!(
                                "inconsistent FFN metadata at layer {l}"
                            )))
                        }
                    }
                }

                let enc = open_active_encoder(&self.device, &mut active_enc, use_plain)?;
                encode_batched_final_head(enc, lanes, &self.scratch)?;
                Ok(())
            })();

            let flush_res = flush_active_encoder(&mut active_enc);
            self.scratch.topk_ids_scratch = topk_ids_scratch;
            self.scratch.remapped_slot_ids_scratch = remapped_slot_ids_scratch;
            body_res?;
            flush_res?;
            for lane in lanes.iter_mut() {
                lane.session.pending_gdp_rollback = None;
            }
            for layer in &mut self.layers {
                if let FfnGpuWeights::Moe(m) = &mut layer.ffn {
                    if let Some(ep) = m.runtime.pending_gpu_epoch.take() {
                        m.runtime.cache.advance_completed_epoch(ep);
                    }
                }
            }
            if !all_promoted {
                // Optimistic 1-CB (`can_resume_1cb`) handles `<= 1` missed layer in `<= 2` CBs;
                // when `>= 2` layers miss, the Stage A/B/C overlapped streamer hides NVMe I/O
                // behind Attention + Shared FFN without predicated re-launches.
                if misses_in_step + loaded_moe_layers <= 1 {
                    self.warm_hit_streak = self.warm_hit_streak.saturating_add(1);
                } else {
                    self.warm_hit_streak = 0;
                }
            }
        }

        self.last_step_used_optimistic_1cb =
            can_optimistic_1cb && !used_fallback && misses_in_step == 0;

        // Advance lane positions, keep `session.mtp` synchronized for non-verify lanes,
        // and unpack per-lane greedy tokens / logits.
        let num_lanes = lanes.len();
        for (i, lane) in lanes.iter_mut().enumerate() {
            lane.session.position = pre_positions[i] + lane.tokens.len();
            if !lane.capture_mtp_h_gpu {
                if let Some(ms) = &mut lane.session.mtp {
                    let gpu_len = ms.pending_h_gpu_len;
                    if gpu_len > 0 {
                        let gpu_ph = read_f32_buf_at(&ms.pending_h_gpu, 0, gpu_len * hidden)?;
                        ms.pending_hiddens.extend_from_slice(&gpu_ph);
                        ms.pending_h_gpu_len = 0;
                    }
                    if ms.last_target_h_on_gpu {
                        let gpu_lh = read_f32_buf_at(&ms.pending_h_gpu, gpu_len * hidden, hidden)?;
                        ms.last_target_h = Some(gpu_lh);
                        ms.last_target_h_on_gpu = false;
                    }
                    let chunk_h = read_f32_buf_at(
                        &self.scratch.final_hidden,
                        row_offsets[i] * hidden,
                        lane.tokens.len() * hidden,
                    )?;
                    for (t, &tok) in lane.tokens.iter().enumerate() {
                        if let Some(prev_h) = ms.last_target_h.take() {
                            ms.pending_tokens.push(tok);
                            ms.pending_hiddens.extend_from_slice(&prev_h);
                        }
                        ms.last_target_h = Some(chunk_h[t * hidden..(t + 1) * hidden].to_vec());
                    }
                }
            }
        }
        self.routed_tokens_total = self.routed_tokens_total.saturating_add(total_tokens as u64);

        let mut lane_greedy_tokens = vec![Vec::new(); num_lanes];
        let mut lane_logits = vec![Vec::new(); num_lanes];
        match logit_mode {
            BatchedLogitMode::GreedyAllRows => {
                let ids = read_u32_buf(&self.scratch.greedy_ids_buf, total_tokens)?;
                for (i, lane) in lanes.iter().enumerate() {
                    let off = row_offsets[i];
                    lane_greedy_tokens[i] = ids[off..off + lane.tokens.len()].to_vec();
                }
            }
            BatchedLogitMode::GreedyLastRowPerLane => {
                let ids = read_u32_buf(&self.scratch.greedy_ids_buf, num_lanes)?;
                for (i, &id) in ids.iter().enumerate() {
                    lane_greedy_tokens[i] = vec![id];
                }
            }
            BatchedLogitMode::AllRows => {
                let all = read_f32_buf(&self.scratch.logits_buf, total_tokens * tc.vocab_size)?;
                for (i, lane) in lanes.iter().enumerate() {
                    let off = row_offsets[i] * tc.vocab_size;
                    let len = lane.tokens.len() * tc.vocab_size;
                    lane_logits[i] = all[off..off + len].to_vec();
                }
            }
            BatchedLogitMode::LastRowPerLane => {
                let all = read_f32_buf(&self.scratch.logits_buf, num_lanes * tc.vocab_size)?;
                for (i, dst) in lane_logits.iter_mut().enumerate() {
                    let off = i * tc.vocab_size;
                    *dst = all[off..off + tc.vocab_size].to_vec();
                }
            }
            BatchedLogitMode::GpuOnlyAllRows | BatchedLogitMode::GpuOnlyLastRowPerLane => {}
        }

        Ok(MistralBatchedStepOut {
            lane_greedy_tokens,
            lane_logits,
        })
    }

    /// Commit or roll back one lane's KV pages, deferred GPU GDP state (`TreeNonDestructive`),
    /// and GPU-resident MTP pending hidden states after [`Self::forward_lanes_batched`].
    pub fn finalize_batched_mtp_verify_lane(
        &self,
        session: &mut MistralLarge5SessionState,
        pre_position: usize,
        verify_tokens: &[u32],
        keep: usize,
    ) -> Result<(), MistralLarge5ModelError> {
        let keep = keep.clamp(1, verify_tokens.len());
        if !session.gdp_states.is_empty() && verify_tokens.len() > 1 {
            session.pending_gdp_rollback = Some(PendingGdpCommit {
                conv_snap_idx: keep,
                state_snap_idx: keep - 1,
            });
        }
        if keep < verify_tokens.len() {
            let kept_pos = pre_position + keep;
            session
                .kv_pages
                .truncate(kept_pos.div_ceil(session.page_size));
            sync_page_table_buf(&mut session.page_table_buf, &session.kv_pages)?;
            session.position = kept_pos;
        }
        if let Some(ms) = &mut session.mtp {
            if ms.pending_tokens.is_empty()
                && ms.pending_hiddens.is_empty()
                && ms.last_target_h.is_none()
                && !ms.last_target_h_on_gpu
                && ms.pending_h_gpu_len == 0
                && verify_tokens.len() <= MTP_PENDING_H_GPU_CAP_ROWS
            {
                ms.pending_tokens.extend_from_slice(&verify_tokens[1..keep]);
                ms.pending_h_gpu_len = keep - 1;
                ms.last_target_h_on_gpu = true;
            }
        }
        Ok(())
    }

    /// Compute exact teacher-forced negative log-likelihood and perplexity over `tokens`
    /// (`genie eval-ppl` helper) in bounded `O(1)` host memory (`<= 64 MiB` logits per chunk).
    pub fn eval_nll(
        &mut self,
        tokens: &[u32],
    ) -> Result<PerplexityReport, MistralLarge5ModelError> {
        if tokens.len() < 2 {
            return Err(MistralLarge5ModelError::InvalidInput(
                "eval_nll requires at least 2 tokens".to_string(),
            ));
        }
        let mut session = self.new_session()?;
        let vocab = self.config.text_config.vocab_size;
        let max_logit_rows = (EVAL_NLL_MAX_LOGITS_BYTES / (vocab * size_of::<f32>())).max(1);
        let chunk_cap = self.scratch.max_batch.min(max_logit_rows).max(1);

        let total_targets = tokens.len() - 1;
        let mut total_nll = 0.0f64;
        let mut start = 0usize;
        while start < total_targets {
            let end = (start + chunk_cap).min(total_targets);
            let input_chunk = &tokens[start..end];
            let target_chunk = &tokens[start + 1..end + 1];
            let out = self.forward_tokens(
                &mut session,
                input_chunk,
                LogitMode::AllRows,
                &[],
                None,
                false,
            )?;

            for (i, &target) in target_chunk.iter().enumerate() {
                let row = &out.logits[i * vocab..(i + 1) * vocab];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if !max_l.is_finite() {
                    return Err(MistralLarge5ModelError::InvalidInput(format!(
                        "non-finite logit at eval_nll position {}",
                        start + i
                    )));
                }
                let sum_exp: f64 = row
                    .iter()
                    .map(|&v| (f64::from(v) - f64::from(max_l)).exp())
                    .sum();
                let log_prob = f64::from(row[target as usize]) - f64::from(max_l) - sum_exp.ln();
                total_nll += -log_prob;
            }
            start = end;
        }
        let mean_nll = total_nll / (total_targets as f64);
        Ok(PerplexityReport {
            token_count: total_targets,
            total_nll,
            mean_nll,
            perplexity: mean_nll.exp(),
        })
    }
}

// ---------------------------------------------------------------------------
// Internal Execution Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum MtpHiddenSource<'a> {
    Host(&'a [f32]),
    GpuRows { buf: &'a Buffer, row_offset: usize },
    GpuFinalHiddenRow0,
}

enum SharedLinearAct {
    F32Only,
    RawF16(RawF16Act),
    SkinnyF16(SkinnyF16Act),
}

fn resolve_planned_gdp_snap_slots(
    cfg: &MistralLarge5Config,
    options: &MistralLarge5RuntimeOptions,
) -> usize {
    if options.preallocate_gdp_snap_slots > 0 {
        options.preallocate_gdp_snap_slots
    } else if options.reserve_native_mtp {
        cfg.mtp_depth().max(1).saturating_add(2)
    } else if options.planned_speculator_bytes > 0 {
        9
    } else {
        0
    }
}

fn encode_pending_gdp_rollback_into(
    enc: &Encoder<'_>,
    tc: &crate::config::MistralLarge5TextConfig,
    session: &MistralLarge5SessionState,
    commit: PendingGdpCommit,
) -> Result<(), MistralLarge5ModelError> {
    let conv_elems = tc.gdp_conv_history_elems_per_layer();
    let state_elems = tc.gdp_state_elems_per_layer();
    for lin_idx in 0..session.gdp_states.len() {
        if conv_elems > 0 {
            encode_gdp_commit_state(
                enc,
                &session.gdp_conv_snaps[lin_idx],
                &session.gdp_conv_histories[lin_idx],
                conv_elems,
                conv_elems,
                commit.conv_snap_idx,
            )?;
        }
        encode_gdp_commit_state(
            enc,
            &session.gdp_state_snaps[lin_idx],
            &session.gdp_states[lin_idx],
            state_elems,
            state_elems,
            commit.state_snap_idx,
        )?;
    }
    Ok(())
}

fn materialize_mtp_gpu_hiddens_to_host(
    session: &mut MistralLarge5SessionState,
    hidden: usize,
) -> Result<(), MistralLarge5ModelError> {
    let Some(ms) = &mut session.mtp else {
        return Ok(());
    };
    if ms.pending_h_gpu_len == 0 && !ms.last_target_h_on_gpu {
        return Ok(());
    }
    if ms.pending_h_gpu_len > 0 {
        let rows = read_f32_buf_at(&ms.pending_h_gpu, 0, ms.pending_h_gpu_len * hidden)?;
        ms.pending_hiddens.extend_from_slice(&rows);
    }
    if ms.last_target_h_on_gpu {
        let last = read_f32_buf_at(&ms.pending_h_gpu, ms.pending_h_gpu_len * hidden, hidden)?;
        ms.last_target_h = Some(last);
    }
    ms.pending_h_gpu_len = 0;
    ms.last_target_h_on_gpu = false;
    Ok(())
}

/// Pre-convert a normalized `[rows, cols]` FP32 activation buffer once for
/// sibling linear projections when `rows in 2..=8`:
/// - `HardwareTier::TensorOps` (Apple10): stages `RawF16Act` once (`encode_f32_to_f16_into`),
///   eliminating duplicate `f32_to_f16` dispatches across sibling quantized projections.
/// - `HardwareTier::HalfMma` (Apple8): stages `SkinnyF16Act` once
///   (`encode_skinny_f32_to_f16_rowsums_into`) for sibling `Q8G64` / `Q4G64` projections
///   (and ready for `Q6SkinnyF16`).
#[allow(clippy::too_many_arguments)]
fn stage_shared_linear_act(
    device: &Device,
    enc: &Encoder<'_>,
    input_f32: &Buffer,
    shared_f16_buf: &Buffer,
    shared_row_sums_buf: &Buffer,
    rows: usize,
    cols: usize,
    has_multiple_siblings: bool,
) -> Result<SharedLinearAct, MistralLarge5ModelError> {
    if !has_multiple_siblings
        || !(2..=SHARED_SIBLING_MAX_ROWS).contains(&rows)
        || !cols.is_multiple_of(QUANT_GROUP_64)
    {
        return Ok(SharedLinearAct::F32Only);
    }
    match HardwareTier::from_device(device) {
        HardwareTier::TensorOps => {
            let needed_f16 = q4_tensor_padded_rows(rows) * cols * size_of::<u16>();
            if device
                .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                .is_some()
                && shared_f16_buf.len() >= needed_f16
            {
                let act = encode_f32_to_f16_into(enc, input_f32, shared_f16_buf, rows, cols)?;
                return Ok(SharedLinearAct::RawF16(act));
            }
        }
        HardwareTier::HalfMma => {
            let needed_f16 = skinny_padded_rows(rows) * cols * size_of::<u16>();
            let needed_sums = skinny_row_sums_bytes(cols);
            if (device.supports_q8_skinny_f16()
                || device.supports_q6_skinny_f16()
                || device.supports_skinny_qmm())
                && device
                    .max_threads_per_threadgroup(SKINNY_F32_TO_F16_ROWSUMS_KERNEL)
                    .is_some()
                && shared_f16_buf.len() >= needed_f16
                && shared_row_sums_buf.len() >= needed_sums
            {
                let act = encode_skinny_f32_to_f16_rowsums_into(
                    enc,
                    rows,
                    cols,
                    input_f32,
                    shared_f16_buf,
                    shared_row_sums_buf,
                )?;
                return Ok(SharedLinearAct::SkinnyF16(act));
            }
        }
        HardwareTier::BaselineMma => {}
    }
    Ok(SharedLinearAct::F32Only)
}

/// Fused wide-residual read + RMSNorm + optional shared FP16 activation staging:
/// on Apple10 (`TensorOps`, `rows in 2..=8`) invokes `wide_residual_read_rmsnorm_to_f16`
/// directly (1 dispatch instead of 2); on Apple8 (`HalfMma`) runs `wide_residual_read_rmsnorm`
/// + `encode_skinny_f32_to_f16_rowsums_into` once for sibling `Q6G64`/`Q8G64` projections.
#[allow(clippy::too_many_arguments)]
fn encode_wide_residual_read_rmsnorm_shared(
    device: &Device,
    enc: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    read_logit: &Buffer,
    norm_weight: &Buffer,
    out_f32: &Buffer,
    shared_f16_buf: &Buffer,
    shared_row_sums_buf: &Buffer,
    eps: f32,
    has_multiple_siblings: bool,
) -> Result<SharedLinearAct, MistralLarge5ModelError> {
    if has_multiple_siblings
        && (2..=SHARED_SIBLING_MAX_ROWS).contains(&shape.tokens)
        && shape.hidden_size.is_multiple_of(QUANT_GROUP_64)
        && HardwareTier::from_device(device) == HardwareTier::TensorOps
        && device
            .max_threads_per_threadgroup(WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL)
            .is_some()
        && shared_f16_buf.len()
            >= q4_tensor_padded_rows(shape.tokens) * shape.hidden_size * size_of::<u16>()
    {
        let raw = encode_wide_residual_read_rmsnorm_to_f16(
            enc,
            shape,
            streams,
            read_logit,
            norm_weight,
            out_f32,
            shared_f16_buf,
            eps,
        )?;
        return Ok(SharedLinearAct::RawF16(raw));
    }
    encode_wide_residual_read_rmsnorm(enc, shape, streams, read_logit, norm_weight, out_f32, eps)?;
    if has_multiple_siblings
        && (2..=SHARED_SIBLING_MAX_ROWS).contains(&shape.tokens)
        && shape.hidden_size.is_multiple_of(QUANT_GROUP_64)
    {
        // `stage_shared_linear_act` reads `out_f32` just written by
        // `encode_wide_residual_read_rmsnorm`; guard the RAW dependency in case
        // this helper is invoked inside `Encoder::with_concurrent` (no-op in serial mode).
        enc.memory_barrier_buffers();
    }
    stage_shared_linear_act(
        device,
        enc,
        out_f32,
        shared_f16_buf,
        shared_row_sums_buf,
        shape.tokens,
        shape.hidden_size,
        has_multiple_siblings,
    )
}

/// Concurrent pre-wave pair of `(attn, shortcut)` wide-residual reads + RMSNorms +
/// optional shared FP16 staging into disjoint buffers.
///
/// On Apple10 (`TensorOps`, `rows in 2..=8`), both sides execute a single fused
/// `wide_residual_read_rmsnorm_to_f16` dispatch concurrently (zero intra-wave barrier).
/// On Apple8 (`HalfMma`, `rows in 2..=8`), both `wide_residual_read_rmsnorm` dispatches
/// run concurrently, separated by ONE `memory_barrier_buffers()` from the concurrent
/// `stage_shared_linear_act` (`SkinnyF16`) dispatches that read `attn_in` / `shortcut_in`.
#[allow(clippy::too_many_arguments)]
fn encode_concurrent_pre_wave_wide_residual_pair(
    device: &Device,
    enc: &Encoder<'_>,
    shape: WideResidualShape,
    streams: &Buffer,
    attn_read_logit: &Buffer,
    attn_norm_weight: &Buffer,
    attn_out_f32: &Buffer,
    attn_shared_f16: &Buffer,
    attn_shared_row_sums: &Buffer,
    attn_has_siblings: bool,
    shortcut_read_logit: &Buffer,
    shortcut_norm_weight: &Buffer,
    shortcut_out_f32: &Buffer,
    shortcut_shared_f16: &Buffer,
    shortcut_shared_row_sums: &Buffer,
    shortcut_has_siblings: bool,
    eps: f32,
) -> Result<(SharedLinearAct, SharedLinearAct), MistralLarge5ModelError> {
    let can_fused_f16 = (2..=SHARED_SIBLING_MAX_ROWS).contains(&shape.tokens)
        && shape.hidden_size.is_multiple_of(QUANT_GROUP_64)
        && HardwareTier::from_device(device) == HardwareTier::TensorOps
        && device
            .max_threads_per_threadgroup(WIDE_RESIDUAL_READ_RMSNORM_TO_F16_KERNEL)
            .is_some();
    let needed_fused_f16 =
        q4_tensor_padded_rows(shape.tokens) * shape.hidden_size * size_of::<u16>();
    let attn_fused =
        can_fused_f16 && attn_has_siblings && attn_shared_f16.len() >= needed_fused_f16;
    let sc_fused =
        can_fused_f16 && shortcut_has_siblings && shortcut_shared_f16.len() >= needed_fused_f16;

    let attn_pre = if attn_fused {
        Some(SharedLinearAct::RawF16(
            encode_wide_residual_read_rmsnorm_to_f16(
                enc,
                shape,
                streams,
                attn_read_logit,
                attn_norm_weight,
                attn_out_f32,
                attn_shared_f16,
                eps,
            )?,
        ))
    } else {
        encode_wide_residual_read_rmsnorm(
            enc,
            shape,
            streams,
            attn_read_logit,
            attn_norm_weight,
            attn_out_f32,
            eps,
        )?;
        None
    };

    let sc_pre = if sc_fused {
        Some(SharedLinearAct::RawF16(
            encode_wide_residual_read_rmsnorm_to_f16(
                enc,
                shape,
                streams,
                shortcut_read_logit,
                shortcut_norm_weight,
                shortcut_out_f32,
                shortcut_shared_f16,
                eps,
            )?,
        ))
    } else {
        encode_wide_residual_read_rmsnorm(
            enc,
            shape,
            streams,
            shortcut_read_logit,
            shortcut_norm_weight,
            shortcut_out_f32,
            eps,
        )?;
        None
    };

    let need_stage_attn = attn_pre.is_none() && attn_has_siblings;
    let need_stage_sc = sc_pre.is_none() && shortcut_has_siblings;
    if (need_stage_attn || need_stage_sc)
        && (2..=SHARED_SIBLING_MAX_ROWS).contains(&shape.tokens)
        && shape.hidden_size.is_multiple_of(QUANT_GROUP_64)
    {
        enc.memory_barrier_buffers();
    }

    let attn_shared = match attn_pre {
        Some(act) => act,
        None => stage_shared_linear_act(
            device,
            enc,
            attn_out_f32,
            attn_shared_f16,
            attn_shared_row_sums,
            shape.tokens,
            shape.hidden_size,
            attn_has_siblings,
        )?,
    };
    let sc_shared = match sc_pre {
        Some(act) => act,
        None => stage_shared_linear_act(
            device,
            enc,
            shortcut_out_f32,
            shortcut_shared_f16,
            shortcut_shared_row_sums,
            shape.tokens,
            shape.hidden_size,
            shortcut_has_siblings,
        )?,
    };
    Ok((attn_shared, sc_shared))
}

/// Dispatch a linear projection reusing a staged [`SharedLinearAct`] whenever
/// the weight format and hardware tier support it, falling back cleanly to
/// `encode_linear` on FP32 otherwise.
fn encode_linear_shared(
    enc: &Encoder<'_>,
    params: LinearParams,
    input_f32: &Buffer,
    shared: &SharedLinearAct,
    weight: LinearWeight<'_>,
    out: &Buffer,
    lin_scratch: LinearScratch<'_>,
) -> Result<(), MistralLarge5ModelError> {
    let format = weight.format();
    match shared {
        SharedLinearAct::RawF16(raw) => {
            let supports_raw_f16 = match format {
                WeightFormat::Q4G64 => enc.supports_tensor_matmul(),
                WeightFormat::Q5G64 => enc.supports_q5_tensor_matmul(),
                WeightFormat::Q6G64 => enc.supports_q6_tensor_matmul(),
                WeightFormat::Q8G64 => enc.supports_q8_tensor_matmul(),
                _ => false,
            };
            if supports_raw_f16 && raw.rows() == params.rows && raw.cols() == params.in_features {
                encode_linear_typed(
                    enc,
                    params,
                    LinearInput::RawF16(raw.clone()),
                    weight,
                    out,
                    lin_scratch,
                )?;
                return Ok(());
            }
        }
        SharedLinearAct::SkinnyF16(skinny) => {
            let supports_skinny = match format {
                WeightFormat::Q8G64 => enc.device().supports_q8_skinny_f16(),
                WeightFormat::Q6G64 => enc.device().supports_q6_skinny_f16(),
                WeightFormat::Q4G64 => enc.device().supports_skinny_qmm(),
                _ => false,
            };
            if supports_skinny
                && skinny.rows() == params.rows
                && skinny.cols() == params.in_features
            {
                encode_linear_typed(
                    enc,
                    params,
                    LinearInput::SkinnyF16(skinny.clone()),
                    weight,
                    out,
                    lin_scratch,
                )?;
                return Ok(());
            }
        }
        SharedLinearAct::F32Only => {}
    }
    encode_linear(enc, params, input_f32, weight, out, lin_scratch)?;
    Ok(())
}

/// Dispatch any [`GpuLinearWeight`] (including zero-copy `Ggml`) on FP32 activations.
fn encode_gpu_linear(
    enc: &Encoder<'_>,
    params: LinearParams,
    input_f32: &Buffer,
    weight: &GpuLinearWeight,
    out: &Buffer,
    lin_scratch: LinearScratch<'_>,
) -> Result<(), MistralLarge5ModelError> {
    weight.encode(enc, params, input_f32, out, lin_scratch)?;
    Ok(())
}

/// Dispatch any [`GpuLinearWeight`], reusing `SharedLinearAct` for non-GGML weights and
/// routing `Ggml` directly through `encode_ggml_linear`.
fn encode_gpu_linear_shared(
    enc: &Encoder<'_>,
    params: LinearParams,
    input_f32: &Buffer,
    shared: &SharedLinearAct,
    weight: &GpuLinearWeight,
    out: &Buffer,
    lin_scratch: LinearScratch<'_>,
) -> Result<(), MistralLarge5ModelError> {
    if weight.is_ggml() {
        weight.encode(enc, params, input_f32, out, lin_scratch)?;
        return Ok(());
    }
    encode_linear_shared(
        enc,
        params,
        input_f32,
        shared,
        weight.as_linear_weight(),
        out,
        lin_scratch,
    )
}

/// Compute per-expert indirect GEMV tile counts for `encode_moe_route_remap_plan_e512_ws`.
fn single_moe_gemv_tiles(
    format: ExpertBankFormat,
    num_tokens: usize,
    moe_intermediate_size: usize,
    moe_latent_size: usize,
) -> (usize, usize) {
    match format {
        ExpertBankFormat::Ggml { .. } => (
            ggml_moe_gemv_tiles_per_expert(moe_intermediate_size),
            ggml_moe_gemv_tiles_per_expert(moe_latent_size),
        ),
        _ => (
            moe_mxfp4_w1_tiles_per_expert(num_tokens, moe_intermediate_size),
            moe_mxfp4_w2_combine_tiles_per_expert(moe_latent_size),
        ),
    }
}

/// `O(1)`-dispatch GPU transpose `[T, S, H, D] -> [T, H, S, D]` for GGUF split GDP
/// `attn_k` / `attn_v` / `ssm_beta` projections:
/// - `T == 1`: 1 dispatch (`transpose_tgd_to_gtd_f32(S, H, D)`)
/// - `T > 1`: 2 dispatches (`transpose_tgd_to_gtd_f32(T*S, H, D)` -> `transpose_gtd_to_tgd_f32(T, H, S*D)`).
#[allow(clippy::too_many_arguments)]
fn encode_transpose_tshd_to_thsd(
    enc: &Encoder<'_>,
    tokens: usize,
    steps: usize,
    heads: usize,
    dim: usize,
    src: &Buffer,
    tmp: &Buffer,
    dst: &Buffer,
) -> Result<(), MistralLarge5ModelError> {
    if tokens == 1 {
        encode_transpose_tgd_to_gtd_f32(enc, steps, heads, dim, src, dst)?;
    } else {
        encode_transpose_tgd_to_gtd_f32(enc, tokens * steps, heads, dim, src, tmp)?;
        encode_transpose_gtd_to_tgd_f32(enc, tokens, heads, steps * dim, tmp, dst)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum GdpExecMode<'a> {
    Normal,
    RecordSequentialSnaps,
    TreeNonDestructive(&'a [i32]),
}

fn validate_conv1d_weight_shape(
    name: &str,
    shape: &[usize],
    channels: usize,
    kernel_size: usize,
) -> Result<(), MistralLarge5ModelError> {
    let valid = shape == [channels, kernel_size, 1]
        || shape == [channels, 1, kernel_size]
        || shape == [channels, kernel_size];
    if !valid {
        return Err(MistralLarge5ModelError::InvalidInput(format!(
            "conv1d weight '{name}' has invalid shape {shape:?}; expected [{channels}, {kernel_size}, 1], [{channels}, 1, {kernel_size}], or [{channels}, {kernel_size}]"
        )));
    }
    Ok(())
}

fn next_dsa_capacity(needed: usize, page_size: usize, max_context: usize) -> usize {
    let min_cap = page_size.max(1);
    let rounded = needed
        .max(min_cap)
        .checked_next_power_of_two()
        .unwrap_or(max_context);
    let aligned = rounded.div_ceil(min_cap) * min_cap;
    aligned.min(max_context).max(needed)
}

#[allow(clippy::too_many_arguments)]
fn ensure_dsa_k_caches_capacity(
    device: &Device,
    caches: &mut Vec<Buffer>,
    cap_tokens: &mut usize,
    full_count: usize,
    live_tokens: usize,
    needed_tokens: usize,
    max_context: usize,
    index_head_dim: usize,
    page_size: usize,
) -> Result<(), MistralLarge5ModelError> {
    if full_count == 0 || (caches.len() == full_count && *cap_tokens >= needed_tokens) {
        return Ok(());
    }
    let new_cap = next_dsa_capacity(needed_tokens, page_size, max_context);
    let row_bytes = index_head_dim * size_of::<u16>();
    let new_bytes = new_cap * row_bytes;
    let mut fresh = Vec::with_capacity(full_count);
    for _ in 0..full_count {
        fresh.push(device.buffer(new_bytes)?);
    }
    let copy_bytes = live_tokens * row_bytes;
    if copy_bytes > 0 && caches.len() == full_count {
        let pairs: Vec<(&Buffer, &Buffer, usize)> = caches
            .iter()
            .zip(fresh.iter())
            .map(|(src, dst)| (src, dst, copy_bytes))
            .collect();
        device.copy_many(&pairs)?;
    }
    *caches = fresh;
    *cap_tokens = new_cap;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ensure_mtp_dsa_k_capacity(
    device: &Device,
    cache: &mut Option<Buffer>,
    cap_tokens: &mut usize,
    live_tokens: usize,
    needed_tokens: usize,
    max_context: usize,
    index_head_dim: usize,
    page_size: usize,
) -> Result<(), MistralLarge5ModelError> {
    if cache.is_some() && *cap_tokens >= needed_tokens {
        return Ok(());
    }
    let new_cap = next_dsa_capacity(needed_tokens, page_size, max_context);
    let row_bytes = index_head_dim * size_of::<u16>();
    let fresh = device.buffer(new_cap * row_bytes)?;
    let copy_bytes = live_tokens * row_bytes;
    if copy_bytes > 0 {
        if let Some(old) = cache.as_ref() {
            let _ = device.copy(old, &fresh, copy_bytes)?;
        }
    }
    *cache = Some(fresh);
    *cap_tokens = new_cap;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ensure_gdp_snap_capacity(
    device: &Device,
    conv_snaps: &mut Vec<Buffer>,
    state_snaps: &mut Vec<Buffer>,
    cap_slots: &mut usize,
    lin_count: usize,
    conv_elems: usize,
    state_elems: usize,
    needed_slots: usize,
) -> Result<(), MistralLarge5ModelError> {
    if lin_count == 0
        || (conv_snaps.len() == lin_count
            && state_snaps.len() == lin_count
            && *cap_slots >= needed_slots)
    {
        return Ok(());
    }
    let new_slots = needed_slots.max(4);
    // Pad by `+ 1` slot so 3-band split-GDP conv1d snapshot slices at `ch_off * past * 4`
    // always satisfy `snap.len() >= (tokens + 1) * snap_stride * 4` for every band.
    let conv_bytes = (conv_elems.max(1) * (new_slots + 1)) * size_of::<f32>();
    let state_bytes = (state_elems * new_slots) * size_of::<f32>();
    conv_snaps.clear();
    state_snaps.clear();
    for _ in 0..lin_count {
        conv_snaps.push(device.buffer(conv_bytes)?);
        state_snaps.push(device.buffer(state_bytes)?);
    }
    *cap_slots = new_slots;
    Ok(())
}

fn resolve_shared_expert_intermediate(
    weights: &MistralLarge5Weights,
    w1_base: &str,
    tc: &crate::config::MistralLarge5TextConfig,
) -> Result<usize, MistralLarge5ModelError> {
    let key = format!("{w1_base}.weight");
    let meta = weights.tensor(&key)?;
    if meta.shape.len() != 2 {
        return Err(MistralLarge5ModelError::InvalidInput(format!(
            "tensor '{key}' must be 2D, got {:?}",
            meta.shape
        )));
    }
    let out_features = meta.shape[0];
    let expected_moe = tc
        .moe_intermediate_size
        .saturating_mul(tc.n_shared_experts.max(1));
    if out_features == expected_moe || out_features == tc.intermediate_size {
        Ok(out_features)
    } else {
        Err(MistralLarge5ModelError::InvalidInput(format!(
            "tensor '{key}' out_features ({out_features}) matches neither moe_intermediate_size * n_shared_experts ({expected_moe}) nor intermediate_size ({})",
            tc.intermediate_size
        )))
    }
}

fn upload_dsa_indexer_opt(
    uploader: &mut MappedMistralLarge5Weights<'_>,
    weights: &MistralLarge5Weights,
    ibase: &str,
    tc: &crate::config::MistralLarge5TextConfig,
) -> Result<Option<DsaIndexerGpuWeights>, MistralLarge5ModelError> {
    if !weights.has_tensor(&format!("{ibase}.wq_b.weight")) {
        return Ok(None);
    }
    let wq_b = uploader.upload_linear(
        &format!("{ibase}.wq_b"),
        tc.index_n_heads * tc.index_head_dim,
        tc.hidden_size,
    )?;
    let wk = uploader.upload_linear(&format!("{ibase}.wk"), tc.index_head_dim, tc.hidden_size)?;
    let weights_proj = uploader.upload_linear(
        &format!("{ibase}.weights_proj"),
        tc.index_n_heads,
        tc.hidden_size,
    )?;
    let q_input_norm_w =
        uploader.upload_f32_tensor(&format!("{ibase}.q_input_norm.weight"), tc.hidden_size)?;
    let q_input_norm_b =
        uploader.upload_f32_tensor(&format!("{ibase}.q_input_norm.bias"), tc.hidden_size)?;
    let k_norm_w =
        uploader.upload_f32_tensor(&format!("{ibase}.k_norm.weight"), tc.index_head_dim)?;
    let k_norm_b =
        uploader.upload_f32_tensor(&format!("{ibase}.k_norm.bias"), tc.index_head_dim)?;
    Ok(Some(DsaIndexerGpuWeights {
        wq_b,
        wk,
        weights_proj,
        q_input_norm_w,
        q_input_norm_b,
        k_norm_w,
        k_norm_b,
    }))
}

fn init_moe_layer_runtime(
    device: &Device,
    uploader: &mut MappedMistralLarge5Weights<'_>,
    bank: ExpertBankSpans,
    slot_count: usize,
    force_resident: bool,
) -> Result<MoeLayerRuntime, MistralLarge5ModelError> {
    let precision = bank
        .format
        .slot_precision(bank.latent_size, bank.moe_intermediate_size)?;
    let slot_count = slot_count.clamp(1, bank.num_experts);
    let backing = if slot_count < bank.num_experts {
        MoePoolBackingPolicy::BoundedStreamed
    } else {
        MoePoolBackingPolicy::DemandPagedIdentity
    };
    let mut slot_pool =
        MoeLayerSlotPool::allocate_single_with_backing(device, slot_count, precision, backing)?;
    let mut cache = MoeLayerCache::new(bank.num_experts, slot_count)?;
    let mut promoted_full = false;
    let mut residency_registered = false;

    if force_resident {
        if uploader.stream_full_bank_into_pool(&bank, &mut slot_pool)? {
            for eid in 0..bank.num_experts {
                let _ = cache.seed_probation(eid as u32)?;
            }
        } else {
            for eid in 0..bank.num_experts {
                uploader.stream_expert_into_slot(&bank, eid, &mut slot_pool, eid)?;
                let _ = cache.seed_probation(eid as u32)?;
            }
        }
        slot_pool.include_in_residency(device);
        promoted_full = true;
        residency_registered = true;
    } else if backing == MoePoolBackingPolicy::BoundedStreamed
        && metal::os::vm_pressure_level().unwrap_or(1) == 1
    {
        // Register bounded native `MTLDevice::newBuffer` pools once in `MTLResidencySet`
        // so neither cold multi-CB streaming nor warm 1-CB optimistic decode pays
        // per-CB IOGPU re-wiring across ~20 GiB of expert slots.
        slot_pool.include_in_residency(device);
        residency_registered = true;
    }

    let expert_to_slot_host = cache.slot_table().to_vec();
    let expert_to_slot_bytes: Vec<u8> = expert_to_slot_host
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let expert_to_slot_buf = device.buffer_from_bytes(&expert_to_slot_bytes)?;

    Ok(MoeLayerRuntime {
        bank,
        backing: MoePoolBacking::SlotPool(Box::new(slot_pool)),
        cache,
        expert_to_slot_buf,
        expert_to_slot_host,
        promoted_full,
        residency_registered,
        epoch: 0,
        pending_gpu_epoch: None,
        validated_scales: [0u64; 8],
    })
}

/// Initialize one GGML 2-matrix MoE layer runtime:
/// - FullResident + zero-copy mapped shards -> `MoePoolBacking::ZeroCopyGgml` (`0 B` duplicate allocation!)
/// - Streamed or unmapped fallback -> 2-matrix `SingleRaw` `MoeLayerSlotPool`.
fn init_ggml_moe_layer_runtime(
    device: &Device,
    weights: &MistralLarge5Weights,
    io_transport: &mut PersistentWeightTransport,
    shard_buffers: &[Option<Buffer>],
    bank: ExpertBankSpans,
    slot_count: usize,
    prefer_full_resident: bool,
) -> Result<MoeLayerRuntime, MistralLarge5ModelError> {
    let ExpertBankFormat::Ggml {
        up_format,
        down_format,
    } = bank.format
    else {
        return Err(MistralLarge5ModelError::InvalidInput(format!(
            "init_ggml_moe_layer_runtime expected ExpertBankFormat::Ggml, got {:?}",
            bank.format
        )));
    };
    let slot_count = slot_count.clamp(1, bank.num_experts);
    let up_sb = shard_buffers
        .get(bank.w1.weight_shard)
        .and_then(Option::as_ref);
    let down_sb = shard_buffers
        .get(bank.w2.weight_shard)
        .and_then(Option::as_ref);

    if prefer_full_resident && slot_count == bank.num_experts {
        if let (Some(up_buf), Some(down_buf)) = (up_sb, down_sb) {
            let up_row_stride = up_format.row_stride_bytes(bank.latent_size)?;
            let down_row_stride = down_format.row_stride_bytes(bank.moe_intermediate_size)?;
            let mut cache = MoeLayerCache::new(bank.num_experts, bank.num_experts)?;
            for eid in 0..bank.num_experts {
                let _ = cache.seed_probation(eid as u32)?;
            }
            let expert_to_slot_host = cache.slot_table().to_vec();
            let expert_to_slot_bytes: Vec<u8> = expert_to_slot_host
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let expert_to_slot_buf = device.buffer_from_bytes(&expert_to_slot_bytes)?;
            let total_bytes = bank.total_bank_bytes();
            return Ok(MoeLayerRuntime {
                backing: MoePoolBacking::ZeroCopyGgml {
                    up_buf: up_buf.clone(),
                    up_format,
                    up_base_offset: bank.w1.weight_base_offset,
                    up_expert_stride: bank.w1.weight_expert_bytes as u64,
                    up_row_stride,
                    down_buf: down_buf.clone(),
                    down_format,
                    down_base_offset: bank.w2.weight_base_offset,
                    down_expert_stride: bank.w2.weight_expert_bytes as u64,
                    down_row_stride,
                    total_bytes,
                    slot_count: bank.num_experts,
                },
                bank,
                cache,
                expert_to_slot_buf,
                expert_to_slot_host,
                promoted_full: true,
                residency_registered: true,
                epoch: 0,
                pending_gpu_epoch: None,
                validated_scales: [0u64; 8],
            });
        }
    }

    let precision = bank
        .format
        .slot_precision(bank.latent_size, bank.moe_intermediate_size)?;
    let backing_policy = if slot_count < bank.num_experts {
        MoePoolBackingPolicy::BoundedStreamed
    } else {
        MoePoolBackingPolicy::DemandPagedIdentity
    };
    let mut slot_pool = MoeLayerSlotPool::allocate_single_with_backing(
        device,
        slot_count,
        precision,
        backing_policy,
    )?;
    let mut cache = MoeLayerCache::new(bank.num_experts, slot_count)?;
    let mut promoted_full = false;
    let mut residency_registered = false;

    if prefer_full_resident && slot_count == bank.num_experts {
        if io_transport.stream_full_bank_into_pool(weights, &bank, &mut slot_pool)? {
            for eid in 0..bank.num_experts {
                let _ = cache.seed_probation(eid as u32)?;
            }
        } else {
            for eid in 0..bank.num_experts {
                io_transport.stream_expert_into_slot(weights, &bank, eid, &mut slot_pool, eid)?;
                let _ = cache.seed_probation(eid as u32)?;
            }
        }
        slot_pool.include_in_residency(device);
        promoted_full = true;
        residency_registered = true;
    } else if backing_policy == MoePoolBackingPolicy::BoundedStreamed
        && metal::os::vm_pressure_level().unwrap_or(1) == 1
    {
        slot_pool.include_in_residency(device);
        residency_registered = true;
    }

    let expert_to_slot_host = cache.slot_table().to_vec();
    let expert_to_slot_bytes: Vec<u8> = expert_to_slot_host
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let expert_to_slot_buf = device.buffer_from_bytes(&expert_to_slot_bytes)?;

    Ok(MoeLayerRuntime {
        bank,
        backing: MoePoolBacking::SlotPool(Box::new(slot_pool)),
        cache,
        expert_to_slot_buf,
        expert_to_slot_host,
        promoted_full,
        residency_registered,
        epoch: 0,
        pending_gpu_epoch: None,
        validated_scales: [0u64; 8],
    })
}

/// Safely register an identity-mode (`slot_count == num_experts`) MoE layer pool
/// in `MTLResidencySet` once `resident_count == slot_count` and macOS VM pressure
/// is Normal (`1`), promoting it to `FullResident` without hard-wiring streamed
/// (`slot_count < num_experts`) pools that execute via `encode_plain()`.
fn maybe_register_moe_pool_residency(device: &Device, runtime: &mut MoeLayerRuntime) {
    if runtime.cache.resident_count() == runtime.cache.slot_count()
        && runtime.cache.is_identity_mode()
    {
        if !runtime.residency_registered && metal::os::vm_pressure_level().unwrap_or(1) == 1 {
            runtime.backing.include_in_residency(device);
            runtime.residency_registered = true;
        }
        if runtime.residency_registered {
            runtime.promoted_full = true;
        }
    }
}

fn promote_moe_runtime_in_place(
    device: &Device,
    weights: &MistralLarge5Weights,
    io_transport: &mut PersistentWeightTransport,
    runtime: &mut MoeLayerRuntime,
) -> Result<(), MistralLarge5ModelError> {
    if runtime.promoted_full {
        return Ok(());
    }
    let num_experts = runtime.bank.num_experts;
    if !runtime.cache.is_identity_mode() {
        // Reallocate identity-capacity single-matrix pool when previously capped below `num_experts`.
        let precision = runtime
            .bank
            .format
            .slot_precision(runtime.bank.latent_size, runtime.bank.moe_intermediate_size)?;
        let pool = MoeLayerSlotPool::allocate_single_with_backing(
            device,
            num_experts,
            precision,
            MoePoolBackingPolicy::DemandPagedIdentity,
        )?;
        runtime.backing = MoePoolBacking::SlotPool(Box::new(pool));
        runtime.cache = MoeLayerCache::new(num_experts, num_experts)?;
        runtime.residency_registered = false;
    }
    let pool = runtime.backing.slot_pool_mut()?;
    let bulk_loaded = runtime.cache.resident_count() == 0
        && io_transport.stream_full_bank_into_pool(weights, &runtime.bank, pool)?;
    if bulk_loaded {
        for eid in 0..num_experts {
            let _ = runtime.cache.seed_probation(eid as u32)?;
        }
    } else {
        for eid in 0..num_experts {
            if runtime.cache.slot_of(eid as u32).is_none() {
                io_transport.stream_expert_into_slot(weights, &runtime.bank, eid, pool, eid)?;
                let _ = runtime.cache.seed_probation(eid as u32)?;
            }
        }
    }
    if !runtime.residency_registered {
        runtime.backing.include_in_residency(device);
        runtime.residency_registered = true;
    }
    runtime.promoted_full = true;
    runtime.sync_expert_to_slot_buf()?;
    Ok(())
}

fn encode_argmax_from_scores_buf_into(
    enc: &Encoder<'_>,
    scores_buf: &Buffer,
    scratch: &ScratchArena,
    vocab_size: usize,
    rows: usize,
) -> Result<(), MistralLarge5ModelError> {
    enc.bind(0, scores_buf);
    enc.bind(1, &scratch.greedy_valid_buf); // unused when has_banned == 0
    enc.bind(2, &scratch.argmax_val_partial);
    enc.bind(3, &scratch.argmax_idx_partial);
    enc.set_u32x4(
        4,
        [
            vocab_size as u32,
            rows as u32,
            SAMPLE_ARGMAX_TILES as u32,
            0,
        ],
    );
    enc.dispatch_threadgroups(
        SAMPLE_ARGMAX_ROWS_PARTIAL_KERNEL,
        SAMPLE_ARGMAX_TILES,
        rows,
        SAMPLE_ARGMAX_LANES,
    )?;

    enc.bind(0, &scratch.argmax_val_partial);
    enc.bind(1, &scratch.argmax_idx_partial);
    enc.bind(2, &scratch.greedy_ids_buf);
    enc.bind(3, &scratch.greedy_valid_buf);
    enc.set_u32x4(
        4,
        [
            vocab_size as u32,
            rows as u32,
            SAMPLE_ARGMAX_TILES as u32,
            1,
        ],
    );
    enc.dispatch(SAMPLE_ARGMAX_ROWS_FINAL_KERNEL, rows, 1, 1)?;
    Ok(())
}

fn encode_argmax_rows_into(
    enc: &Encoder<'_>,
    scratch: &ScratchArena,
    vocab_size: usize,
    rows: usize,
) -> Result<(), MistralLarge5ModelError> {
    encode_argmax_from_scores_buf_into(enc, &scratch.logits_buf, scratch, vocab_size, rows)
}

struct BatchedLaneView<'a> {
    session: &'a MistralLarge5SessionState,
    p0: usize,
    row_off: usize,
    tokens: usize,
    gdp_mode: GdpExecMode<'a>,
    need_gdp_snaps: bool,
}

struct ConcurrentLinearActs {
    a0: Option<Buffer>,
    a1: Option<Buffer>,
    a2: Option<Buffer>,
    a3: Option<Buffer>,
    a4: Option<Buffer>,
    a5: Option<Buffer>,
    s0: Buffer,
    s1: Buffer,
}

fn split_concurrent_linear_acts(
    linear_act: &Buffer,
    shortcut_linear_act: &Buffer,
) -> Result<ConcurrentLinearActs, MistralLarge5ModelError> {
    let sixth = (linear_act.len() / 6) & !15usize;
    let (a0, a1, a2, a3, a4, a5) = if sixth >= 64 {
        (
            Some(linear_act.byte_slice(0, sixth)?),
            Some(linear_act.byte_slice(sixth, sixth)?),
            Some(linear_act.byte_slice(2 * sixth, sixth)?),
            Some(linear_act.byte_slice(3 * sixth, sixth)?),
            Some(linear_act.byte_slice(4 * sixth, sixth)?),
            Some(linear_act.byte_slice(5 * sixth, sixth)?),
        )
    } else {
        (None, None, None, None, None, None)
    };
    let sc_half = (shortcut_linear_act.len() / 2) & !15usize;
    let s0 = shortcut_linear_act.byte_slice(0, sc_half)?;
    let s1 = shortcut_linear_act.byte_slice(sc_half, sc_half)?;
    Ok(ConcurrentLinearActs {
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        s0,
        s1,
    })
}

/// Encode 3-band depthwise `conv1d + SiLU` (`Q`, `K`, `V` separately) for split GGUF GDP.
#[allow(clippy::too_many_arguments)]
fn encode_split_gdp_conv1d_3band(
    enc: &Encoder<'_>,
    tc: &crate::config::MistralLarge5TextConfig,
    gdp: &GdpGpuWeights,
    session: &MistralLarge5SessionState,
    split: &SplitGgufScratch,
    lin_idx: usize,
    row_off: usize,
    n_tok: usize,
    need_gdp_snaps: bool,
    abort_flag: Option<&Buffer>,
) -> Result<(), MistralLarge5ModelError> {
    let heads = tc.linear_num_key_heads;
    let dk = tc.linear_key_head_dim;
    let dv = tc.linear_value_head_dim;
    let steps = tc.linear_num_householder;
    let q_dim = heads * dk;
    let k_dim = heads * steps * dk;
    let v_dim = heads * steps * dv;
    let ksize = tc.linear_conv_kernel_dim;
    let past = ksize - 1;
    let f32b = size_of::<f32>();
    let conv_snap_stride = if need_gdp_snaps {
        tc.gdp_conv_history_elems_per_layer()
    } else {
        0
    };

    let q_in = split
        .q_raw
        .byte_slice(row_off * q_dim * f32b, n_tok * q_dim * f32b)?;
    let k_in = split
        .k_reordered
        .byte_slice(row_off * k_dim * f32b, n_tok * k_dim * f32b)?;
    let v_in = split
        .v_reordered
        .byte_slice(row_off * v_dim * f32b, n_tok * v_dim * f32b)?;
    let q_out = split
        .conv_q
        .byte_slice(row_off * q_dim * f32b, n_tok * q_dim * f32b)?;
    let k_out = split
        .conv_k
        .byte_slice(row_off * k_dim * f32b, n_tok * k_dim * f32b)?;
    let v_out = split
        .conv_v
        .byte_slice(row_off * v_dim * f32b, n_tok * v_dim * f32b)?;

    let bands: [(usize, usize, &Buffer, &Buffer); 3] = [
        (0, q_dim, &q_in, &q_out),
        (q_dim, k_dim, &k_in, &k_out),
        (q_dim + k_dim, v_dim, &v_in, &v_out),
    ];

    for (ch_off, band_ch, band_in, band_out) in bands {
        let w_slice = gdp
            .conv1d_weight
            .byte_slice(ch_off * ksize * f32b, band_ch * ksize * f32b)?;
        let hist_slice = if past > 0 {
            session.gdp_conv_histories[lin_idx]
                .byte_slice(ch_off * past * f32b, band_ch * past * f32b)?
        } else {
            session.gdp_conv_histories[lin_idx].clone()
        };
        let snap_slice = if need_gdp_snaps {
            let full_snap = &session.gdp_conv_snaps[lin_idx];
            let byte_off = ch_off * past * f32b;
            Some(full_snap.byte_slice(byte_off, full_snap.len() - byte_off)?)
        } else {
            None
        };
        let conv_shape = GdpConv1dShape {
            channels: band_ch,
            tokens: n_tok,
            kernel_size: ksize,
            input_stride: band_ch,
            output_stride: band_ch,
            snap_stride: conv_snap_stride,
        };
        if abort_flag.is_some() {
            encode_gdp_conv1d_silu_predicated(
                enc,
                conv_shape,
                band_in,
                &w_slice,
                &hist_slice,
                band_out,
                snap_slice.as_ref(),
                abort_flag,
            )?;
        } else {
            encode_gdp_conv1d_silu(
                enc,
                conv_shape,
                band_in,
                &w_slice,
                &hist_slice,
                band_out,
                snap_slice.as_ref(),
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_gdp_lane_recurrence_into(
    enc: &Encoder<'_>,
    tc: &crate::config::MistralLarge5TextConfig,
    gdp: &GdpGpuWeights,
    lane: &BatchedLaneView<'_>,
    scratch: &ScratchArena,
    lin_idx: usize,
    abort_flag: Option<&Buffer>,
    run_conv1d: bool,
    run_step: bool,
) -> Result<(), MistralLarge5ModelError> {
    let channels = tc.gdp_conv_channels();
    let wqkv_dim = tc.gdp_wqkv_gate_dim();
    let db_dim = tc.gdp_decay_beta_dim();
    let heads = tc.linear_num_key_heads;
    let dk = tc.linear_key_head_dim;
    let dv = tc.linear_value_head_dim;
    let steps = tc.linear_num_householder;
    let q_dim = heads * dk;
    let k_dim = heads * steps * dk;
    let v_dim = heads * steps * dv;
    let gate_dim = heads * dv;
    let beta_dim = heads * steps;
    let f32b = size_of::<f32>();
    let n_tok = lane.tokens;
    let row_off = lane.row_off;
    let is_split = matches!(gdp.proj, GdpProjGpuWeights::Split(_));

    let gdp_out_lane = scratch
        .gdp_out
        .byte_slice(row_off * gate_dim * f32b, n_tok * gate_dim * f32b)?;

    if run_conv1d {
        if is_split {
            let split = scratch.split_gguf.as_ref().ok_or_else(|| {
                MistralLarge5ModelError::InvalidInput(
                    "missing SplitGgufScratch for split GDP".into(),
                )
            })?;
            encode_split_gdp_conv1d_3band(
                enc,
                tc,
                gdp,
                lane.session,
                split,
                lin_idx,
                row_off,
                n_tok,
                lane.need_gdp_snaps,
                abort_flag,
            )?;
        } else {
            let qkv_gate_lane = scratch
                .gdp_qkv_gate
                .byte_slice(row_off * wqkv_dim * f32b, n_tok * wqkv_dim * f32b)?;
            let qkv_conv_lane = scratch
                .gdp_qkv_conv
                .byte_slice(row_off * channels * f32b, n_tok * channels * f32b)?;
            let conv_snap_stride = if lane.need_gdp_snaps {
                tc.gdp_conv_history_elems_per_layer()
            } else {
                0
            };
            let conv_snap_buf = if lane.need_gdp_snaps {
                Some(&lane.session.gdp_conv_snaps[lin_idx])
            } else {
                None
            };
            let conv_shape = GdpConv1dShape {
                channels,
                tokens: n_tok,
                kernel_size: tc.linear_conv_kernel_dim,
                input_stride: wqkv_dim,
                output_stride: channels,
                snap_stride: conv_snap_stride,
            };
            if abort_flag.is_some() {
                encode_gdp_conv1d_silu_predicated(
                    enc,
                    conv_shape,
                    &qkv_gate_lane,
                    &gdp.conv1d_weight,
                    &lane.session.gdp_conv_histories[lin_idx],
                    &qkv_conv_lane,
                    conv_snap_buf,
                    abort_flag,
                )?;
            } else {
                encode_gdp_conv1d_silu(
                    enc,
                    conv_shape,
                    &qkv_gate_lane,
                    &gdp.conv1d_weight,
                    &lane.session.gdp_conv_histories[lin_idx],
                    &qkv_conv_lane,
                    conv_snap_buf,
                )?;
            }
        }
    }

    if run_step {
        let (
            q_view,
            k_view,
            v_view,
            gate_view,
            decay_view,
            beta_view,
            q_stride,
            k_stride,
            v_stride,
            gate_stride,
            decay_stride,
            beta_stride,
        ) = if is_split {
            let split = scratch.split_gguf.as_ref().ok_or_else(|| {
                MistralLarge5ModelError::InvalidInput(
                    "missing SplitGgufScratch for split GDP".into(),
                )
            })?;
            (
                split
                    .conv_q
                    .byte_slice(row_off * q_dim * f32b, n_tok * q_dim * f32b)?,
                split
                    .conv_k
                    .byte_slice(row_off * k_dim * f32b, n_tok * k_dim * f32b)?,
                split
                    .conv_v
                    .byte_slice(row_off * v_dim * f32b, n_tok * v_dim * f32b)?,
                split
                    .gate_raw
                    .byte_slice(row_off * gate_dim * f32b, n_tok * gate_dim * f32b)?,
                split
                    .alpha_raw
                    .byte_slice(row_off * heads * f32b, n_tok * heads * f32b)?,
                split
                    .beta_reordered
                    .byte_slice(row_off * beta_dim * f32b, n_tok * beta_dim * f32b)?,
                q_dim,
                k_dim,
                v_dim,
                gate_dim,
                heads,
                beta_dim,
            )
        } else {
            let qkv_gate_lane = scratch
                .gdp_qkv_gate
                .byte_slice(row_off * wqkv_dim * f32b, n_tok * wqkv_dim * f32b)?;
            let qkv_conv_lane = scratch
                .gdp_qkv_conv
                .byte_slice(row_off * channels * f32b, n_tok * channels * f32b)?;
            let decay_beta_lane = scratch
                .gdp_decay_beta
                .byte_slice(row_off * db_dim * f32b, n_tok * db_dim * f32b)?;
            (
                qkv_conv_lane.byte_slice(0, ((n_tok - 1) * channels + q_dim) * f32b)?,
                qkv_conv_lane.byte_slice(q_dim * f32b, ((n_tok - 1) * channels + k_dim) * f32b)?,
                qkv_conv_lane.byte_slice(
                    (q_dim + k_dim) * f32b,
                    ((n_tok - 1) * channels + v_dim) * f32b,
                )?,
                qkv_gate_lane
                    .byte_slice(channels * f32b, ((n_tok - 1) * wqkv_dim + gate_dim) * f32b)?,
                decay_beta_lane.byte_slice(0, ((n_tok - 1) * db_dim + heads) * f32b)?,
                decay_beta_lane
                    .byte_slice(heads * f32b, ((n_tok - 1) * db_dim + beta_dim) * f32b)?,
                channels,
                channels,
                channels,
                wqkv_dim,
                db_dim,
                db_dim,
            )
        };
        let state_snap_stride = match lane.gdp_mode {
            GdpExecMode::Normal => 0,
            GdpExecMode::RecordSequentialSnaps | GdpExecMode::TreeNonDestructive(_) => {
                tc.gdp_state_elems_per_layer()
            }
        };
        let state_snap_buf = if lane.need_gdp_snaps {
            Some(&lane.session.gdp_state_snaps[lin_idx])
        } else {
            None
        };
        let gdp_shape = GdpShape {
            num_heads: heads,
            dk,
            dv,
            num_householder: steps,
            tokens: n_tok,
            q_stride,
            k_stride,
            v_stride,
            gate_stride,
            decay_stride,
            beta_stride,
            out_stride: gate_dim,
            eps: tc.rms_norm_eps,
            snap_stride: if matches!(lane.gdp_mode, GdpExecMode::RecordSequentialSnaps) {
                state_snap_stride
            } else {
                0
            },
        };
        let gdp_bufs = GdpBuffers {
            q: &q_view,
            k: &k_view,
            v: &v_view,
            gate: &gate_view,
            decay: &decay_view,
            beta: &beta_view,
            a_log: &gdp.a_log,
            dt_bias: &gdp.dt_bias,
            o_norm: &gdp.o_norm,
            state: &lane.session.gdp_states[lin_idx],
            output: &gdp_out_lane,
            snap_states: state_snap_buf,
        };
        match lane.gdp_mode {
            GdpExecMode::Normal => {
                if abort_flag.is_some() {
                    encode_gdp_step_predicated(enc, gdp_shape, gdp_bufs, abort_flag)?;
                } else if n_tok >= 2 && dk == 128 && dv == 64 && steps <= 24 {
                    encode_gdp_wy_prefill(enc, gdp_shape, gdp_bufs)?;
                } else {
                    encode_gdp_step(enc, gdp_shape, gdp_bufs)?;
                }
            }
            GdpExecMode::RecordSequentialSnaps => {
                if abort_flag.is_some() {
                    encode_gdp_step_predicated(enc, gdp_shape, gdp_bufs, abort_flag)?;
                } else {
                    encode_gdp_step(enc, gdp_shape, gdp_bufs)?;
                }
            }
            GdpExecMode::TreeNonDestructive(parents) => {
                let conv_elems = tc.gdp_conv_history_elems_per_layer();
                if conv_elems > 0 {
                    encode_gdp_commit_state(
                        enc,
                        &lane.session.gdp_conv_snaps[lin_idx],
                        &lane.session.gdp_conv_histories[lin_idx],
                        conv_elems,
                        conv_elems,
                        0,
                    )?;
                }
                if abort_flag.is_some() {
                    encode_gdp_step_tree_predicated(enc, gdp_shape, gdp_bufs, parents, abort_flag)?;
                } else {
                    encode_gdp_step_tree(enc, gdp_shape, gdp_bufs, parents)?;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_gdp_attention_batched_into(
    enc: &Encoder<'_>,
    tc: &crate::config::MistralLarge5TextConfig,
    gdp: &GdpGpuWeights,
    scratch: &ScratchArena,
    lanes: &[BatchedLaneView<'_>],
    attn_shared: &SharedLinearAct,
    lin_idx: usize,
    lin_scratch: LinearScratch<'_>,
    total_tokens: usize,
    abort_flag: Option<&Buffer>,
) -> Result<(), MistralLarge5ModelError> {
    let hidden = tc.hidden_size;
    let heads = tc.linear_num_key_heads;
    let dk = tc.linear_key_head_dim;
    let dv = tc.linear_value_head_dim;
    let steps = tc.linear_num_householder;
    let gate_dim = heads * dv;

    match &gdp.proj {
        GdpProjGpuWeights::Fused(fp) => {
            let GdpFusedProjGpuWeights {
                wqkv_gate,
                w_decay_beta,
            } = fp.as_ref();
            let wqkv_dim = tc.gdp_wqkv_gate_dim();
            let db_dim = tc.gdp_decay_beta_dim();
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, wqkv_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                wqkv_gate,
                &scratch.gdp_qkv_gate,
                lin_scratch,
            )?;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, db_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                w_decay_beta,
                &scratch.gdp_decay_beta,
                lin_scratch,
            )?;
        }
        GdpProjGpuWeights::Split(sp) => {
            let GdpSplitProjGpuWeights {
                wq,
                wk,
                wv,
                wgate,
                w_alpha,
                w_beta,
            } = sp.as_ref();
            let split = scratch.split_gguf.as_ref().ok_or_else(|| {
                MistralLarge5ModelError::InvalidInput(
                    "missing SplitGgufScratch for batched split GDP".into(),
                )
            })?;
            let q_dim = heads * dk;
            let k_dim = heads * steps * dk;
            let v_dim = heads * steps * dv;
            let beta_dim = heads * steps;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, q_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                wq,
                &split.q_raw,
                lin_scratch,
            )?;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, k_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                wk,
                &split.k_raw,
                lin_scratch,
            )?;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, v_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                wv,
                &split.v_raw,
                lin_scratch,
            )?;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, gate_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                wgate,
                &split.gate_raw,
                lin_scratch,
            )?;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, heads, hidden),
                &scratch.attn_in,
                attn_shared,
                w_alpha,
                &split.alpha_raw,
                lin_scratch,
            )?;
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, beta_dim, hidden),
                &scratch.attn_in,
                attn_shared,
                w_beta,
                &split.beta_raw,
                lin_scratch,
            )?;
            encode_transpose_tshd_to_thsd(
                enc,
                total_tokens,
                steps,
                heads,
                dk,
                &split.k_raw,
                &split.transpose_tmp_k,
                &split.k_reordered,
            )?;
            encode_transpose_tshd_to_thsd(
                enc,
                total_tokens,
                steps,
                heads,
                dv,
                &split.v_raw,
                &split.transpose_tmp_v,
                &split.v_reordered,
            )?;
            encode_transpose_tshd_to_thsd(
                enc,
                total_tokens,
                steps,
                heads,
                1,
                &split.beta_raw,
                &split.transpose_tmp_beta,
                &split.beta_reordered,
            )?;
        }
    }
    for lane in lanes {
        encode_gdp_lane_recurrence_into(
            enc, tc, gdp, lane, scratch, lin_idx, abort_flag, true, true,
        )?;
    }
    encode_gpu_linear(
        enc,
        LinearParams::f32_out(total_tokens, hidden, gate_dim),
        &scratch.gdp_out,
        &gdp.o_proj,
        &scratch.attn_out,
        lin_scratch,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_full_mqa_dsa_attention_batched_with_encoder<'dev>(
    device: &'dev Device,
    active_enc: &mut Option<Encoder<'dev>>,
    use_plain: bool,
    kv_pool: &Arc<KvPagePool>,
    attn_layer_idx: usize,
    tc: &crate::config::MistralLarge5TextConfig,
    full: &FullAttnGpuWeights,
    scratch: &ScratchArena,
    lanes: &[BatchedLaneView<'_>],
    attn_shared: &SharedLinearAct,
    lin_scratch: LinearScratch<'_>,
    total_tokens: usize,
    dsa_micro_batch_rows: usize,
    abort_flag: Option<&Buffer>,
) -> Result<(), MistralLarge5ModelError> {
    let qkv_dim = tc.full_attn_qkv_dim();
    let q_dim = tc.full_attn_q_dim();
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    let hd = tc.head_dim;
    let layout = kv_pool.layout();
    let f32b = size_of::<f32>();
    let is_split = matches!(full.qkv, FullAttnQkvGpuWeights::Split(_));
    let q_stride = if is_split { q_dim } else { qkv_dim };
    let any_need_sparse =
        full.indexer.is_some() && lanes.iter().any(|l| l.p0 + l.tokens > tc.index_topk);

    {
        let enc = open_active_encoder(device, active_enc, use_plain)?;
        match &full.qkv {
            FullAttnQkvGpuWeights::Fused(qkv_proj) => {
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, qkv_dim, tc.hidden_size),
                    &scratch.attn_in,
                    attn_shared,
                    qkv_proj,
                    &scratch.mqa_qkv,
                    lin_scratch,
                )?;
                if total_tokens > 1 {
                    let k_shifted = scratch
                        .mqa_qkv
                        .byte_slice(q_dim * f32b, total_tokens * qkv_dim * f32b)?;
                    encode_slice_cols_f32(
                        enc,
                        &k_shifted,
                        &scratch.mqa_k_slice,
                        total_tokens,
                        qkv_dim,
                        hd,
                    )?;
                }
            }
            FullAttnQkvGpuWeights::Split(sp) => {
                let FullAttnSplitQkvGpuWeights { wq, wk, wv } = sp.as_ref();
                let split = scratch.split_gguf.as_ref().ok_or_else(|| {
                    MistralLarge5ModelError::InvalidInput(
                        "missing SplitGgufScratch for batched split FullAttn".into(),
                    )
                })?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, q_dim, tc.hidden_size),
                    &scratch.attn_in,
                    attn_shared,
                    wq,
                    &scratch.mqa_qkv,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, kv_dim, tc.hidden_size),
                    &scratch.attn_in,
                    attn_shared,
                    wk,
                    &scratch.mqa_k_slice,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, kv_dim, tc.hidden_size),
                    &scratch.attn_in,
                    attn_shared,
                    wv,
                    &split.mqa_v_contig,
                    lin_scratch,
                )?;
            }
        }
        if let Some(idx) = &full.indexer {
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(total_tokens, tc.index_head_dim, tc.hidden_size),
                &scratch.attn_in,
                attn_shared,
                &idx.wk,
                &scratch.idx_k,
                lin_scratch,
            )?;
            if any_need_sparse {
                encode_dsa_tok_layernorm(
                    enc,
                    &scratch.attn_in,
                    &idx.q_input_norm_w,
                    &idx.q_input_norm_b,
                    &scratch.idx_q_normed,
                    total_tokens,
                    tc.hidden_size,
                    tc.indexer_norm_eps,
                )?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(
                        total_tokens,
                        tc.index_n_heads * tc.index_head_dim,
                        tc.hidden_size,
                    ),
                    &scratch.idx_q_normed,
                    &idx.wq_b,
                    &scratch.idx_q,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, tc.index_n_heads, tc.hidden_size),
                    &scratch.attn_in,
                    attn_shared,
                    &idx.weights_proj,
                    &scratch.idx_w,
                    lin_scratch,
                )?;
            }
        }
    }

    let scale = (hd as f32).sqrt().recip();
    for lane in lanes {
        let m_i = lane.tokens;
        let row_off = lane.row_off;
        let p0_i = lane.p0;
        let mqa_qkv_lane = scratch
            .mqa_qkv
            .byte_slice(row_off * q_stride * f32b, m_i * q_stride * f32b)?;
        let mqa_out_lane = scratch
            .mqa_out
            .byte_slice(row_off * q_dim * f32b, m_i * q_dim * f32b)?;
        let idx_topk_lane = scratch.idx_topk_indices.byte_slice(
            row_off * tc.index_topk * size_of::<i32>(),
            m_i * tc.index_topk * size_of::<i32>(),
        )?;
        let idx_cnt_lane = scratch.idx_key_counts.byte_slice(
            row_off * KEY_COUNT_STRIDE_U32 * size_of::<u32>(),
            m_i * size_of::<u32>(),
        )?;
        let lane_need_sparse = full.indexer.is_some() && (p0_i + m_i > tc.index_topk);

        {
            let enc = open_active_encoder(device, active_enc, use_plain)?;
            if is_split {
                let split = scratch.split_gguf.as_ref().expect("checked");
                let v_lane = split
                    .mqa_v_contig
                    .byte_slice(row_off * kv_dim * f32b, m_i * kv_dim * f32b)?;
                let k_lane = scratch
                    .mqa_k_slice
                    .byte_slice(row_off * kv_dim * f32b, m_i * kv_dim * f32b)?;
                if abort_flag.is_some() {
                    encode_cache_write_v_paged_strided_predicated(
                        enc,
                        layout,
                        attn_layer_idx,
                        &v_lane,
                        0,
                        kv_dim,
                        0,
                        kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        m_i,
                        p0_i,
                        abort_flag,
                    )?;
                    encode_rope_k_paged_predicated(
                        enc,
                        layout,
                        attn_layer_idx,
                        &k_lane,
                        0,
                        kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        m_i,
                        p0_i,
                        0,
                        0,
                        1.0,
                        abort_flag,
                    )?;
                } else {
                    encode_cache_write_v_paged_strided(
                        enc,
                        layout,
                        attn_layer_idx,
                        &v_lane,
                        0,
                        kv_dim,
                        0,
                        kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        m_i,
                        p0_i,
                    )?;
                    encode_rope_k_paged(
                        enc,
                        layout,
                        attn_layer_idx,
                        &k_lane,
                        0,
                        kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        m_i,
                        p0_i,
                        0,
                        0,
                        1.0,
                    )?;
                }
            } else {
                if abort_flag.is_some() {
                    encode_cache_write_v_paged_strided_predicated(
                        enc,
                        layout,
                        attn_layer_idx,
                        &mqa_qkv_lane,
                        0,
                        qkv_dim,
                        q_dim + hd,
                        kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        m_i,
                        p0_i,
                        abort_flag,
                    )?;
                } else {
                    encode_cache_write_v_paged_strided(
                        enc,
                        layout,
                        attn_layer_idx,
                        &mqa_qkv_lane,
                        0,
                        qkv_dim,
                        q_dim + hd,
                        kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        m_i,
                        p0_i,
                    )?;
                }
                if total_tokens == 1 {
                    if abort_flag.is_some() {
                        encode_rope_k_paged_predicated(
                            enc,
                            layout,
                            attn_layer_idx,
                            &mqa_qkv_lane,
                            q_dim * f32b,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            1,
                            p0_i,
                            0,
                            0,
                            1.0,
                            abort_flag,
                        )?;
                    } else {
                        encode_rope_k_paged(
                            enc,
                            layout,
                            attn_layer_idx,
                            &mqa_qkv_lane,
                            q_dim * f32b,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            1,
                            p0_i,
                            0,
                            0,
                            1.0,
                        )?;
                    }
                } else {
                    let k_lane = scratch
                        .mqa_k_slice
                        .byte_slice(row_off * hd * f32b, m_i * hd * f32b)?;
                    if abort_flag.is_some() {
                        encode_rope_k_paged_predicated(
                            enc,
                            layout,
                            attn_layer_idx,
                            &k_lane,
                            0,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            m_i,
                            p0_i,
                            0,
                            0,
                            1.0,
                            abort_flag,
                        )?;
                    } else {
                        encode_rope_k_paged(
                            enc,
                            layout,
                            attn_layer_idx,
                            &k_lane,
                            0,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            m_i,
                            p0_i,
                            0,
                            0,
                            1.0,
                        )?;
                    }
                }
            }
            if let Some(idx) = &full.indexer {
                let idx_k_lane = scratch.idx_k.byte_slice(
                    row_off * tc.index_head_dim * f32b,
                    m_i * tc.index_head_dim * f32b,
                )?;
                if abort_flag.is_some() {
                    encode_dsa_tok_k_norm_store_predicated(
                        enc,
                        &idx_k_lane,
                        &idx.k_norm_w,
                        &idx.k_norm_b,
                        &lane.session.dsa_k_caches[attn_layer_idx],
                        m_i,
                        p0_i,
                        0,
                        tc.indexer_norm_eps,
                        abort_flag,
                    )?;
                } else {
                    encode_dsa_tok_k_norm_store(
                        enc,
                        &idx_k_lane,
                        &idx.k_norm_w,
                        &idx.k_norm_b,
                        &lane.session.dsa_k_caches[attn_layer_idx],
                        m_i,
                        p0_i,
                        0,
                        tc.indexer_norm_eps,
                    )?;
                }
                if lane_need_sparse {
                    let idx_q_lane = scratch.idx_q.byte_slice(
                        row_off * tc.index_n_heads * tc.index_head_dim * f32b,
                        m_i * tc.index_n_heads * tc.index_head_dim * f32b,
                    )?;
                    let idx_w_lane = scratch.idx_w.byte_slice(
                        row_off * tc.index_n_heads * f32b,
                        m_i * tc.index_n_heads * f32b,
                    )?;
                    let dsa_shape = DsaTokNopeShape::new(
                        m_i,
                        tc.index_n_heads,
                        p0_i,
                        0,
                        tc.index_topk,
                        dsa_micro_batch_rows,
                    )?;
                    encode_dsa_tok_nope_score_and_select(
                        enc,
                        dsa_shape,
                        &idx_q_lane,
                        &idx_w_lane,
                        &lane.session.dsa_k_caches[attn_layer_idx],
                        &scratch.idx_scores,
                        &idx_topk_lane,
                        &idx_cnt_lane,
                    )?;
                }
            }
        }

        if hd == 256 && matches!(layout.format, KvFormat::Bf16 | KvFormat::Int8) {
            let enc = open_active_encoder(device, active_enc, use_plain)?;
            encode_dsa_mqa_paged_hd256(
                enc,
                &layout,
                DsaMqaPagedLaunch {
                    layer: attn_layer_idx,
                    qheads: tc.num_attention_heads,
                    tokens: m_i,
                    q_stride,
                    out_stride: q_dim,
                    p0: p0_i,
                    topk: tc.index_topk,
                    use_indices: lane_need_sparse,
                    scale,
                },
                &mqa_qkv_lane,
                kv_pool.buffer(),
                &lane.session.page_table_buf,
                &idx_topk_lane,
                &idx_cnt_lane,
                &mqa_out_lane,
            )?;
        } else {
            flush_active_encoder(active_enc)?;
            let qkv_host = read_f32_buf(&mqa_qkv_lane, m_i * q_stride)?;
            let indices_host = if lane_need_sparse {
                Some((
                    read_i32_buf(&idx_topk_lane, m_i * tc.index_topk)?,
                    read_u32_buf(&idx_cnt_lane, m_i)?,
                ))
            } else {
                None
            };
            let total_kv = p0_i + m_i;
            let (k_all, v_all) = read_paged_kv_f32(
                kv_pool,
                attn_layer_idx,
                &lane.session.page_table_buf,
                total_kv,
            )?;
            let mut mixed = vec![0.0f32; m_i * q_dim];
            for t in 0..m_i {
                let max_k = p0_i + t + 1;
                let selected: Vec<usize> = if let Some((ref inds, ref cnts)) = indices_host {
                    let c = (cnts[t] as usize).min(tc.index_topk);
                    inds[t * tc.index_topk..t * tc.index_topk + c]
                        .iter()
                        .filter_map(|&v| if v >= 0 { Some(v as usize) } else { None })
                        .collect()
                } else {
                    (0..max_k).collect()
                };
                for h in 0..tc.num_attention_heads {
                    let q_row = &qkv_host[t * q_stride + h * hd..t * q_stride + (h + 1) * hd];
                    let mut scores = Vec::with_capacity(selected.len());
                    let mut max_s = f64::NEG_INFINITY;
                    for &j in &selected {
                        let k_row = &k_all[j * hd..(j + 1) * hd];
                        let dot: f64 = q_row
                            .iter()
                            .zip(k_row.iter())
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let s = dot * f64::from(scale);
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                    let mut sum_e = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    let out_row = &mut mixed[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                    for (&s, &j) in scores.iter().zip(selected.iter()) {
                        let w = (s / sum_e) as f32;
                        let v_row = &v_all[j * hd..(j + 1) * hd];
                        for d in 0..hd {
                            out_row[d] += w * v_row[d];
                        }
                    }
                }
            }
            let mut mqa_out_mut = mqa_out_lane.clone();
            mqa_out_mut.write_range(0, &f32_slice_to_bytes(&mixed))?;
        }
    }

    let enc = open_active_encoder(device, active_enc, use_plain)?;
    encode_gpu_linear(
        enc,
        LinearParams::f32_out(total_tokens, tc.hidden_size, q_dim),
        &scratch.mqa_out,
        &full.o_proj,
        &scratch.attn_out,
        lin_scratch,
    )?;
    Ok(())
}

/// Hazard-free 5-wave `MTLDispatchType::Concurrent` schedule across Attention and
/// Shortcut MoE (`layers 12..40`, `M <= SHARED_SIBLING_MAX_ROWS`, `hd == 256` `Bf16`/`Int8`)
/// using disjoint `shortcut_*` staging and explicit `Encoder::memory_barrier_buffers()`.
#[allow(clippy::too_many_arguments)]
fn encode_moe_layer_concurrent_5wave(
    device: &Device,
    enc: &Encoder<'_>,
    tc: &crate::config::MistralLarge5TextConfig,
    layer: &TrunkLayerGpu,
    moe: &MoeFfnGpuWeights,
    kv_pool: &Arc<KvPagePool>,
    scratch: &ScratchArena,
    lanes: &[BatchedLaneView<'_>],
    lin_idx: usize,
    full_idx: usize,
    moe_layer_ord: usize,
    layer_idx: usize,
    total_tokens: usize,
    dsa_micro_batch_rows: usize,
    abort_flag: Option<&Buffer>,
    router_abort_buf: &Buffer,
    w1_tiles: usize,
    w2_tiles: usize,
    activation: MoeActivationKind,
) -> Result<(), MistralLarge5ModelError> {
    let (Some(fwr), Some(post_norm)) = (&layer.ffn_wide_res, &layer.post_attention_layernorm)
    else {
        return Err(MistralLarge5ModelError::InvalidInput(format!(
            "inconsistent FFN metadata at MoE layer {layer_idx}"
        )));
    };
    let hidden = tc.hidden_size;
    let wr_shape = WideResidualShape::new(hidden, total_tokens, tc.num_residual_streams)?;
    let ConcurrentLinearActs {
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        s0,
        s1,
    } = split_concurrent_linear_acts(&scratch.linear_act, &scratch.shortcut_linear_act)?;
    let attn_lin_0 = LinearScratch::new().with_activation(a0.as_ref());
    let attn_lin_1 = LinearScratch::new().with_activation(a1.as_ref());
    let attn_lin_2 = LinearScratch::new().with_activation(a2.as_ref());
    let attn_lin_3 = LinearScratch::new().with_activation(a3.as_ref());
    let attn_lin_4 = LinearScratch::new().with_activation(a4.as_ref());
    let attn_lin_5 = LinearScratch::new().with_activation(a5.as_ref());
    let sc_lin_0 = LinearScratch::new().with_activation(Some(&s0));
    let sc_lin_1 = LinearScratch::new().with_activation(Some(&s1));
    let serial_lin_scratch = LinearScratch::new().with_activation(Some(&scratch.linear_act));

    let slice_bytes = scratch.all_topk_ids_stride_u32 * size_of::<u32>();
    let raw_topk_slice = scratch
        .all_topk_ids_buf
        .byte_slice(moe_layer_ord * slice_bytes, slice_bytes)?;

    match &layer.attn {
        AttnGpuWeights::Linear(gdp) => {
            let heads = tc.linear_num_key_heads;
            let dk = tc.linear_key_head_dim;
            let dv = tc.linear_value_head_dim;
            let steps = tc.linear_num_householder;
            let gate_dim = heads * dv;

            enc.with_concurrent(|| {
                // Pre-wave: wide-residual reads + RMSNorms + FP16 staging into disjoint buffers.
                let (attn_shared, shortcut_shared) = encode_concurrent_pre_wave_wide_residual_pair(
                    device,
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &layer.attn_wide_res.read_logit,
                    &layer.input_layernorm,
                    &scratch.attn_in,
                    &scratch.shared_act_f16,
                    &scratch.shared_act_row_sums,
                    true,
                    &moe.shortcut_read_logit,
                    &moe.shortcut_norm,
                    &scratch.shortcut_in,
                    &scratch.shortcut_act_f16,
                    &scratch.shortcut_act_row_sums,
                    true,
                    tc.rms_norm_eps,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                enc.memory_barrier_buffers();

                // Wave 1: GDP input projections || Shortcut gate + routed_expert_down_proj.
                match &gdp.proj {
                    GdpProjGpuWeights::Fused(fp) => {
                        let GdpFusedProjGpuWeights {
                            wqkv_gate,
                            w_decay_beta,
                        } = fp.as_ref();
                        let wqkv_dim = tc.gdp_wqkv_gate_dim();
                        let db_dim = tc.gdp_decay_beta_dim();
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, wqkv_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wqkv_gate,
                            &scratch.gdp_qkv_gate,
                            attn_lin_0,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, db_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            w_decay_beta,
                            &scratch.gdp_decay_beta,
                            attn_lin_1,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                    GdpProjGpuWeights::Split(sp) => {
                        let GdpSplitProjGpuWeights {
                            wq,
                            wk,
                            wv,
                            wgate,
                            w_alpha,
                            w_beta,
                        } = sp.as_ref();
                        let split = scratch.split_gguf.as_ref().ok_or_else(|| {
                            GpuError::Encode("missing SplitGgufScratch for concurrent GDP".into())
                        })?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, heads * dk, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wq,
                            &split.q_raw,
                            attn_lin_0,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, heads * steps * dk, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wk,
                            &split.k_raw,
                            attn_lin_1,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, heads * steps * dv, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wv,
                            &split.v_raw,
                            attn_lin_2,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, gate_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wgate,
                            &split.gate_raw,
                            attn_lin_3,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, heads, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            w_alpha,
                            &split.alpha_raw,
                            attn_lin_4,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, heads * steps, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            w_beta,
                            &split.beta_raw,
                            attn_lin_5,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                }
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, tc.n_routed_experts, hidden),
                    &scratch.shortcut_in,
                    &shortcut_shared,
                    &moe.gate,
                    &scratch.router_logits,
                    sc_lin_0,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, tc.moe_latent_size, hidden),
                    &scratch.shortcut_in,
                    &shortcut_shared,
                    &moe.routed_expert_down_proj,
                    &scratch.moe_latent,
                    sc_lin_1,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                enc.memory_barrier_buffers();

                // Split GDP `[T, S, H, D] -> [T, H, S, D]` transpose before Wave 2 conv1d.
                if matches!(gdp.proj, GdpProjGpuWeights::Split(_)) {
                    let split = scratch.split_gguf.as_ref().expect("checked");
                    if total_tokens == 1 {
                        encode_transpose_tgd_to_gtd_f32(
                            enc,
                            steps,
                            heads,
                            dk,
                            &split.k_raw,
                            &split.k_reordered,
                        )?;
                        encode_transpose_tgd_to_gtd_f32(
                            enc,
                            steps,
                            heads,
                            dv,
                            &split.v_raw,
                            &split.v_reordered,
                        )?;
                        encode_transpose_tgd_to_gtd_f32(
                            enc,
                            steps,
                            heads,
                            1,
                            &split.beta_raw,
                            &split.beta_reordered,
                        )?;
                    } else {
                        encode_transpose_tgd_to_gtd_f32(
                            enc,
                            total_tokens * steps,
                            heads,
                            dk,
                            &split.k_raw,
                            &split.transpose_tmp_k,
                        )?;
                        encode_transpose_tgd_to_gtd_f32(
                            enc,
                            total_tokens * steps,
                            heads,
                            dv,
                            &split.v_raw,
                            &split.transpose_tmp_v,
                        )?;
                        encode_transpose_tgd_to_gtd_f32(
                            enc,
                            total_tokens * steps,
                            heads,
                            1,
                            &split.beta_raw,
                            &split.transpose_tmp_beta,
                        )?;
                        enc.memory_barrier_buffers();
                        encode_transpose_gtd_to_tgd_f32(
                            enc,
                            total_tokens,
                            heads,
                            steps * dk,
                            &split.transpose_tmp_k,
                            &split.k_reordered,
                        )?;
                        encode_transpose_gtd_to_tgd_f32(
                            enc,
                            total_tokens,
                            heads,
                            steps * dv,
                            &split.transpose_tmp_v,
                            &split.v_reordered,
                        )?;
                        encode_transpose_gtd_to_tgd_f32(
                            enc,
                            total_tokens,
                            heads,
                            steps,
                            &split.transpose_tmp_beta,
                            &split.beta_reordered,
                        )?;
                    }
                    enc.memory_barrier_buffers();
                }

                // Wave 2: MoE route+remap+plan, then per-lane GDP conv1d (barrier between
                // them when `abort_flag` is active so a miss on this layer sets `abort_flag`
                // before `gdp_conv1d` can mutate `gdp_conv_histories`).
                encode_moe_route_remap_plan_e512_ws(
                    enc,
                    &scratch.router_logits,
                    Some(&moe.router_biases),
                    &moe.runtime.expert_to_slot_buf,
                    router_abort_buf,
                    &raw_topk_slice,
                    &scratch.moe_ws,
                    total_tokens,
                    moe.runtime.bank.num_experts,
                    tc.num_experts_per_tok,
                    MoeScoringKind::Sigmoid,
                    tc.norm_topk_prob,
                    tc.routed_scaling_factor,
                    w1_tiles,
                    w2_tiles,
                    (layer_idx + 1) as u32,
                )?;
                if abort_flag.is_some() {
                    enc.memory_barrier_buffers();
                }
                for lane in lanes {
                    encode_gdp_lane_recurrence_into(
                        enc, tc, gdp, lane, scratch, lin_idx, abort_flag, true, false,
                    )
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                }
                enc.memory_barrier_buffers();

                // Wave 3: per-lane GDP step/tree || indirect MoE GEMV+combine.
                for lane in lanes {
                    encode_gdp_lane_recurrence_into(
                        enc, tc, gdp, lane, scratch, lin_idx, abort_flag, false, true,
                    )
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                }
                dispatch_moe_single_planned_combine(
                    enc,
                    &moe.runtime,
                    &scratch.moe_latent,
                    &scratch.moe_ws,
                    &scratch.moe_mix,
                    total_tokens,
                    moe.runtime.slot_count(),
                    tc.num_experts_per_tok,
                    tc.moe_latent_size,
                    tc.moe_intermediate_size,
                    activation,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                enc.memory_barrier_buffers();

                // Wave 4: gdp.o_proj || routed_expert_norm.
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(total_tokens, hidden, gate_dim),
                    &scratch.gdp_out,
                    &gdp.o_proj,
                    &scratch.attn_out,
                    attn_lin_0,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                encode_rmsnorm(
                    enc,
                    &scratch.moe_mix,
                    &moe.routed_expert_norm,
                    &scratch.moe_mix,
                    tc.moe_latent_size,
                    total_tokens,
                    tc.rms_norm_eps,
                )?;
                enc.memory_barrier_buffers();

                // Wave 5: post-attn wide-residual read+norm (`-> ffn_in`) || routed_expert_up_proj (`-> routed_out`).
                encode_wide_residual_write_read_rmsnorm_predicated(
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &scratch.attn_out,
                    None,
                    &layer.attn_wide_res.write_logit,
                    &layer.attn_wide_res.retention_logit,
                    &fwr.read_logit,
                    post_norm,
                    &scratch.ffn_in,
                    tc.wide_residual_max_forget,
                    tc.rms_norm_eps,
                    abort_flag,
                )?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(total_tokens, hidden, tc.moe_latent_size),
                    &scratch.moe_mix,
                    &moe.routed_expert_up_proj,
                    &scratch.routed_out,
                    sc_lin_0,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                Ok(())
            })?;
        }
        AttnGpuWeights::Full(full) => {
            let qkv_dim = tc.full_attn_qkv_dim();
            let q_dim = tc.full_attn_q_dim();
            let kv_dim = tc.num_key_value_heads * tc.head_dim;
            let hd = tc.head_dim;
            let layout = kv_pool.layout();
            let f32b = size_of::<f32>();
            let scale = (hd as f32).sqrt().recip();
            let is_split = matches!(full.qkv, FullAttnQkvGpuWeights::Split(_));
            let q_stride = if is_split { q_dim } else { qkv_dim };
            let any_need_sparse =
                full.indexer.is_some() && lanes.iter().any(|l| l.p0 + l.tokens > tc.index_topk);

            enc.with_concurrent(|| {
                // Pre-wave: wide-residual reads + RMSNorms + disjoint FP16 staging.
                let (attn_shared, shortcut_shared) = encode_concurrent_pre_wave_wide_residual_pair(
                    device,
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &layer.attn_wide_res.read_logit,
                    &layer.input_layernorm,
                    &scratch.attn_in,
                    &scratch.shared_act_f16,
                    &scratch.shared_act_row_sums,
                    full.indexer.is_some() || is_split,
                    &moe.shortcut_read_logit,
                    &moe.shortcut_norm,
                    &scratch.shortcut_in,
                    &scratch.shortcut_act_f16,
                    &scratch.shortcut_act_row_sums,
                    true,
                    tc.rms_norm_eps,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                enc.memory_barrier_buffers();

                // Wave 1: FullAttn projections || Shortcut gate + routed_expert_down_proj.
                match &full.qkv {
                    FullAttnQkvGpuWeights::Fused(qkv_proj) => {
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, qkv_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            qkv_proj,
                            &scratch.mqa_qkv,
                            attn_lin_0,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                    FullAttnQkvGpuWeights::Split(sp) => {
                        let FullAttnSplitQkvGpuWeights { wq, wk, wv } = sp.as_ref();
                        let split = scratch.split_gguf.as_ref().ok_or_else(|| {
                            GpuError::Encode(
                                "missing SplitGgufScratch for concurrent FullAttn".into(),
                            )
                        })?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, q_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wq,
                            &scratch.mqa_qkv,
                            attn_lin_0,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, kv_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wk,
                            &scratch.mqa_k_slice,
                            attn_lin_3,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, kv_dim, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            wv,
                            &split.mqa_v_contig,
                            attn_lin_4,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                }
                if let Some(idx) = &full.indexer {
                    encode_gpu_linear_shared(
                        enc,
                        LinearParams::f32_out(total_tokens, tc.index_head_dim, hidden),
                        &scratch.attn_in,
                        &attn_shared,
                        &idx.wk,
                        &scratch.idx_k,
                        attn_lin_1,
                    )
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                    if any_need_sparse {
                        encode_dsa_tok_layernorm(
                            enc,
                            &scratch.attn_in,
                            &idx.q_input_norm_w,
                            &idx.q_input_norm_b,
                            &scratch.idx_q_normed,
                            total_tokens,
                            hidden,
                            tc.indexer_norm_eps,
                        )?;
                        encode_gpu_linear_shared(
                            enc,
                            LinearParams::f32_out(total_tokens, tc.index_n_heads, hidden),
                            &scratch.attn_in,
                            &attn_shared,
                            &idx.weights_proj,
                            &scratch.idx_w,
                            attn_lin_2,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                }
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, tc.n_routed_experts, hidden),
                    &scratch.shortcut_in,
                    &shortcut_shared,
                    &moe.gate,
                    &scratch.router_logits,
                    sc_lin_0,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(total_tokens, tc.moe_latent_size, hidden),
                    &scratch.shortcut_in,
                    &shortcut_shared,
                    &moe.routed_expert_down_proj,
                    &scratch.moe_latent,
                    sc_lin_1,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                enc.memory_barrier_buffers();

                // Wave 2: non-mutating slice / idx.wq_b || MoE route+remap+plan, then
                // predicated KV/DSA writes (barrier before writes when `abort_flag` is active).
                if !is_split && total_tokens > 1 {
                    let k_shifted = scratch
                        .mqa_qkv
                        .byte_slice(q_dim * f32b, total_tokens * qkv_dim * f32b)?;
                    encode_slice_cols_f32(
                        enc,
                        &k_shifted,
                        &scratch.mqa_k_slice,
                        total_tokens,
                        qkv_dim,
                        hd,
                    )?;
                }
                if let Some(idx) = &full.indexer {
                    if any_need_sparse {
                        encode_gpu_linear(
                            enc,
                            LinearParams::f32_out(
                                total_tokens,
                                tc.index_n_heads * tc.index_head_dim,
                                hidden,
                            ),
                            &scratch.idx_q_normed,
                            &idx.wq_b,
                            &scratch.idx_q,
                            attn_lin_0,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                }
                encode_moe_route_remap_plan_e512_ws(
                    enc,
                    &scratch.router_logits,
                    Some(&moe.router_biases),
                    &moe.runtime.expert_to_slot_buf,
                    router_abort_buf,
                    &raw_topk_slice,
                    &scratch.moe_ws,
                    total_tokens,
                    moe.runtime.bank.num_experts,
                    tc.num_experts_per_tok,
                    MoeScoringKind::Sigmoid,
                    tc.norm_topk_prob,
                    tc.routed_scaling_factor,
                    w1_tiles,
                    w2_tiles,
                    (layer_idx + 1) as u32,
                )?;
                if abort_flag.is_some() {
                    enc.memory_barrier_buffers();
                }
                for lane in lanes {
                    let m_i = lane.tokens;
                    let row_off = lane.row_off;
                    let p0_i = lane.p0;
                    if is_split {
                        let split = scratch.split_gguf.as_ref().expect("checked");
                        let v_lane = split
                            .mqa_v_contig
                            .byte_slice(row_off * kv_dim * f32b, m_i * kv_dim * f32b)?;
                        let k_lane = scratch
                            .mqa_k_slice
                            .byte_slice(row_off * kv_dim * f32b, m_i * kv_dim * f32b)?;
                        encode_cache_write_v_paged_strided_predicated(
                            enc,
                            layout,
                            full_idx,
                            &v_lane,
                            0,
                            kv_dim,
                            0,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            m_i,
                            p0_i,
                            abort_flag,
                        )?;
                        encode_rope_k_paged_predicated(
                            enc,
                            layout,
                            full_idx,
                            &k_lane,
                            0,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            m_i,
                            p0_i,
                            0,
                            0,
                            1.0,
                            abort_flag,
                        )?;
                    } else {
                        let mqa_qkv_lane = scratch
                            .mqa_qkv
                            .byte_slice(row_off * qkv_dim * f32b, m_i * qkv_dim * f32b)?;
                        encode_cache_write_v_paged_strided_predicated(
                            enc,
                            layout,
                            full_idx,
                            &mqa_qkv_lane,
                            0,
                            qkv_dim,
                            q_dim + hd,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            m_i,
                            p0_i,
                            abort_flag,
                        )?;
                        if total_tokens == 1 {
                            encode_rope_k_paged_predicated(
                                enc,
                                layout,
                                full_idx,
                                &mqa_qkv_lane,
                                q_dim * f32b,
                                kv_pool.buffer(),
                                &lane.session.page_table_buf,
                                1,
                                p0_i,
                                0,
                                0,
                                1.0,
                                abort_flag,
                            )?;
                        }
                    }
                    if let Some(idx) = &full.indexer {
                        let idx_k_lane = scratch.idx_k.byte_slice(
                            row_off * tc.index_head_dim * f32b,
                            m_i * tc.index_head_dim * f32b,
                        )?;
                        encode_dsa_tok_k_norm_store_predicated(
                            enc,
                            &idx_k_lane,
                            &idx.k_norm_w,
                            &idx.k_norm_b,
                            &lane.session.dsa_k_caches[full_idx],
                            m_i,
                            p0_i,
                            0,
                            tc.indexer_norm_eps,
                            abort_flag,
                        )?;
                    }
                }
                enc.memory_barrier_buffers();

                // Wave 3: multi-row rope_k (fused only) || indirect MoE GEMV+combine.
                if !is_split && total_tokens > 1 {
                    for lane in lanes {
                        let m_i = lane.tokens;
                        let row_off = lane.row_off;
                        let k_lane = scratch
                            .mqa_k_slice
                            .byte_slice(row_off * hd * f32b, m_i * hd * f32b)?;
                        encode_rope_k_paged_predicated(
                            enc,
                            layout,
                            full_idx,
                            &k_lane,
                            0,
                            kv_pool.buffer(),
                            &lane.session.page_table_buf,
                            m_i,
                            lane.p0,
                            0,
                            0,
                            1.0,
                            abort_flag,
                        )?;
                    }
                }
                dispatch_moe_single_planned_combine(
                    enc,
                    &moe.runtime,
                    &scratch.moe_latent,
                    &scratch.moe_ws,
                    &scratch.moe_mix,
                    total_tokens,
                    moe.runtime.slot_count(),
                    tc.num_experts_per_tok,
                    tc.moe_latent_size,
                    tc.moe_intermediate_size,
                    activation,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                Ok(())
            })?;

            // Serial DSA score/select + paged MQA per lane (safe regardless of internal
            // multi-dispatch barriers inside `dsa.rs`).
            for lane in lanes {
                let m_i = lane.tokens;
                let row_off = lane.row_off;
                let p0_i = lane.p0;
                let mqa_qkv_lane = scratch
                    .mqa_qkv
                    .byte_slice(row_off * q_stride * f32b, m_i * q_stride * f32b)?;
                let mqa_out_lane = scratch
                    .mqa_out
                    .byte_slice(row_off * q_dim * f32b, m_i * q_dim * f32b)?;
                let idx_topk_lane = scratch.idx_topk_indices.byte_slice(
                    row_off * tc.index_topk * size_of::<i32>(),
                    m_i * tc.index_topk * size_of::<i32>(),
                )?;
                let idx_cnt_lane = scratch.idx_key_counts.byte_slice(
                    row_off * KEY_COUNT_STRIDE_U32 * size_of::<u32>(),
                    m_i * size_of::<u32>(),
                )?;
                let lane_need_sparse = full.indexer.is_some() && (p0_i + m_i > tc.index_topk);
                if lane_need_sparse {
                    let idx_q_lane = scratch.idx_q.byte_slice(
                        row_off * tc.index_n_heads * tc.index_head_dim * f32b,
                        m_i * tc.index_n_heads * tc.index_head_dim * f32b,
                    )?;
                    let idx_w_lane = scratch.idx_w.byte_slice(
                        row_off * tc.index_n_heads * f32b,
                        m_i * tc.index_n_heads * f32b,
                    )?;
                    let dsa_shape = DsaTokNopeShape::new(
                        m_i,
                        tc.index_n_heads,
                        p0_i,
                        0,
                        tc.index_topk,
                        dsa_micro_batch_rows,
                    )?;
                    encode_dsa_tok_nope_score_and_select(
                        enc,
                        dsa_shape,
                        &idx_q_lane,
                        &idx_w_lane,
                        &lane.session.dsa_k_caches[full_idx],
                        &scratch.idx_scores,
                        &idx_topk_lane,
                        &idx_cnt_lane,
                    )?;
                }
                encode_dsa_mqa_paged_hd256(
                    enc,
                    &layout,
                    DsaMqaPagedLaunch {
                        layer: full_idx,
                        qheads: tc.num_attention_heads,
                        tokens: m_i,
                        q_stride,
                        out_stride: q_dim,
                        p0: p0_i,
                        topk: tc.index_topk,
                        use_indices: lane_need_sparse,
                        scale,
                    },
                    &mqa_qkv_lane,
                    kv_pool.buffer(),
                    &lane.session.page_table_buf,
                    &idx_topk_lane,
                    &idx_cnt_lane,
                    &mqa_out_lane,
                )?;
            }

            // Wave 4/5: full.o_proj || (routed_expert_norm -> barrier -> routed_expert_up_proj).
            enc.with_concurrent(|| {
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(total_tokens, hidden, q_dim),
                    &scratch.mqa_out,
                    &full.o_proj,
                    &scratch.attn_out,
                    attn_lin_0,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                encode_rmsnorm(
                    enc,
                    &scratch.moe_mix,
                    &moe.routed_expert_norm,
                    &scratch.moe_mix,
                    tc.moe_latent_size,
                    total_tokens,
                    tc.rms_norm_eps,
                )?;
                enc.memory_barrier_buffers();
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(total_tokens, hidden, tc.moe_latent_size),
                    &scratch.moe_mix,
                    &moe.routed_expert_up_proj,
                    &scratch.routed_out,
                    sc_lin_0,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                Ok(())
            })?;

            encode_wide_residual_write_read_rmsnorm_predicated(
                enc,
                wr_shape,
                &scratch.streams,
                &scratch.attn_out,
                None,
                &layer.attn_wide_res.write_logit,
                &layer.attn_wide_res.retention_logit,
                &fwr.read_logit,
                post_norm,
                &scratch.ffn_in,
                tc.wide_residual_max_forget,
                tc.rms_norm_eps,
                abort_flag,
            )?;
        }
    }

    // Serial shared-expert tail + final wide-residual write.
    let ffn_inter = moe.shared_w1.out_features();
    encode_gpu_linear(
        enc,
        LinearParams::f32_out(total_tokens, ffn_inter, hidden),
        &scratch.ffn_in,
        &moe.shared_w1,
        &scratch.ffn_hidden,
        serial_lin_scratch,
    )?;
    encode_clamped_squared_relu_f32(
        enc,
        &scratch.ffn_hidden,
        total_tokens * ffn_inter,
        tc.activation_tanh_clamp_scale,
    )?;
    encode_gpu_linear(
        enc,
        LinearParams::f32_out(total_tokens, hidden, ffn_inter),
        &scratch.ffn_hidden,
        &moe.shared_w2,
        &scratch.ffn_out,
        serial_lin_scratch,
    )?;
    encode_wide_residual_write_predicated(
        enc,
        wr_shape,
        &scratch.streams,
        &scratch.ffn_out,
        Some(&scratch.routed_out),
        &fwr.write_logit,
        &fwr.retention_logit,
        tc.wide_residual_max_forget,
        abort_flag,
    )?;
    Ok(())
}

fn read_u32_into_scratch(buf: &Buffer, count: usize, dst: &mut Vec<u32>) {
    dst.clear();
    if count == 0 {
        return;
    }
    let raw = &buf.as_bytes()[..count * size_of::<u32>()];
    dst.reserve(count);
    for chunk in raw.as_chunks::<4>().0 {
        dst.push(u32::from_le_bytes(*chunk));
    }
}

fn write_u32_slice_zero_alloc(buf: &mut Buffer, src: &[u32]) -> Result<(), GpuError> {
    let byte_len = std::mem::size_of_val(src);
    if byte_len == 0 {
        return Ok(());
    }
    let dst = buf.as_mut_bytes()?;
    if byte_len > dst.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: 0,
            len: byte_len,
            available: dst.len(),
        });
    }
    for (chunk, &val) in dst[..byte_len]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.iter())
    {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_gdp_attention_into(
    enc: &Encoder<'_>,
    tc: &crate::config::MistralLarge5TextConfig,
    gdp: &GdpGpuWeights,
    session: &MistralLarge5SessionState,
    scratch: &ScratchArena,
    attn_shared: &SharedLinearAct,
    lin_idx: usize,
    lin_scratch: LinearScratch<'_>,
    n_tok: usize,
    need_gdp_snaps: bool,
    gdp_mode: GdpExecMode<'_>,
    abort_flag: Option<&Buffer>,
) -> Result<(), MistralLarge5ModelError> {
    let lane = [BatchedLaneView {
        session,
        p0: session.position,
        row_off: 0,
        tokens: n_tok,
        gdp_mode,
        need_gdp_snaps,
    }];
    encode_gdp_attention_batched_into(
        enc,
        tc,
        gdp,
        scratch,
        &lane,
        attn_shared,
        lin_idx,
        lin_scratch,
        n_tok,
        abort_flag,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_forward_chunk_body<'dev>(
    device: &'dev Device,
    active_enc: &mut Option<Encoder<'dev>>,
    use_plain: bool,
    config: &MistralLarge5Config,
    options: &MistralLarge5RuntimeOptions,
    weights: &MistralLarge5Weights,
    io_transport: &mut PersistentWeightTransport,
    kv_pool: &Arc<KvPagePool>,
    embed_tokens: &GpuLinearWeight,
    layers: &mut [TrunkLayerGpu],
    wide_residual_readout_logit: &Buffer,
    final_norm: &Buffer,
    lm_head: &GpuLinearWeight,
    scratch: &mut ScratchArena,
    session: &MistralLarge5SessionState,
    tokens: &[u32],
    chunk_global_offset: usize,
    logit_mode: LogitMode,
    vision_injections: &[VisionInjection<'_>],
    capture_plan: Option<&MistralLarge5BlockReadoutPlan>,
    gpu_taps: Option<MistralLarge5GpuTapTarget<'_>>,
    need_all_hiddens: bool,
    gdp_mode: GdpExecMode<'_>,
    pending_gdp_rollback: Option<PendingGdpCommit>,
    mtp_h_gpu_dst: Option<&Buffer>,
    start_layer: usize,
    loaded_moe_layers: &mut usize,
) -> Result<MistralLarge5PromptOutput, MistralLarge5ModelError> {
    let tc = &config.text_config;
    let n_tok = tokens.len();
    let hidden = tc.hidden_size;
    let streams = tc.num_residual_streams;
    let p0 = session.position;
    let need_gdp_snaps = !matches!(gdp_mode, GdpExecMode::Normal);

    // 0. Prepend any deferred O(1) GPU GDP rollback onto the start of this trunk CB
    // before any layer reads `session.gdp_states` / `session.gdp_conv_histories`.
    if start_layer == 0 {
        if let Some(commit) = pending_gdp_rollback {
            if !session.gdp_states.is_empty() {
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_pending_gdp_rollback_into(enc, tc, session, commit)?;
            }
        }

        // 1. Gather token embeddings -> expand into 3 identical wide-residual streams on GPU.
        let tok_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = device.buffer_from_bytes(&tok_bytes)?;
        if vision_injections.is_empty() && hidden.is_multiple_of(4) {
            let enc = open_active_encoder(device, active_enc, use_plain)?;
            encode_embed_gather(
                enc,
                n_tok,
                tc.vocab_size,
                hidden,
                embed_tokens.as_embed_weight()?,
                &tok_buf,
                &scratch.embed_out,
            )?;
            let row_bytes = hidden * size_of::<f32>();
            for t in 0..n_tok {
                let src_off = t * row_bytes;
                for s in 0..streams {
                    let dst_off = (t * streams + s) * row_bytes;
                    encode_gdn_copy_f32_offsets(
                        enc,
                        &scratch.embed_out,
                        src_off,
                        &scratch.streams,
                        dst_off,
                        hidden,
                    )?;
                }
            }
        } else {
            {
                let enc = if use_plain {
                    device.encode_plain()?
                } else {
                    device.encode()?
                };
                encode_embed_gather(
                    &enc,
                    n_tok,
                    tc.vocab_size,
                    hidden,
                    embed_tokens.as_embed_weight()?,
                    &tok_buf,
                    &scratch.embed_out,
                )?;
                enc.finish()?;
            }
            let mut emb_host = read_f32_buf(&scratch.embed_out, n_tok * hidden)?;
            for inj in vision_injections {
                let inj_tokens = inj.embeddings.len() / hidden;
                if inj.embeddings.len() != inj_tokens * hidden {
                    return Err(MistralLarge5ModelError::InvalidInput(
                        "vision injection embeddings length not divisible by hidden_size"
                            .to_string(),
                    ));
                }
                for k in 0..inj_tokens {
                    let global_idx = inj.token_offset + k;
                    if global_idx >= chunk_global_offset && global_idx < chunk_global_offset + n_tok
                    {
                        let local = global_idx - chunk_global_offset;
                        emb_host[local * hidden..(local + 1) * hidden]
                            .copy_from_slice(&inj.embeddings[k * hidden..(k + 1) * hidden]);
                    }
                }
            }
            let mut streams_init = vec![0.0f32; n_tok * streams * hidden];
            for t in 0..n_tok {
                let src = &emb_host[t * hidden..(t + 1) * hidden];
                for s in 0..streams {
                    let dst_off = (t * streams + s) * hidden;
                    streams_init[dst_off..dst_off + hidden].copy_from_slice(src);
                }
            }
            scratch
                .streams
                .write_range(0, &f32_slice_to_bytes(&streams_init))?;
        }
    }

    let wr_shape = WideResidualShape::new(hidden, n_tok, streams)?;
    let lin_scratch = LinearScratch::new().with_activation(Some(&scratch.linear_act));
    let step_phase = if n_tok <= 16 {
        StepPhase::DecodeOrVerify
    } else if matches!(logit_mode, LogitMode::None) {
        StepPhase::IntermediatePrefillScan
    } else {
        StepPhase::FinalPrefillChunk
    };
    let use_tensor_moe = device.supports_moe_tensor_gemm() && scratch.moe_tensor_scratch.is_some();
    let max_gemv_tokens = if use_tensor_moe { 8 } else { 16 };
    let activation = MoeActivationKind::ClampedSquaredRelu {
        tanh_clamp_scale: tc.activation_tanh_clamp_scale,
    };

    let mut captured_taps: Vec<Vec<f32>> = match capture_plan {
        Some(plan) => vec![Vec::new(); plan.target_layer_ids.len()],
        None => Vec::new(),
    };

    let mut full_idx = 0usize;
    let mut lin_idx = 0usize;
    let mut moe_layer_ord = 0usize;
    for layer in layers.iter().take(start_layer) {
        match &layer.attn {
            AttnGpuWeights::Linear(_) => lin_idx += 1,
            AttnGpuWeights::Full(_) => full_idx += 1,
        }
        if matches!(layer.ffn, FfnGpuWeights::Moe(_)) {
            moe_layer_ord += 1;
        }
    }

    // 2. Execute trunk layers from `start_layer`.
    for (l, layer) in layers.iter_mut().enumerate().skip(start_layer) {
        let is_overlapped_streamed_gpu_moe = matches!(
            &layer.ffn,
            FfnGpuWeights::Moe(moe)
                if is_gpu_single_moe_format(moe.runtime.bank.format)
                    && !moe.runtime.promoted_full
        );

        if is_overlapped_streamed_gpu_moe {
            // Overlapped Streamed MXFP4 Shortcut MoE || (Attention + Shared Expert):
            //   Stage A (CB_A): pre-norms + router + down_proj + topk -> `flush_checkpoint()`
            //   Stage B (CB_B): Attention + post-attn wide-residual + Shared Expert -> `flush_nonblocking()`
            //   Stage C (CPU || CB_B): `wait_checkpoint(CB_A)` -> wave plan + Wave 0 NVMe load
            //                          -> single-wave zero-scatter `*_with_ids` into CB_C
            //   Stage D (CB_C): routed_expert_norm + up_proj + final wide-residual write -> next layer!
            let (Some(fwr), Some(post_norm), FfnGpuWeights::Moe(moe)) = (
                &layer.ffn_wide_res,
                &layer.post_attention_layernorm,
                &mut layer.ffn,
            ) else {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "inconsistent MoE metadata at layer {l}"
                )));
            };

            // Stage A: Router prefix + commit checkpoint (CB_A).
            let router_ckpt: FlushCheckpoint = {
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_wide_residual_read_rmsnorm(
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &layer.attn_wide_res.read_logit,
                    &layer.input_layernorm,
                    &scratch.attn_in,
                    tc.rms_norm_eps,
                )?;
                encode_wide_residual_read_rmsnorm(
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &moe.shortcut_read_logit,
                    &moe.shortcut_norm,
                    &scratch.shortcut_in,
                    tc.rms_norm_eps,
                )?;
                let shortcut_shared = stage_shared_linear_act(
                    device,
                    enc,
                    &scratch.shortcut_in,
                    &scratch.shared_act_f16,
                    &scratch.shared_act_row_sums,
                    n_tok,
                    hidden,
                    true,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, tc.n_routed_experts, hidden),
                    &scratch.shortcut_in,
                    &shortcut_shared,
                    &moe.gate,
                    &scratch.router_logits,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, tc.moe_latent_size, hidden),
                    &scratch.shortcut_in,
                    &shortcut_shared,
                    &moe.routed_expert_down_proj,
                    &scratch.moe_latent,
                    lin_scratch,
                )?;
                encode_moe_route_topk(
                    enc,
                    &scratch.router_logits,
                    Some(&moe.router_biases),
                    &scratch.moe_ws.topk_ids,
                    &scratch.moe_ws.topk_weights,
                    n_tok,
                    tc.n_routed_experts,
                    tc.num_experts_per_tok,
                    MoeScoringKind::Sigmoid,
                    tc.routed_scaling_factor,
                    tc.norm_topk_prob,
                )?;
                enc.flush_checkpoint()?
            };

            // Stage B: Independent Attention + post-attn wide-residual + Shared Expert (CB_B).
            match &layer.attn {
                AttnGpuWeights::Linear(gdp) => {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    let attn_shared = stage_shared_linear_act(
                        device,
                        enc,
                        &scratch.attn_in,
                        &scratch.shared_act_f16,
                        &scratch.shared_act_row_sums,
                        n_tok,
                        hidden,
                        true,
                    )?;
                    encode_gdp_attention_into(
                        enc,
                        tc,
                        gdp,
                        session,
                        scratch,
                        &attn_shared,
                        lin_idx,
                        lin_scratch,
                        n_tok,
                        need_gdp_snaps,
                        gdp_mode,
                        None,
                    )?;
                    lin_idx += 1;
                }
                AttnGpuWeights::Full(full) => {
                    let attn_shared = {
                        let enc = open_active_encoder(device, active_enc, use_plain)?;
                        stage_shared_linear_act(
                            device,
                            enc,
                            &scratch.attn_in,
                            &scratch.shared_act_f16,
                            &scratch.shared_act_row_sums,
                            n_tok,
                            hidden,
                            full.indexer.is_some(),
                        )?
                    };
                    execute_full_mqa_dsa_attention_with_encoder(
                        device,
                        active_enc,
                        use_plain,
                        kv_pool,
                        full_idx,
                        tc,
                        full,
                        &scratch.attn_in,
                        &attn_shared,
                        &session.page_table_buf,
                        &session.dsa_k_caches[full_idx],
                        &scratch.mqa_qkv,
                        &scratch.mqa_k_slice,
                        scratch.split_gguf.as_ref().map(|s| &s.mqa_v_contig),
                        &scratch.mqa_out,
                        &scratch.idx_q_normed,
                        &scratch.idx_q,
                        &scratch.idx_k,
                        &scratch.idx_w,
                        &scratch.idx_scores,
                        &scratch.idx_topk_indices,
                        &scratch.idx_key_counts,
                        &scratch.attn_out,
                        lin_scratch,
                        n_tok,
                        p0,
                        options.dsa_micro_batch_rows,
                        None,
                    )?;
                    full_idx += 1;
                }
            }
            {
                let ffn_inter = moe.shared_w1.out_features();
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_wide_residual_write_read_rmsnorm(
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &scratch.attn_out,
                    None,
                    &layer.attn_wide_res.write_logit,
                    &layer.attn_wide_res.retention_logit,
                    &fwr.read_logit,
                    post_norm,
                    &scratch.ffn_in,
                    tc.wide_residual_max_forget,
                    tc.rms_norm_eps,
                )?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(n_tok, ffn_inter, hidden),
                    &scratch.ffn_in,
                    &moe.shared_w1,
                    &scratch.ffn_hidden,
                    lin_scratch,
                )?;
                encode_clamped_squared_relu_f32(
                    enc,
                    &scratch.ffn_hidden,
                    n_tok * ffn_inter,
                    tc.activation_tanh_clamp_scale,
                )?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(n_tok, hidden, ffn_inter),
                    &scratch.ffn_hidden,
                    &moe.shared_w2,
                    &scratch.ffn_out,
                    lin_scratch,
                )?;
                // Submit CB_B asynchronously so GPU stays 100% busy while CPU routes/loads MoE!
                enc.flush_nonblocking()?;
                // Wait ONLY on CB_A (router); typically ~0 us since CB_A ran while CPU encoded CB_B.
                enc.wait_checkpoint(router_ckpt)?;
            }

            // Stage C: CPU routing & wave loads overlapped with CB_B on GPU, then encode CB_C.
            if let Some(prev_ep) = moe.runtime.pending_gpu_epoch.take() {
                moe.runtime.cache.advance_completed_epoch(prev_ep);
            }
            let num_experts = moe.runtime.bank.num_experts;
            let top_k = tc.num_experts_per_tok;
            let total_assign = n_tok * top_k;
            read_u32_into_scratch(
                &scratch.moe_ws.topk_ids,
                total_assign,
                &mut scratch.topk_ids_scratch,
            );
            moe.runtime.epoch = moe.runtime.epoch.saturating_add(1);
            let waves = moe.runtime.cache.plan_step_waves_with_phase(
                &scratch.topk_ids_scratch,
                n_tok,
                top_k,
                moe.runtime.epoch,
                step_phase,
            )?;
            if let Some(last) = waves.last() {
                moe.runtime.epoch = last.wave_epoch;
            }
            let slot_count = moe.runtime.slot_count();
            let last_wave_idx = waves.len().saturating_sub(1);
            let mut combined_in_wave = false;
            let mut layer_loaded = false;
            let mut pending_wave_ckpt: Option<(FlushCheckpoint, u64)> = None;

            for (wave_idx, wave) in waves.iter().enumerate() {
                let slot_buf_idx = wave_idx & 1;
                if wave.requires_fence_before_load {
                    if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                        let enc = open_active_encoder(device, active_enc, use_plain)?;
                        enc.wait_checkpoint(ckpt)?;
                        moe.runtime.cache.advance_completed_epoch(prev_epoch);
                    }
                }
                if !wave.loads.is_empty() {
                    if !layer_loaded {
                        layer_loaded = true;
                        *loaded_moe_layers += 1;
                    }
                    let stream_res = moe.runtime.backing.slot_pool_mut().and_then(|pool| {
                        io_transport
                            .stream_bank_wave_into_pool_cached(
                                weights,
                                &moe.runtime.bank,
                                &wave.loads,
                                pool,
                                Some(&mut moe.runtime.validated_scales),
                            )
                            .map_err(MistralLarge5ModelError::from)
                    });
                    if let Err(err) = stream_res {
                        if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                            if let Ok(enc) = open_active_encoder(device, active_enc, use_plain) {
                                let _ = enc.wait_checkpoint(ckpt);
                            }
                            moe.runtime.cache.advance_completed_epoch(prev_epoch);
                        }
                        return Err(err);
                    }
                }
                let (remapped, wave_assign) =
                    wave.remap_topk_ids(&scratch.topk_ids_scratch, num_experts);
                if wave_assign > 0 {
                    scratch.remapped_slot_ids_scratch.clear();
                    scratch
                        .remapped_slot_ids_scratch
                        .extend_from_slice(&remapped);
                    if let Err(err) = write_u32_slice_zero_alloc(
                        &mut scratch.wave_slot_ids_pair[slot_buf_idx],
                        &scratch.remapped_slot_ids_scratch,
                    ) {
                        if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                            if let Ok(enc) = open_active_encoder(device, active_enc, use_plain) {
                                let _ = enc.wait_checkpoint(ckpt);
                            }
                            moe.runtime.cache.advance_completed_epoch(prev_epoch);
                        }
                        return Err(err.into());
                    }
                }
                if let Some((ckpt, prev_epoch)) = pending_wave_ckpt.take() {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    enc.wait_checkpoint(ckpt)?;
                    moe.runtime.cache.advance_completed_epoch(prev_epoch);
                }
                if wave_assign == 0 {
                    continue;
                }
                let wave_ids_buf = &scratch.wave_slot_ids_pair[slot_buf_idx];
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                if waves.len() == 1 && wave_assign == total_assign {
                    // Single-wave zero-scatter fused-combine path (0 scatter, 0 standalone combine, 0 wait!).
                    dispatch_moe_single_with_ids(
                        enc,
                        &moe.runtime,
                        wave_ids_buf,
                        &scratch.moe_latent,
                        &scratch.moe_ws,
                        scratch.moe_tensor_scratch.as_ref(),
                        &scratch.moe_mix,
                        n_tok,
                        slot_count,
                        top_k,
                        tc.moe_latent_size,
                        tc.moe_intermediate_size,
                        activation,
                        max_gemv_tokens,
                        use_tensor_moe,
                    )?;
                    combined_in_wave = true;
                    moe.runtime.pending_gpu_epoch = Some(wave.wave_epoch);
                } else {
                    // Multi-wave streamed path: overlap Wave i GPU with Wave i+1 NVMe
                    // via ping-pong `wave_slot_ids_pair` + `flush_checkpoint()` whenever
                    // `!waves[wave_idx + 1].requires_fence_before_load`; otherwise fence
                    // via `flush_and_wait()` before overwriting evicted slots.
                    dispatch_moe_single_wave(
                        enc,
                        &moe.runtime,
                        wave_ids_buf,
                        &scratch.moe_latent,
                        &scratch.moe_ws,
                        scratch.moe_tensor_scratch.as_ref(),
                        n_tok,
                        slot_count,
                        top_k,
                        wave_assign,
                        tc.moe_latent_size,
                        tc.moe_intermediate_size,
                        activation,
                        max_gemv_tokens,
                        use_tensor_moe,
                    )?;
                    encode_moe_scatter_wave_y(
                        enc,
                        wave_ids_buf,
                        &scratch.moe_ws.assign_to_grouped,
                        &scratch.moe_ws.expert_y,
                        &scratch.wave_expert_y,
                        total_assign,
                        tc.moe_latent_size,
                        false,
                    )?;
                    if wave_idx < last_wave_idx {
                        if !waves[wave_idx + 1].requires_fence_before_load {
                            let ckpt = enc.flush_checkpoint()?;
                            pending_wave_ckpt = Some((ckpt, wave.wave_epoch));
                        } else {
                            enc.flush_and_wait()?;
                            moe.runtime.cache.advance_completed_epoch(wave.wave_epoch);
                        }
                    } else {
                        encode_moe_combine_canonical(
                            enc,
                            &scratch.wave_expert_y,
                            &scratch.identity_assign_to_grouped,
                            n_tok,
                            tc.moe_latent_size,
                            top_k,
                            false,
                            MoeCombineEpilogue::PlainOut(&scratch.moe_mix),
                        )?;
                        combined_in_wave = true;
                        moe.runtime.pending_gpu_epoch = Some(wave.wave_epoch);
                    }
                }
            }

            if !combined_in_wave {
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_moe_combine_canonical(
                    enc,
                    &scratch.wave_expert_y,
                    &scratch.identity_assign_to_grouped,
                    n_tok,
                    tc.moe_latent_size,
                    top_k,
                    false,
                    MoeCombineEpilogue::PlainOut(&scratch.moe_mix),
                )?;
            }
            moe.runtime.sync_expert_to_slot_buf()?;
            maybe_register_moe_pool_residency(device, &mut moe.runtime);

            // Stage D: Coalesced routed readout + final wide-residual merge inside CB_C.
            {
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_rmsnorm(
                    enc,
                    &scratch.moe_mix,
                    &moe.routed_expert_norm,
                    &scratch.moe_mix,
                    tc.moe_latent_size,
                    n_tok,
                    tc.rms_norm_eps,
                )?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(n_tok, hidden, tc.moe_latent_size),
                    &scratch.moe_mix,
                    &moe.routed_expert_up_proj,
                    &scratch.routed_out,
                    lin_scratch,
                )?;
                encode_wide_residual_write(
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &scratch.ffn_out,
                    Some(&scratch.routed_out),
                    &fwr.write_logit,
                    &fwr.retention_logit,
                    tc.wide_residual_max_forget,
                )?;
            }
            moe_layer_ord += 1;
        } else {
            // Non-streamed (`FullResident` MXFP4, non-MXFP4 MoE, Dense, or Attn-only) path:
            // stays inside a single coalesced encoder for `FullResident`.
            let has_routed = if let FfnGpuWeights::Moe(moe) = &mut layer.ffn {
                {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    encode_wide_residual_read_rmsnorm(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        &layer.attn_wide_res.read_logit,
                        &layer.input_layernorm,
                        &scratch.attn_in,
                        tc.rms_norm_eps,
                    )?;
                    encode_wide_residual_read_rmsnorm(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &scratch.shortcut_in,
                        tc.rms_norm_eps,
                    )?;
                    let shortcut_shared = stage_shared_linear_act(
                        device,
                        enc,
                        &scratch.shortcut_in,
                        &scratch.shared_act_f16,
                        &scratch.shared_act_row_sums,
                        n_tok,
                        hidden,
                        true,
                    )?;
                    encode_gpu_linear_shared(
                        enc,
                        LinearParams::f32_out(n_tok, tc.n_routed_experts, hidden),
                        &scratch.shortcut_in,
                        &shortcut_shared,
                        &moe.gate,
                        &scratch.router_logits,
                        lin_scratch,
                    )?;
                    encode_gpu_linear_shared(
                        enc,
                        LinearParams::f32_out(n_tok, tc.moe_latent_size, hidden),
                        &scratch.shortcut_in,
                        &shortcut_shared,
                        &moe.routed_expert_down_proj,
                        &scratch.moe_latent,
                        lin_scratch,
                    )?;
                    encode_moe_route_topk(
                        enc,
                        &scratch.router_logits,
                        Some(&moe.router_biases),
                        &scratch.moe_ws.topk_ids,
                        &scratch.moe_ws.topk_weights,
                        n_tok,
                        tc.n_routed_experts,
                        tc.num_experts_per_tok,
                        MoeScoringKind::Sigmoid,
                        tc.routed_scaling_factor,
                        tc.norm_topk_prob,
                    )?;
                    if is_gpu_single_moe_format(moe.runtime.bank.format)
                        && moe.runtime.promoted_full
                    {
                        encode_moe_single_full_resident_into(
                            device,
                            enc,
                            &moe.runtime,
                            &scratch.moe_latent,
                            &scratch.moe_mix,
                            &scratch.moe_ws,
                            scratch.moe_tensor_scratch.as_ref(),
                            n_tok,
                            tc.num_experts_per_tok,
                            tc.activation_tanh_clamp_scale,
                        )?;
                        encode_rmsnorm(
                            enc,
                            &scratch.moe_mix,
                            &moe.routed_expert_norm,
                            &scratch.moe_mix,
                            tc.moe_latent_size,
                            n_tok,
                            tc.rms_norm_eps,
                        )?;
                        encode_gpu_linear(
                            enc,
                            LinearParams::f32_out(n_tok, hidden, tc.moe_latent_size),
                            &scratch.moe_mix,
                            &moe.routed_expert_up_proj,
                            &scratch.routed_out,
                            lin_scratch,
                        )?;
                    } else {
                        flush_active_encoder(active_enc)?;
                        if execute_moe_routed_experts(
                            device,
                            weights,
                            io_transport,
                            &mut moe.runtime,
                            &scratch.moe_latent,
                            &scratch.moe_mix,
                            &scratch.moe_ws,
                            scratch.moe_tensor_scratch.as_ref(),
                            &mut scratch.wave_slot_ids_pair[moe_layer_ord & 1],
                            &scratch.wave_expert_y,
                            &scratch.identity_assign_to_grouped,
                            &mut scratch.topk_ids_scratch,
                            n_tok,
                            tc.moe_latent_size,
                            tc.moe_intermediate_size,
                            tc.num_experts_per_tok,
                            tc.activation_tanh_clamp_scale,
                            step_phase,
                        )? {
                            *loaded_moe_layers += 1;
                        }
                        let enc2 = open_active_encoder(device, active_enc, use_plain)?;
                        encode_rmsnorm(
                            enc2,
                            &scratch.moe_mix,
                            &moe.routed_expert_norm,
                            &scratch.moe_mix,
                            tc.moe_latent_size,
                            n_tok,
                            tc.rms_norm_eps,
                        )?;
                        encode_gpu_linear(
                            enc2,
                            LinearParams::f32_out(n_tok, hidden, tc.moe_latent_size),
                            &scratch.moe_mix,
                            &moe.routed_expert_up_proj,
                            &scratch.routed_out,
                            lin_scratch,
                        )?;
                    }
                }
                moe_layer_ord += 1;
                true
            } else {
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_wide_residual_read_rmsnorm(
                    enc,
                    wr_shape,
                    &scratch.streams,
                    &layer.attn_wide_res.read_logit,
                    &layer.input_layernorm,
                    &scratch.attn_in,
                    tc.rms_norm_eps,
                )?;
                false
            };

            match &layer.attn {
                AttnGpuWeights::Linear(gdp) => {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    let attn_shared = stage_shared_linear_act(
                        device,
                        enc,
                        &scratch.attn_in,
                        &scratch.shared_act_f16,
                        &scratch.shared_act_row_sums,
                        n_tok,
                        hidden,
                        true,
                    )?;
                    encode_gdp_attention_into(
                        enc,
                        tc,
                        gdp,
                        session,
                        scratch,
                        &attn_shared,
                        lin_idx,
                        lin_scratch,
                        n_tok,
                        need_gdp_snaps,
                        gdp_mode,
                        None,
                    )?;
                    lin_idx += 1;
                }
                AttnGpuWeights::Full(full) => {
                    let attn_shared = {
                        let enc = open_active_encoder(device, active_enc, use_plain)?;
                        stage_shared_linear_act(
                            device,
                            enc,
                            &scratch.attn_in,
                            &scratch.shared_act_f16,
                            &scratch.shared_act_row_sums,
                            n_tok,
                            hidden,
                            full.indexer.is_some(),
                        )?
                    };
                    execute_full_mqa_dsa_attention_with_encoder(
                        device,
                        active_enc,
                        use_plain,
                        kv_pool,
                        full_idx,
                        tc,
                        full,
                        &scratch.attn_in,
                        &attn_shared,
                        &session.page_table_buf,
                        &session.dsa_k_caches[full_idx],
                        &scratch.mqa_qkv,
                        &scratch.mqa_k_slice,
                        scratch.split_gguf.as_ref().map(|s| &s.mqa_v_contig),
                        &scratch.mqa_out,
                        &scratch.idx_q_normed,
                        &scratch.idx_q,
                        &scratch.idx_k,
                        &scratch.idx_w,
                        &scratch.idx_scores,
                        &scratch.idx_topk_indices,
                        &scratch.idx_key_counts,
                        &scratch.attn_out,
                        lin_scratch,
                        n_tok,
                        p0,
                        options.dsa_micro_batch_rows,
                        None,
                    )?;
                    full_idx += 1;
                }
            }

            match (
                &layer.ffn_wide_res,
                &layer.post_attention_layernorm,
                &layer.ffn,
            ) {
                (None, _, FfnGpuWeights::None) => {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    encode_wide_residual_write(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        &scratch.attn_out,
                        None,
                        &layer.attn_wide_res.write_logit,
                        &layer.attn_wide_res.retention_logit,
                        tc.wide_residual_max_forget,
                    )?;
                }
                (Some(fwr), Some(post_norm), ffn_w) => {
                    let (w1, w2) = match ffn_w {
                        FfnGpuWeights::Dense(d) => (&d.w1, &d.w2),
                        FfnGpuWeights::Moe(m) => (&m.shared_w1, &m.shared_w2),
                        FfnGpuWeights::None => unreachable!(),
                    };
                    let ffn_inter = w1.out_features();
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    encode_wide_residual_write_read_rmsnorm(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        &scratch.attn_out,
                        None,
                        &layer.attn_wide_res.write_logit,
                        &layer.attn_wide_res.retention_logit,
                        &fwr.read_logit,
                        post_norm,
                        &scratch.ffn_in,
                        tc.wide_residual_max_forget,
                        tc.rms_norm_eps,
                    )?;
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(n_tok, ffn_inter, hidden),
                        &scratch.ffn_in,
                        w1,
                        &scratch.ffn_hidden,
                        lin_scratch,
                    )?;
                    encode_clamped_squared_relu_f32(
                        enc,
                        &scratch.ffn_hidden,
                        n_tok * ffn_inter,
                        tc.activation_tanh_clamp_scale,
                    )?;
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(n_tok, hidden, ffn_inter),
                        &scratch.ffn_hidden,
                        w2,
                        &scratch.ffn_out,
                        lin_scratch,
                    )?;
                    encode_wide_residual_write(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        &scratch.ffn_out,
                        if has_routed {
                            Some(&scratch.routed_out)
                        } else {
                            None
                        },
                        &fwr.write_logit,
                        &fwr.retention_logit,
                        tc.wide_residual_max_forget,
                    )?;
                }
                _ => {
                    return Err(MistralLarge5ModelError::InvalidInput(format!(
                        "inconsistent FFN metadata at layer {l}"
                    )))
                }
            }
        }

        // 2e. DFlash2 `block_readout` tap capture after layer `l` completes.
        if let Some(gt) = gpu_taps {
            for (slot_idx, &target_l) in gt.target_layer_ids.iter().enumerate() {
                if target_l == l {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    encode_wide_residual_read(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        wide_residual_readout_logit,
                        gt.dst_buffers[slot_idx],
                    )?;
                }
            }
        }
        if let Some(plan) = capture_plan {
            for (slot_idx, &target_l) in plan.target_layer_ids.iter().enumerate() {
                if target_l == l {
                    let enc = open_active_encoder(device, active_enc, use_plain)?;
                    encode_wide_residual_read(
                        enc,
                        wr_shape,
                        &scratch.streams,
                        wide_residual_readout_logit,
                        &scratch.tap_buf,
                    )?;
                    flush_active_encoder(active_enc)?;
                    captured_taps[slot_idx] = read_f32_buf(&scratch.tap_buf, n_tok * hidden)?;
                }
            }
        }
    }

    // 3. Final wide-residual readout + RMSNorm + optional FP32 lm_head / GPU argmax.
    let last_h_view = scratch.final_hidden.f32_rows(n_tok - 1, 1, hidden)?;
    let needs_chunked_head = matches!(logit_mode, LogitMode::AllRows | LogitMode::GreedyAllRows)
        && n_tok > MAX_LOGITS_CHUNK_ROWS;
    {
        let enc = open_active_encoder(device, active_enc, use_plain)?;
        encode_wide_residual_read_rmsnorm(
            enc,
            wr_shape,
            &scratch.streams,
            wide_residual_readout_logit,
            final_norm,
            &scratch.final_hidden,
            tc.rms_norm_eps,
        )?;
        // Copy post-norm hidden states directly to `session.mtp.pending_h_gpu`
        // inside the same CB so `verify_mtp -> propose_mtp` avoids any 48 KiB
        // GPU->CPU->GPU hidden-state bounce.
        if let Some(dst) = mtp_h_gpu_dst {
            encode_gdn_copy_f32_offsets(enc, &scratch.final_hidden, 0, dst, 0, n_tok * hidden)?;
        }
        if !needs_chunked_head {
            match logit_mode {
                LogitMode::None => {}
                LogitMode::LastRow => {
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(1, tc.vocab_size, hidden),
                        &last_h_view,
                        lm_head,
                        &scratch.logits_buf,
                        lin_scratch,
                    )?;
                }
                LogitMode::AllRows => {
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(n_tok, tc.vocab_size, hidden),
                        &scratch.final_hidden,
                        lm_head,
                        &scratch.logits_buf,
                        lin_scratch,
                    )?;
                }
                LogitMode::GreedyLastRow => {
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(1, tc.vocab_size, hidden),
                        &last_h_view,
                        lm_head,
                        &scratch.logits_buf,
                        lin_scratch,
                    )?;
                    encode_argmax_rows_into(enc, scratch, tc.vocab_size, 1)?;
                }
                LogitMode::GreedyAllRows => {
                    encode_gpu_linear(
                        enc,
                        LinearParams::f32_out(n_tok, tc.vocab_size, hidden),
                        &scratch.final_hidden,
                        lm_head,
                        &scratch.logits_buf,
                        lin_scratch,
                    )?;
                    encode_argmax_rows_into(enc, scratch, tc.vocab_size, n_tok)?;
                }
            }
        }
    }
    flush_active_encoder(active_enc)?;

    let (all_h, last_hidden) = if need_all_hiddens {
        let all = read_f32_buf(&scratch.final_hidden, n_tok * hidden)?;
        let last = all[(n_tok - 1) * hidden..n_tok * hidden].to_vec();
        (Some(all), last)
    } else if matches!(
        logit_mode,
        LogitMode::GreedyLastRow | LogitMode::GreedyAllRows
    ) && (session.mtp.is_none() || mtp_h_gpu_dst.is_some())
    {
        (None, Vec::new())
    } else {
        (None, read_f32_buf(&last_h_view, hidden)?)
    };

    let (logits, greedy_tokens) = if needs_chunked_head {
        let mut all_logits = if matches!(logit_mode, LogitMode::AllRows) {
            Vec::with_capacity(n_tok * tc.vocab_size)
        } else {
            Vec::new()
        };
        let mut all_greedy = if matches!(logit_mode, LogitMode::GreedyAllRows) {
            Vec::with_capacity(n_tok)
        } else {
            Vec::new()
        };
        let mut row_start = 0usize;
        while row_start < n_tok {
            let chunk_rows = (n_tok - row_start).min(MAX_LOGITS_CHUNK_ROWS);
            let h_slice = scratch
                .final_hidden
                .f32_rows(row_start, chunk_rows, hidden)?;
            {
                let enc = open_active_encoder(device, active_enc, use_plain)?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(chunk_rows, tc.vocab_size, hidden),
                    &h_slice,
                    lm_head,
                    &scratch.logits_buf,
                    lin_scratch,
                )?;
                if matches!(logit_mode, LogitMode::GreedyAllRows) {
                    encode_argmax_rows_into(enc, scratch, tc.vocab_size, chunk_rows)?;
                }
            }
            flush_active_encoder(active_enc)?;
            match logit_mode {
                LogitMode::AllRows => {
                    let chunk = read_f32_buf(&scratch.logits_buf, chunk_rows * tc.vocab_size)?;
                    all_logits.extend_from_slice(&chunk);
                }
                LogitMode::GreedyAllRows => {
                    let ids = read_u32_buf(&scratch.greedy_ids_buf, chunk_rows)?;
                    all_greedy.extend_from_slice(&ids);
                }
                _ => unreachable!(),
            }
            row_start += chunk_rows;
        }
        (all_logits, all_greedy)
    } else {
        match logit_mode {
            LogitMode::None => (Vec::new(), Vec::new()),
            LogitMode::LastRow => (
                read_f32_buf(&scratch.logits_buf, tc.vocab_size)?,
                Vec::new(),
            ),
            LogitMode::AllRows => (
                read_f32_buf(&scratch.logits_buf, n_tok * tc.vocab_size)?,
                Vec::new(),
            ),
            LogitMode::GreedyLastRow => (Vec::new(), read_u32_buf(&scratch.greedy_ids_buf, 1)?),
            LogitMode::GreedyAllRows => (Vec::new(), read_u32_buf(&scratch.greedy_ids_buf, n_tok)?),
        }
    };

    Ok(MistralLarge5PromptOutput {
        logits,
        greedy_tokens,
        last_hidden,
        all_hiddens: all_h,
        block_readout_taps: captured_taps,
    })
}

const fn is_q3_g64_bf16(format: ExpertBankFormat) -> bool {
    matches!(
        format,
        ExpertBankFormat::Affine {
            bits: QuantBits::Q3,
            scale_dtype: crate::weights::Dtype::Bf16,
        }
    )
}

const fn is_gpu_single_moe_format(format: ExpertBankFormat) -> bool {
    matches!(
        format,
        ExpertBankFormat::Mxfp4 | ExpertBankFormat::Ggml { .. }
    ) || is_q3_g64_bf16(format)
}

enum SingleMoeSlotViews<'a> {
    Mxfp4 {
        w1_packed: &'a Buffer,
        w1_scales: &'a Buffer,
        w2_packed: &'a Buffer,
        w2_scales: &'a Buffer,
    },
    Q3G64 {
        w1_packed: &'a Buffer,
        w1_scales: &'a Buffer,
        w1_biases: &'a Buffer,
        w2_packed: &'a Buffer,
        w2_scales: &'a Buffer,
        w2_biases: &'a Buffer,
    },
    Ggml {
        up: GgmlMoeWeightSlice<'a>,
        down: GgmlMoeWeightSlice<'a>,
    },
}

fn extract_single_moe_slot_views(
    runtime: &MoeLayerRuntime,
) -> Result<SingleMoeSlotViews<'_>, MistralLarge5ModelError> {
    match &runtime.backing {
        MoePoolBacking::ZeroCopyGgml {
            up_buf,
            up_format,
            up_base_offset,
            up_expert_stride,
            up_row_stride,
            down_buf,
            down_format,
            down_base_offset,
            down_expert_stride,
            down_row_stride,
            ..
        } => Ok(SingleMoeSlotViews::Ggml {
            up: GgmlMoeWeightSlice {
                buffer: up_buf,
                format: *up_format,
                base_byte_offset: *up_base_offset,
                expert_stride_bytes: *up_expert_stride,
                row_stride_bytes: *up_row_stride,
            },
            down: GgmlMoeWeightSlice {
                buffer: down_buf,
                format: *down_format,
                base_byte_offset: *down_base_offset,
                expert_stride_bytes: *down_expert_stride,
                row_stride_bytes: *down_row_stride,
            },
        }),
        MoePoolBacking::SlotPool(pool) => {
            if let ExpertBankFormat::Ggml {
                up_format,
                down_format,
            } = runtime.bank.format
            {
                let (up_buf, down_buf) = pool.raw_single_buffers()?;
                let up = GgmlMoeWeightSlice::new(
                    up_buf,
                    up_format,
                    runtime.bank.moe_intermediate_size,
                    runtime.bank.latent_size,
                )?;
                let down = GgmlMoeWeightSlice::new(
                    down_buf,
                    down_format,
                    runtime.bank.latent_size,
                    runtime.bank.moe_intermediate_size,
                )?;
                return Ok(SingleMoeSlotViews::Ggml { up, down });
            }
            match (pool.w1_view()?, pool.w2_view()) {
                (
                    MoeExpertWeights::Mxfp4 {
                        packed: w1_packed,
                        scales: w1_scales,
                    },
                    MoeExpertWeights::Mxfp4 {
                        packed: w2_packed,
                        scales: w2_scales,
                    },
                ) => Ok(SingleMoeSlotViews::Mxfp4 {
                    w1_packed,
                    w1_scales,
                    w2_packed,
                    w2_scales,
                }),
                (
                    MoeExpertWeights::Affine {
                        bits: 3,
                        packed: w1_packed,
                        scales: w1_scales,
                        biases: w1_biases,
                    },
                    MoeExpertWeights::Affine {
                        bits: 3,
                        packed: w2_packed,
                        scales: w2_scales,
                        biases: w2_biases,
                    },
                ) => Ok(SingleMoeSlotViews::Q3G64 {
                    w1_packed,
                    w1_scales,
                    w1_biases,
                    w2_packed,
                    w2_scales,
                    w2_biases,
                }),
                _ => Err(MistralLarge5ModelError::Weights(
                    MistralLarge5WeightsError::UnsupportedQuantization(
                        "single-matrix GPU MoE dispatch requires MXFP4, Q3G64, or GGML slot pool"
                            .to_string(),
                    ),
                )),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_q3_planned_combine(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), MistralLarge5ModelError> {
    metal::nn::encode_moe_q3_g64_single_indirect_gemv_planned_combine(
        encoder,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        out,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_q3_gemv_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), MistralLarge5ModelError> {
    metal::nn::encode_moe_q3_g64_single_indirect_gemv_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_q3_prefill_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    tensor_scratch: Option<&MoeTensorPrefillScratch>,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    use_tensor_moe: bool,
) -> Result<(), MistralLarge5ModelError> {
    if use_tensor_moe {
        metal::nn::encode_moe_q3_g64_single_bucketed_tensor_wave(
            encoder,
            topk_ids_buf,
            x,
            w1_packed,
            w1_scales,
            w1_biases,
            w2_packed,
            w2_scales,
            w2_biases,
            ws,
            tensor_scratch.expect("use_tensor_moe requires moe_tensor_scratch"),
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )?;
    } else {
        metal::nn::encode_moe_q3_g64_single_bucketed_mma_wave(
            encoder,
            topk_ids_buf,
            x,
            w1_packed,
            w1_scales,
            w1_biases,
            w2_packed,
            w2_scales,
            w2_biases,
            ws,
            num_tokens,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_single_planned_combine(
    enc: &Encoder<'_>,
    runtime: &MoeLayerRuntime,
    x: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), MistralLarge5ModelError> {
    match extract_single_moe_slot_views(runtime)? {
        SingleMoeSlotViews::Mxfp4 {
            w1_packed,
            w1_scales,
            w2_packed,
            w2_scales,
        } => {
            encode_moe_mxfp4_single_indirect_gemv_planned_combine(
                enc,
                x,
                w1_packed,
                w1_scales,
                w2_packed,
                w2_scales,
                ws,
                out,
                num_tokens,
                slot_count,
                top_k,
                hidden_size,
                intermediate_size,
                activation,
            )?;
            Ok(())
        }
        SingleMoeSlotViews::Q3G64 {
            w1_packed,
            w1_scales,
            w1_biases,
            w2_packed,
            w2_scales,
            w2_biases,
        } => dispatch_moe_q3_planned_combine(
            enc,
            x,
            w1_packed,
            w1_scales,
            w1_biases,
            w2_packed,
            w2_scales,
            w2_biases,
            ws,
            out,
            num_tokens,
            slot_count,
            top_k,
            hidden_size,
            intermediate_size,
            activation,
        ),
        SingleMoeSlotViews::Ggml { up, down } => {
            encode_ggml_moe_single_indirect_gemv_planned_combine(
                enc,
                x,
                up,
                down,
                ws,
                num_tokens,
                slot_count,
                top_k,
                hidden_size,
                intermediate_size,
                activation,
                MoeCombineEpilogue::PlainOut(out),
            )?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_single_wave(
    enc: &Encoder<'_>,
    runtime: &MoeLayerRuntime,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    ws: &MoeGroupedWorkspace,
    tensor_scratch: Option<&MoeTensorPrefillScratch>,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    max_gemv_tokens: usize,
    use_tensor_moe: bool,
) -> Result<(), MistralLarge5ModelError> {
    match extract_single_moe_slot_views(runtime)? {
        SingleMoeSlotViews::Mxfp4 {
            w1_packed,
            w1_scales,
            w2_packed,
            w2_scales,
        } => {
            if num_tokens <= max_gemv_tokens {
                encode_moe_mxfp4_single_indirect_gemv_wave(
                    enc,
                    topk_ids_buf,
                    x,
                    w1_packed,
                    w1_scales,
                    w2_packed,
                    w2_scales,
                    ws,
                    num_tokens,
                    slot_count,
                    top_k,
                    wave_assign,
                    hidden_size,
                    intermediate_size,
                    activation,
                )?;
            } else if use_tensor_moe {
                encode_moe_mxfp4_single_bucketed_tensor_wave(
                    enc,
                    topk_ids_buf,
                    x,
                    w1_packed,
                    w1_scales,
                    w2_packed,
                    w2_scales,
                    ws,
                    tensor_scratch.expect("checked"),
                    num_tokens,
                    slot_count,
                    top_k,
                    wave_assign,
                    hidden_size,
                    intermediate_size,
                    activation,
                )?;
            } else {
                encode_moe_mxfp4_single_bucketed_mma_wave(
                    enc,
                    topk_ids_buf,
                    x,
                    w1_packed,
                    w1_scales,
                    w2_packed,
                    w2_scales,
                    ws,
                    num_tokens,
                    slot_count,
                    top_k,
                    wave_assign,
                    hidden_size,
                    intermediate_size,
                    activation,
                )?;
            }
            Ok(())
        }
        SingleMoeSlotViews::Q3G64 {
            w1_packed,
            w1_scales,
            w1_biases,
            w2_packed,
            w2_scales,
            w2_biases,
        } => {
            if num_tokens <= max_gemv_tokens {
                dispatch_moe_q3_gemv_wave(
                    enc,
                    topk_ids_buf,
                    x,
                    w1_packed,
                    w1_scales,
                    w1_biases,
                    w2_packed,
                    w2_scales,
                    w2_biases,
                    ws,
                    num_tokens,
                    slot_count,
                    top_k,
                    wave_assign,
                    hidden_size,
                    intermediate_size,
                    activation,
                )
            } else {
                dispatch_moe_q3_prefill_wave(
                    enc,
                    topk_ids_buf,
                    x,
                    w1_packed,
                    w1_scales,
                    w1_biases,
                    w2_packed,
                    w2_scales,
                    w2_biases,
                    ws,
                    tensor_scratch,
                    num_tokens,
                    slot_count,
                    top_k,
                    wave_assign,
                    hidden_size,
                    intermediate_size,
                    activation,
                    use_tensor_moe,
                )
            }
        }
        SingleMoeSlotViews::Ggml { up, down } => {
            encode_ggml_moe_single_wave(
                enc,
                topk_ids_buf,
                x,
                up,
                down,
                ws,
                num_tokens,
                slot_count,
                top_k,
                wave_assign,
                hidden_size,
                intermediate_size,
                activation,
            )?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_single_with_ids(
    enc: &Encoder<'_>,
    runtime: &MoeLayerRuntime,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    ws: &MoeGroupedWorkspace,
    tensor_scratch: Option<&MoeTensorPrefillScratch>,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
    max_gemv_tokens: usize,
    use_tensor_moe: bool,
) -> Result<(), MistralLarge5ModelError> {
    let total_assign = num_tokens * top_k;
    dispatch_moe_single_wave(
        enc,
        runtime,
        topk_ids_buf,
        x,
        ws,
        tensor_scratch,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
        max_gemv_tokens,
        use_tensor_moe,
    )?;
    enc.memory_barrier_buffers();
    encode_moe_combine_canonical(
        enc,
        &ws.expert_y,
        &ws.assign_to_grouped,
        num_tokens,
        hidden_size,
        top_k,
        false,
        MoeCombineEpilogue::PlainOut(out),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_single_full_resident_into(
    device: &Device,
    enc: &metal::nn::Encoder<'_>,
    runtime: &MoeLayerRuntime,
    latent_in: &Buffer,
    moe_mix_out: &Buffer,
    ws: &MoeGroupedWorkspace,
    tensor_scratch: Option<&MoeTensorPrefillScratch>,
    num_tokens: usize,
    top_k: usize,
    clamp_scale: f32,
) -> Result<(), MistralLarge5ModelError> {
    let activation = MoeActivationKind::ClampedSquaredRelu {
        tanh_clamp_scale: clamp_scale,
    };
    let use_tensor = device.supports_moe_tensor_gemm() && tensor_scratch.is_some();
    let max_gemv_tokens = if use_tensor { 8 } else { 16 };
    dispatch_moe_single_with_ids(
        enc,
        runtime,
        &ws.topk_ids,
        latent_in,
        ws,
        tensor_scratch,
        moe_mix_out,
        num_tokens,
        runtime.bank.num_experts,
        top_k,
        runtime.bank.latent_size,
        runtime.bank.moe_intermediate_size,
        activation,
        max_gemv_tokens,
        use_tensor,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_moe_routed_experts(
    device: &Device,
    weights: &MistralLarge5Weights,
    io_transport: &mut PersistentWeightTransport,
    runtime: &mut MoeLayerRuntime,
    latent_in: &Buffer,
    moe_mix_out: &Buffer,
    ws: &MoeGroupedWorkspace,
    tensor_scratch: Option<&MoeTensorPrefillScratch>,
    wave_slot_ids_buf: &mut Buffer,
    wave_expert_y_buf: &Buffer,
    identity_assign_buf: &Buffer,
    topk_ids_scratch: &mut Vec<u32>,
    num_tokens: usize,
    latent_size: usize,
    moe_inter: usize,
    top_k: usize,
    clamp_scale: f32,
    phase: StepPhase,
) -> Result<bool, MistralLarge5ModelError> {
    let activation = MoeActivationKind::ClampedSquaredRelu {
        tanh_clamp_scale: clamp_scale,
    };
    let num_experts = runtime.bank.num_experts;
    let total_assign = num_tokens * top_k;

    if is_gpu_single_moe_format(runtime.bank.format) {
        let use_tensor = device.supports_moe_tensor_gemm() && tensor_scratch.is_some();
        let max_gemv_tokens = if use_tensor { 8 } else { 16 };
        if runtime.promoted_full {
            let enc = device.encode()?;
            encode_moe_single_full_resident_into(
                device,
                &enc,
                runtime,
                latent_in,
                moe_mix_out,
                ws,
                tensor_scratch,
                num_tokens,
                top_k,
                clamp_scale,
            )?;
            enc.finish()?;
            return Ok(false);
        }

        // Context-First Default-Lazy multi-wave streamed GPU MoE path (lossless down to `slots == top_k`).
        read_u32_into_scratch(&ws.topk_ids, total_assign, topk_ids_scratch);
        runtime.epoch = runtime.epoch.saturating_add(1);
        let waves = runtime.cache.plan_step_waves_with_phase(
            topk_ids_scratch,
            num_tokens,
            top_k,
            runtime.epoch,
            phase,
        )?;
        if let Some(last) = waves.last() {
            runtime.epoch = last.wave_epoch;
        }
        let slot_count = runtime.slot_count();
        let last_wave_idx = waves.len().saturating_sub(1);
        let mut combined_in_wave = false;
        let mut loaded_any = false;

        for (wave_idx, wave) in waves.iter().enumerate() {
            if !wave.loads.is_empty() {
                loaded_any = true;
                let pool = runtime.backing.slot_pool_mut()?;
                io_transport.stream_bank_wave_into_pool_cached(
                    weights,
                    &runtime.bank,
                    &wave.loads,
                    pool,
                    Some(&mut runtime.validated_scales),
                )?;
            }
            let (remapped, wave_assign) = wave.remap_topk_ids(topk_ids_scratch, num_experts);
            if wave_assign == 0 {
                continue;
            }
            write_u32_slice_zero_alloc(wave_slot_ids_buf, &remapped)?;

            let enc = device.encode_plain()?;
            if waves.len() == 1 && wave_assign == total_assign {
                dispatch_moe_single_with_ids(
                    &enc,
                    runtime,
                    wave_slot_ids_buf,
                    latent_in,
                    ws,
                    tensor_scratch,
                    moe_mix_out,
                    num_tokens,
                    slot_count,
                    top_k,
                    latent_size,
                    moe_inter,
                    activation,
                    max_gemv_tokens,
                    use_tensor,
                )?;
                combined_in_wave = true;
            } else {
                dispatch_moe_single_wave(
                    &enc,
                    runtime,
                    wave_slot_ids_buf,
                    latent_in,
                    ws,
                    tensor_scratch,
                    num_tokens,
                    slot_count,
                    top_k,
                    wave_assign,
                    latent_size,
                    moe_inter,
                    activation,
                    max_gemv_tokens,
                    use_tensor,
                )?;
                encode_moe_scatter_wave_y(
                    &enc,
                    wave_slot_ids_buf,
                    &ws.assign_to_grouped,
                    &ws.expert_y,
                    wave_expert_y_buf,
                    total_assign,
                    latent_size,
                    false,
                )?;
                if wave_idx == last_wave_idx {
                    encode_moe_combine_canonical(
                        &enc,
                        wave_expert_y_buf,
                        identity_assign_buf,
                        num_tokens,
                        latent_size,
                        top_k,
                        false,
                        MoeCombineEpilogue::PlainOut(moe_mix_out),
                    )?;
                    combined_in_wave = true;
                }
            }
            enc.finish()?;
            runtime.cache.advance_completed_epoch(wave.wave_epoch);
        }

        if !combined_in_wave {
            let enc = device.encode_plain()?;
            encode_moe_combine_canonical(
                &enc,
                wave_expert_y_buf,
                identity_assign_buf,
                num_tokens,
                latent_size,
                top_k,
                false,
                MoeCombineEpilogue::PlainOut(moe_mix_out),
            )?;
            enc.finish()?;
        }

        runtime.sync_expert_to_slot_buf()?;
        maybe_register_moe_pool_residency(device, runtime);
        return Ok(loaded_any);
    }

    // SLOW PATH (non-MXFP4 affine/BF16/F32 single-matrix routed experts): `crates/metal`
    // single-matrix grouped MoE kernels specialize on native OCP MXFP4. Third-party checkpoints
    // storing routed experts in affine/BF16/F32 execute per-expert on host FP32 with exact
    // ClampedSquaredRelu parity.
    let topk_ids = read_u32_buf(&ws.topk_ids, total_assign)?;
    let topk_wts = read_f32_buf(&ws.topk_weights, total_assign)?;
    let latent_host = read_f32_buf(latent_in, num_tokens * latent_size)?;
    let mut mix = vec![0.0f32; num_tokens * latent_size];
    for t in 0..num_tokens {
        let x_row = &latent_host[t * latent_size..(t + 1) * latent_size];
        for k in 0..top_k {
            let eid = topk_ids[t * top_k + k] as usize;
            let wt = topk_wts[t * top_k + k];
            let w1 = decode_expert_matrix(weights, &runtime.bank, true, eid)?;
            let w2 = decode_expert_matrix(weights, &runtime.bank, false, eid)?;
            let mut h = vec![0.0f32; moe_inter];
            for o in 0..moe_inter {
                let row = &w1[o * latent_size..(o + 1) * latent_size];
                let dot: f64 = x_row
                    .iter()
                    .zip(row.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                h[o] = clamped_squared_relu_f64(dot, f64::from(clamp_scale)) as f32;
            }
            for o in 0..latent_size {
                let row = &w2[o * moe_inter..(o + 1) * moe_inter];
                let dot: f64 = h
                    .iter()
                    .zip(row.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                mix[t * latent_size + o] += wt * (dot as f32);
            }
        }
    }
    let mut dst_buf = moe_mix_out.clone();
    dst_buf.write_range(0, &f32_slice_to_bytes(&mix))?;
    Ok(false)
}

fn open_active_encoder<'dev, 'slot>(
    device: &'dev Device,
    active_enc: &'slot mut Option<Encoder<'dev>>,
    use_plain: bool,
) -> Result<&'slot Encoder<'dev>, MistralLarge5ModelError> {
    if active_enc.is_none() {
        *active_enc = Some(if use_plain {
            device.encode_plain()?
        } else {
            device.encode()?
        });
    }
    Ok(active_enc.as_ref().expect("active encoder initialized"))
}

fn flush_active_encoder(
    active_enc: &mut Option<Encoder<'_>>,
) -> Result<(), MistralLarge5ModelError> {
    if let Some(enc) = active_enc.take() {
        enc.finish()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_full_mqa_dsa_attention_with_encoder<'dev>(
    device: &'dev Device,
    active_enc: &mut Option<Encoder<'dev>>,
    use_plain: bool,
    kv_pool: &Arc<KvPagePool>,
    attn_layer_idx: usize,
    tc: &crate::config::MistralLarge5TextConfig,
    full: &FullAttnGpuWeights,
    attn_in: &Buffer,
    attn_shared: &SharedLinearAct,
    page_table_buf: &Buffer,
    dsa_k_cache: &Buffer,
    mqa_qkv: &Buffer,
    mqa_k_slice: &Buffer,
    mqa_v_contig: Option<&Buffer>,
    mqa_out: &Buffer,
    idx_q_normed: &Buffer,
    idx_q: &Buffer,
    idx_k: &Buffer,
    idx_w: &Buffer,
    idx_scores: &Buffer,
    idx_topk_indices: &Buffer,
    idx_key_counts: &Buffer,
    attn_out: &Buffer,
    lin_scratch: LinearScratch<'_>,
    n_tok: usize,
    p0: usize,
    dsa_micro_batch_rows: usize,
    abort_flag: Option<&Buffer>,
) -> Result<(), MistralLarge5ModelError> {
    let qkv_dim = tc.full_attn_qkv_dim();
    let q_dim = tc.full_attn_q_dim();
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    let hd = tc.head_dim;
    let layout = kv_pool.layout();
    let is_split = matches!(full.qkv, FullAttnQkvGpuWeights::Split(_));
    let q_stride = if is_split { q_dim } else { qkv_dim };
    let need_sparse = full.indexer.is_some() && (p0 + n_tok > tc.index_topk);

    // Coalesced inside the caller's open GPU compute encoder: QKV -> V strided write ->
    // GPU K slice + NoPE write -> optional DSA indexer + score/select -> paged MQA -> o_proj
    // (ZERO CPU syncs and ZERO extra command buffers on canonical `hd=256` `Bf16`/`Int8`!).
    {
        let enc = open_active_encoder(device, active_enc, use_plain)?;
        match &full.qkv {
            FullAttnQkvGpuWeights::Fused(qkv_proj) => {
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, qkv_dim, tc.hidden_size),
                    attn_in,
                    attn_shared,
                    qkv_proj,
                    mqa_qkv,
                    lin_scratch,
                )?;
                if abort_flag.is_some() {
                    encode_cache_write_v_paged_strided_predicated(
                        enc,
                        layout,
                        attn_layer_idx,
                        mqa_qkv,
                        0,
                        qkv_dim,
                        q_dim + hd,
                        kv_pool.buffer(),
                        page_table_buf,
                        n_tok,
                        p0,
                        abort_flag,
                    )?;
                } else {
                    encode_cache_write_v_paged_strided(
                        enc,
                        layout,
                        attn_layer_idx,
                        mqa_qkv,
                        0,
                        qkv_dim,
                        q_dim + hd,
                        kv_pool.buffer(),
                        page_table_buf,
                        n_tok,
                        p0,
                    )?;
                }
                if n_tok == 1 {
                    if abort_flag.is_some() {
                        encode_rope_k_paged_predicated(
                            enc,
                            layout,
                            attn_layer_idx,
                            mqa_qkv,
                            q_dim * size_of::<f32>(),
                            kv_pool.buffer(),
                            page_table_buf,
                            1,
                            p0,
                            0,
                            0,
                            1.0,
                            abort_flag,
                        )?;
                    } else {
                        encode_rope_k_paged(
                            enc,
                            layout,
                            attn_layer_idx,
                            mqa_qkv,
                            q_dim * size_of::<f32>(),
                            kv_pool.buffer(),
                            page_table_buf,
                            1,
                            p0,
                            0,
                            0,
                            1.0,
                        )?;
                    }
                } else {
                    // GPU strided K slice (`mqa_qkv` is allocated with `+ q_dim` floats trailing padding
                    // so `byte_slice(q_dim * 4, n_tok * qkv_dim * 4)` is strictly in-bounds and 16B-aligned).
                    let k_shifted = mqa_qkv
                        .byte_slice(q_dim * size_of::<f32>(), n_tok * qkv_dim * size_of::<f32>())?;
                    encode_slice_cols_f32(enc, &k_shifted, mqa_k_slice, n_tok, qkv_dim, hd)?;
                    if abort_flag.is_some() {
                        encode_rope_k_paged_predicated(
                            enc,
                            layout,
                            attn_layer_idx,
                            mqa_k_slice,
                            0,
                            kv_pool.buffer(),
                            page_table_buf,
                            n_tok,
                            p0,
                            0,
                            0,
                            1.0,
                            abort_flag,
                        )?;
                    } else {
                        encode_rope_k_paged(
                            enc,
                            layout,
                            attn_layer_idx,
                            mqa_k_slice,
                            0,
                            kv_pool.buffer(),
                            page_table_buf,
                            n_tok,
                            p0,
                            0,
                            0,
                            1.0,
                        )?;
                    }
                }
            }
            FullAttnQkvGpuWeights::Split(sp) => {
                let FullAttnSplitQkvGpuWeights { wq, wk, wv } = sp.as_ref();
                let v_buf = mqa_v_contig.ok_or_else(|| {
                    MistralLarge5ModelError::InvalidInput(
                        "missing mqa_v_contig scratch for split FullAttn".into(),
                    )
                })?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, q_dim, tc.hidden_size),
                    attn_in,
                    attn_shared,
                    wq,
                    mqa_qkv,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, kv_dim, tc.hidden_size),
                    attn_in,
                    attn_shared,
                    wk,
                    mqa_k_slice,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, kv_dim, tc.hidden_size),
                    attn_in,
                    attn_shared,
                    wv,
                    v_buf,
                    lin_scratch,
                )?;
                if abort_flag.is_some() {
                    encode_cache_write_v_paged_strided_predicated(
                        enc,
                        layout,
                        attn_layer_idx,
                        v_buf,
                        0,
                        kv_dim,
                        0,
                        kv_pool.buffer(),
                        page_table_buf,
                        n_tok,
                        p0,
                        abort_flag,
                    )?;
                    encode_rope_k_paged_predicated(
                        enc,
                        layout,
                        attn_layer_idx,
                        mqa_k_slice,
                        0,
                        kv_pool.buffer(),
                        page_table_buf,
                        n_tok,
                        p0,
                        0,
                        0,
                        1.0,
                        abort_flag,
                    )?;
                } else {
                    encode_cache_write_v_paged_strided(
                        enc,
                        layout,
                        attn_layer_idx,
                        v_buf,
                        0,
                        kv_dim,
                        0,
                        kv_pool.buffer(),
                        page_table_buf,
                        n_tok,
                        p0,
                    )?;
                    encode_rope_k_paged(
                        enc,
                        layout,
                        attn_layer_idx,
                        mqa_k_slice,
                        0,
                        kv_pool.buffer(),
                        page_table_buf,
                        n_tok,
                        p0,
                        0,
                        0,
                        1.0,
                    )?;
                }
            }
        }
        if let Some(idx) = &full.indexer {
            encode_gpu_linear_shared(
                enc,
                LinearParams::f32_out(n_tok, tc.index_head_dim, tc.hidden_size),
                attn_in,
                attn_shared,
                &idx.wk,
                idx_k,
                lin_scratch,
            )?;
            if abort_flag.is_some() {
                encode_dsa_tok_k_norm_store_predicated(
                    enc,
                    idx_k,
                    &idx.k_norm_w,
                    &idx.k_norm_b,
                    dsa_k_cache,
                    n_tok,
                    p0,
                    0,
                    tc.indexer_norm_eps,
                    abort_flag,
                )?;
            } else {
                encode_dsa_tok_k_norm_store(
                    enc,
                    idx_k,
                    &idx.k_norm_w,
                    &idx.k_norm_b,
                    dsa_k_cache,
                    n_tok,
                    p0,
                    0,
                    tc.indexer_norm_eps,
                )?;
            }
            if need_sparse {
                encode_dsa_tok_layernorm(
                    enc,
                    attn_in,
                    &idx.q_input_norm_w,
                    &idx.q_input_norm_b,
                    idx_q_normed,
                    n_tok,
                    tc.hidden_size,
                    tc.indexer_norm_eps,
                )?;
                encode_gpu_linear(
                    enc,
                    LinearParams::f32_out(
                        n_tok,
                        tc.index_n_heads * tc.index_head_dim,
                        tc.hidden_size,
                    ),
                    idx_q_normed,
                    &idx.wq_b,
                    idx_q,
                    lin_scratch,
                )?;
                encode_gpu_linear_shared(
                    enc,
                    LinearParams::f32_out(n_tok, tc.index_n_heads, tc.hidden_size),
                    attn_in,
                    attn_shared,
                    &idx.weights_proj,
                    idx_w,
                    lin_scratch,
                )?;
                let dsa_shape = DsaTokNopeShape::new(
                    n_tok,
                    tc.index_n_heads,
                    p0,
                    0,
                    tc.index_topk,
                    dsa_micro_batch_rows,
                )?;
                encode_dsa_tok_nope_score_and_select(
                    enc,
                    dsa_shape,
                    idx_q,
                    idx_w,
                    dsa_k_cache,
                    idx_scores,
                    idx_topk_indices,
                    idx_key_counts,
                )?;
            }
        }
    }

    let scale = (hd as f32).sqrt().recip();
    if hd == 256 && matches!(layout.format, KvFormat::Bf16 | KvFormat::Int8) {
        let enc = open_active_encoder(device, active_enc, use_plain)?;
        encode_dsa_mqa_paged_hd256(
            enc,
            &layout,
            DsaMqaPagedLaunch {
                layer: attn_layer_idx,
                qheads: tc.num_attention_heads,
                tokens: n_tok,
                q_stride,
                out_stride: q_dim,
                p0,
                topk: tc.index_topk,
                use_indices: need_sparse,
                scale,
            },
            mqa_qkv,
            kv_pool.buffer(),
            page_table_buf,
            idx_topk_indices,
            idx_key_counts,
            mqa_out,
        )?;
        encode_gpu_linear(
            enc,
            LinearParams::f32_out(n_tok, tc.hidden_size, q_dim),
            mqa_out,
            &full.o_proj,
            attn_out,
            lin_scratch,
        )?;
    } else {
        // SLOW PATH (synthetic non-256 `head_dim` or `KvFormat::Fp32` tests): `dsa_mqa_paged_hd256`
        // specializes on canonical `head_dim = 256` `Bf16`/`Int8`. Fall back to exact host MQA
        // over the paged pool for smaller synthetic unit-test geometries.
        flush_active_encoder(active_enc)?;
        let qkv_host = read_f32_buf(mqa_qkv, n_tok * q_stride)?;
        let indices_host = if need_sparse {
            Some((
                read_i32_buf(idx_topk_indices, n_tok * tc.index_topk)?,
                read_u32_buf(idx_key_counts, n_tok)?,
            ))
        } else {
            None
        };
        let total_kv = p0 + n_tok;
        let (k_all, v_all) = read_paged_kv_f32(kv_pool, attn_layer_idx, page_table_buf, total_kv)?;
        let mut mixed = vec![0.0f32; n_tok * q_dim];
        for t in 0..n_tok {
            let max_k = p0 + t + 1;
            let selected: Vec<usize> = if let Some((ref inds, ref cnts)) = indices_host {
                let c = (cnts[t] as usize).min(tc.index_topk);
                inds[t * tc.index_topk..t * tc.index_topk + c]
                    .iter()
                    .filter_map(|&v| if v >= 0 { Some(v as usize) } else { None })
                    .collect()
            } else {
                (0..max_k).collect()
            };
            for h in 0..tc.num_attention_heads {
                let q_row = &qkv_host[t * q_stride + h * hd..t * q_stride + (h + 1) * hd];
                let mut scores = Vec::with_capacity(selected.len());
                let mut max_s = f64::NEG_INFINITY;
                for &j in &selected {
                    let k_row = &k_all[j * hd..(j + 1) * hd];
                    let dot: f64 = q_row
                        .iter()
                        .zip(k_row.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let s = dot * f64::from(scale);
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let out_row = &mut mixed[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                for (&s, &j) in scores.iter().zip(selected.iter()) {
                    let w = (s / sum_e) as f32;
                    let v_row = &v_all[j * hd..(j + 1) * hd];
                    for d in 0..hd {
                        out_row[d] += w * v_row[d];
                    }
                }
            }
        }
        let mut mqa_out_mut = mqa_out.clone();
        mqa_out_mut.write_range(0, &f32_slice_to_bytes(&mixed))?;
        let enc2 = open_active_encoder(device, active_enc, use_plain)?;
        encode_gpu_linear(
            enc2,
            LinearParams::f32_out(n_tok, tc.hidden_size, q_dim),
            mqa_out,
            &full.o_proj,
            attn_out,
            lin_scratch,
        )?;
    }
    Ok(())
}

fn sync_page_table_buf(
    page_table_buf: &mut Buffer,
    pages: &[Arc<PhysicalPage>],
) -> Result<(), MistralLarge5ModelError> {
    if pages.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(pages.len() * size_of::<u32>());
    for p in pages {
        bytes.extend_from_slice(&p.slot_id().to_le_bytes());
    }
    page_table_buf.write_range(0, &bytes)?;
    Ok(())
}

fn allocate_scratch(
    device: &Device,
    cfg: &MistralLarge5Config,
    options: &MistralLarge5RuntimeOptions,
    max_batch: usize,
    has_split_projs: bool,
) -> Result<ScratchArena, MistralLarge5ModelError> {
    let tc = &cfg.text_config;
    let f32b = size_of::<f32>();
    let hidden = tc.hidden_size;
    let channels = tc.gdp_conv_channels();
    let wqkv_dim = tc.gdp_wqkv_gate_dim();
    let db_dim = tc.gdp_decay_beta_dim();
    let heads = tc.linear_num_key_heads;
    let dk = tc.linear_key_head_dim;
    let dv = tc.linear_value_head_dim;
    let steps = tc.linear_num_householder;
    let gate_dim = heads * dv;
    let mqa_qkv_dim = tc.full_attn_qkv_dim();
    let mqa_q_dim = tc.full_attn_q_dim();
    let mqa_kv_dim = tc.num_key_value_heads * tc.head_dim;

    let max_score_stride = options.max_context.div_ceil(4) * 4;
    let score_rows = max_batch.min(options.dsa_micro_batch_rows.clamp(16, 64));

    let moe_ws = MoeGroupedWorkspace::allocate(
        device,
        max_batch,
        tc.n_routed_experts,
        tc.num_experts_per_tok,
        tc.moe_latent_size,
        tc.moe_intermediate_size,
    )?;
    let max_assign = max_batch * tc.num_experts_per_tok;
    let moe_tensor_scratch = if device.supports_moe_tensor_gemm() {
        Some(MoeTensorPrefillScratch::allocate(
            device,
            max_assign,
            tc.moe_latent_size,
            tc.moe_intermediate_size,
        )?)
    } else {
        None
    };

    let identity_bytes: Vec<u8> = (0..max_assign as u32)
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let identity_assign_to_grouped = device.buffer_from_bytes(&identity_bytes)?;

    let max_linear_in = (2 * hidden)
        .max(tc.intermediate_size)
        .max(mqa_q_dim)
        .max(gate_dim)
        .max(tc.moe_latent_size);
    let padded_rows = max_batch.div_ceil(64) * 64;
    let concurrent_min_linear_act =
        6 * (SHARED_SIBLING_MAX_ROWS * max_linear_in * 2).next_multiple_of(16);
    let linear_act_bytes = (padded_rows * max_linear_in * 2).max(concurrent_min_linear_act);
    let linear_act = device.buffer(linear_act_bytes)?;
    let shared_act_rows = q4_tensor_padded_rows(SHARED_SIBLING_MAX_ROWS)
        .max(skinny_padded_rows(SHARED_SIBLING_MAX_ROWS));
    let shared_act_f16 = device.buffer(shared_act_rows * hidden * size_of::<u16>())?;
    let shared_act_row_sums = device.buffer(skinny_row_sums_bytes(hidden).max(64))?;
    let shortcut_act_f16 = device.buffer(shared_act_rows * hidden * size_of::<u16>())?;
    let shortcut_act_row_sums = device.buffer(skinny_row_sums_bytes(hidden).max(64))?;
    let shortcut_max_out = tc
        .n_routed_experts
        .max(tc.moe_latent_size)
        .max(tc.intermediate_size)
        .max(hidden);
    let shortcut_linear_act_bytes = (SHARED_SIBLING_MAX_ROWS
        * (hidden.max(tc.moe_latent_size) * size_of::<u16>() + 4 * shortcut_max_out * f32b))
        .max(2 * 1024 * 1024);
    let shortcut_linear_act = device.buffer(shortcut_linear_act_bytes)?;
    let (ffn_hidden, ffn_hidden_is_aliased) =
        if let Some((offset, len)) = can_alias_ffn_hidden_on_moe_inter(tc, max_batch) {
            (moe_ws.inter_buf.byte_slice(offset, len)?, true)
        } else {
            (
                device.buffer(max_batch * tc.intermediate_size * f32b)?,
                false,
            )
        };
    let mut linear_tree_parents = [0i32; MAX_GDP_TREE_NODES];
    for (idx, slot) in linear_tree_parents.iter_mut().enumerate() {
        *slot = (idx as i32) - 1;
    }

    let aligned_assign_stride = max_assign.div_ceil(4) * 4;
    let all_topk_layers = tc.moe_layer_count().max(1) + 1;
    let abort_layer_buf = device.buffer_from_bytes(&0u32.to_le_bytes())?;
    let all_topk_ids_buf =
        device.buffer(all_topk_layers * aligned_assign_stride * size_of::<u32>())?;
    let mtp_draft_tokens_buf =
        device.buffer(MAX_GDP_TREE_NODES * SHARED_SIBLING_MAX_ROWS * size_of::<u32>())?;
    let mtp_anchor_tok_buf = device.buffer(max_batch * size_of::<u32>())?;
    let mtp_single_tok_buf = device.buffer(SHARED_SIBLING_MAX_ROWS * size_of::<u32>())?;

    let split_gguf = if has_split_projs {
        let q_dim_gdp = (heads * dk).max(1);
        let k_dim_gdp = (heads * steps * dk).max(1);
        let v_dim_gdp = (heads * steps * dv).max(1);
        let beta_dim_gdp = (heads * steps).max(1);
        Some(SplitGgufScratch {
            q_raw: device.buffer(max_batch * q_dim_gdp * f32b)?,
            k_raw: device.buffer(max_batch * k_dim_gdp * f32b)?,
            k_reordered: device.buffer(max_batch * k_dim_gdp * f32b)?,
            v_raw: device.buffer(max_batch * v_dim_gdp * f32b)?,
            v_reordered: device.buffer(max_batch * v_dim_gdp * f32b)?,
            gate_raw: device.buffer(max_batch * gate_dim.max(1) * f32b)?,
            alpha_raw: device.buffer(max_batch * heads.max(1) * f32b)?,
            beta_raw: device.buffer(max_batch * beta_dim_gdp * f32b)?,
            beta_reordered: device.buffer(max_batch * beta_dim_gdp * f32b)?,
            conv_q: device.buffer(max_batch * q_dim_gdp * f32b)?,
            conv_k: device.buffer(max_batch * k_dim_gdp * f32b)?,
            conv_v: device.buffer(max_batch * v_dim_gdp * f32b)?,
            transpose_tmp_k: device.buffer(max_batch * k_dim_gdp * f32b)?,
            transpose_tmp_v: device.buffer(max_batch * v_dim_gdp * f32b)?,
            transpose_tmp_beta: device.buffer(max_batch * beta_dim_gdp * f32b)?,
            mqa_v_contig: device.buffer(max_batch * mqa_kv_dim.max(1) * f32b)?,
        })
    } else {
        None
    };

    Ok(ScratchArena {
        max_batch,
        embed_out: device.buffer(max_batch * hidden * f32b)?,
        streams: device.buffer(max_batch * tc.num_residual_streams * hidden * f32b)?,
        attn_in: device.buffer(max_batch * hidden * f32b)?,
        shortcut_in: device.buffer(max_batch * hidden * f32b)?,
        ffn_in: device.buffer(max_batch * hidden * f32b)?,
        gdp_qkv_gate: device.buffer(max_batch * wqkv_dim * f32b)?,
        gdp_qkv_conv: device.buffer(max_batch * channels * f32b)?,
        gdp_decay_beta: device.buffer(max_batch * db_dim * f32b)?,
        gdp_out: device.buffer(max_batch * gate_dim * f32b)?,
        // Pad `+ mqa_q_dim` floats so shifted `byte_slice(q_dim * 4, n_tok * qkv_dim * 4)`
        // stays strictly in-bounds for GPU `encode_slice_cols_f32`!
        mqa_qkv: device.buffer((max_batch * mqa_qkv_dim + mqa_q_dim) * f32b)?,
        mqa_k_slice: device.buffer(max_batch * mqa_kv_dim.max(tc.head_dim) * f32b)?,
        mqa_out: device.buffer(max_batch * mqa_q_dim * f32b)?,
        idx_q_normed: device.buffer(max_batch * hidden * f32b)?,
        idx_q: device.buffer(max_batch * tc.index_n_heads * tc.index_head_dim * f32b)?,
        idx_k: device.buffer(max_batch * tc.index_head_dim * f32b)?,
        idx_w: device.buffer(max_batch * tc.index_n_heads * f32b)?,
        idx_scores: device.buffer(score_rows * max_score_stride * f32b)?,
        idx_topk_indices: device.buffer(max_batch * tc.index_topk * size_of::<i32>())?,
        idx_key_counts: device
            .buffer((max_batch * KEY_COUNT_STRIDE_U32).max(16) * size_of::<u32>())?,
        attn_out: device.buffer(max_batch * hidden * f32b)?,
        router_logits: device.buffer(max_batch * tc.n_routed_experts * f32b)?,
        moe_latent: device.buffer(max_batch * tc.moe_latent_size * f32b)?,
        moe_mix: device.buffer(max_batch * tc.moe_latent_size * f32b)?,
        routed_out: device.buffer(max_batch * hidden * f32b)?,
        ffn_hidden,
        ffn_hidden_is_aliased,
        ffn_out: device.buffer(max_batch * hidden * f32b)?,
        final_hidden: device.buffer(max_batch * hidden * f32b)?,
        logits_buf: device.buffer(max_batch.min(MAX_LOGITS_CHUNK_ROWS) * tc.vocab_size * f32b)?,
        greedy_ids_buf: device.buffer(max_batch * size_of::<u32>())?,
        greedy_valid_buf: device.buffer(max_batch * size_of::<u32>())?,
        argmax_val_partial: device.buffer(max_batch * SAMPLE_ARGMAX_TILES * f32b)?,
        argmax_idx_partial: device.buffer(max_batch * SAMPLE_ARGMAX_TILES * size_of::<u32>())?,
        tap_buf: device.buffer(max_batch * hidden * f32b)?,
        linear_act,
        shared_act_f16,
        shared_act_row_sums,
        shortcut_act_f16,
        shortcut_act_row_sums,
        shortcut_linear_act,
        linear_tree_parents,
        moe_ws,
        moe_tensor_scratch,
        wave_slot_ids_pair: [
            device.buffer(max_assign * size_of::<u32>())?,
            device.buffer(max_assign * size_of::<u32>())?,
        ],
        wave_expert_y: device.buffer(max_assign * tc.moe_latent_size * f32b)?,
        identity_assign_to_grouped,
        abort_layer_buf,
        all_topk_ids_buf,
        all_topk_ids_stride_u32: aligned_assign_stride,
        mtp_draft_tokens_buf,
        mtp_anchor_tok_buf,
        mtp_single_tok_buf,
        topk_ids_scratch: Vec::with_capacity(max_assign),
        remapped_slot_ids_scratch: Vec::with_capacity(max_assign),
        mtp_emb: device.buffer(max_batch * hidden * f32b)?,
        mtp_h: device.buffer(max_batch * hidden * f32b)?,
        mtp_cat: device.buffer(max_batch * 2 * hidden * f32b)?,
        mtp_x: device.buffer(max_batch * hidden * f32b)?,
        split_gguf,
    })
}

fn read_f32_buf(buf: &Buffer, count: usize) -> Result<Vec<f32>, MistralLarge5ModelError> {
    read_f32_buf_at(buf, 0, count)
}

fn read_f32_buf_at(
    buf: &Buffer,
    elem_offset: usize,
    count: usize,
) -> Result<Vec<f32>, MistralLarge5ModelError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let raw = buf.read_range(elem_offset * 4, count * 4)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_u32_buf(buf: &Buffer, count: usize) -> Result<Vec<u32>, MistralLarge5ModelError> {
    read_u32_buf_at(buf, 0, count)
}

fn read_u32_buf_at(
    buf: &Buffer,
    elem_offset: usize,
    count: usize,
) -> Result<Vec<u32>, MistralLarge5ModelError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let raw = buf.read_range(elem_offset * 4, count * 4)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

fn read_i32_buf(buf: &Buffer, count: usize) -> Result<Vec<i32>, MistralLarge5ModelError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let raw = buf.read_range(0, count * 4)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}

fn read_paged_kv_f32(
    kv_pool: &Arc<KvPagePool>,
    layer: usize,
    page_table_buf: &Buffer,
    total_kv: usize,
) -> Result<(Vec<f32>, Vec<f32>), MistralLarge5ModelError> {
    let layout = kv_pool.layout();
    let hd = layout.head_dim;
    let num_pages = total_kv.div_ceil(layout.page_size);
    let slots = read_u32_buf(page_table_buf, num_pages)?;
    let mut k_out = vec![0.0f32; total_kv * hd];
    let mut v_out = vec![0.0f32; total_kv * hd];
    let slot_bytes = layout.slot_bytes();

    for (p_idx, &slot_id) in slots.iter().enumerate() {
        let base_byte = (slot_id as usize) * slot_bytes;
        let page_raw = kv_pool.buffer().read_range(base_byte, slot_bytes)?;
        let tok_start = p_idx * layout.page_size;
        let tok_end = (tok_start + layout.page_size).min(total_kv);
        for t in tok_start..tok_end {
            let in_page = t - tok_start;
            for (is_v, dst) in [(false, &mut k_out), (true, &mut v_out)] {
                let data_off = if is_v {
                    layout.v_offset(layer) as usize
                } else {
                    layout.k_offset(layer) as usize
                };
                let scale_off = if is_v {
                    layout.v_scale_offset(layer) as usize
                } else {
                    layout.k_scale_offset(layer) as usize
                };
                let dst_row = &mut dst[t * hd..(t + 1) * hd];
                match layout.format {
                    KvFormat::Fp32 => {
                        let off = data_off + in_page * hd * 4;
                        for d in 0..hd {
                            let b = &page_raw[off + d * 4..off + d * 4 + 4];
                            dst_row[d] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                    }
                    KvFormat::Bf16 => {
                        let off = data_off + in_page * hd * 2;
                        for d in 0..hd {
                            let b = &page_raw[off + d * 2..off + d * 2 + 2];
                            dst_row[d] = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        }
                    }
                    KvFormat::Int8 => {
                        let sb = &page_raw[scale_off + in_page * 4..scale_off + in_page * 4 + 4];
                        let sc = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                        let off = data_off + in_page * hd;
                        for d in 0..hd {
                            dst_row[d] = (page_raw[off + d] as i8) as f32 * sc;
                        }
                    }
                    KvFormat::HqK4V3 => {
                        return Err(MistralLarge5ModelError::InvalidInput(
                            "mistral_large5 does not support KvFormat::HqK4V3".into(),
                        ));
                    }
                }
            }
        }
    }
    Ok((k_out, v_out))
}

fn decode_expert_matrix(
    weights: &MistralLarge5Weights,
    bank: &ExpertBankSpans,
    is_w1: bool,
    expert_id: usize,
) -> Result<Vec<f32>, MistralLarge5ModelError> {
    let (out_f, in_f) = if is_w1 {
        (bank.moe_intermediate_size, bank.latent_size)
    } else {
        (bank.latent_size, bank.moe_intermediate_size)
    };
    let (w, s, b) = weights.read_expert_projection_bytes(bank, is_w1, expert_id)?;
    match bank.format {
        ExpertBankFormat::Mxfp4 => Ok(dequantize_mxfp4_to_f32(
            &w,
            s.as_deref().unwrap_or(&[]),
            out_f,
            in_f,
        )?),
        ExpertBankFormat::Affine { bits, scale_dtype } => {
            let sv = decode_bytes_to_f32(scale_dtype, s.as_deref().unwrap_or(&[]))?;
            let bv = decode_bytes_to_f32(scale_dtype, b.as_deref().unwrap_or(&[]))?;
            Ok(dequantize_affine_g64_to_f32(
                bits, &w, &sv, &bv, out_f, in_f,
            )?)
        }
        ExpertBankFormat::Bf16 => Ok(decode_bytes_to_f32(crate::weights::Dtype::Bf16, &w)?),
        ExpertBankFormat::F32 => Ok(decode_bytes_to_f32(crate::weights::Dtype::F32, &w)?),
        ExpertBankFormat::Ggml {
            up_format,
            down_format,
        } => {
            let fmt = if is_w1 { up_format } else { down_format };
            Ok(crate::ggml_dequant::dequantize_ggml_moe_expert_to_f32(
                fmt,
                &w,
                out_f,
                in_f,
                if is_w1 {
                    &bank.w1.weight_name
                } else {
                    &bank.w2.weight_name
                },
            )?)
        }
    }
}

// ---------------------------------------------------------------------------
// Independent FP64/FP32 CPU Reference Oracle (`MistralLarge5CpuModel`)
// ---------------------------------------------------------------------------

struct CpuLinear {
    out_features: usize,
    in_features: usize,
    data: Vec<f32>,
}

impl CpuLinear {
    fn load(
        weights: &MistralLarge5Weights,
        stem: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, MistralLarge5ModelError> {
        let fmt = weights.detect_linear_format(stem, out_features, in_features)?;
        let w_raw = weights.read_tensor_bytes(&format!("{stem}.weight"))?;
        let data = match fmt {
            WeightFormat::Mxfp4 => {
                let s_raw = weights.read_tensor_bytes(&format!("{stem}.scales"))?;
                dequantize_mxfp4_to_f32(&w_raw, &s_raw, out_features, in_features)?
            }
            WeightFormat::Q4G64
            | WeightFormat::Q5G64
            | WeightFormat::Q6G64
            | WeightFormat::Q8G64 => {
                let bits = match fmt {
                    WeightFormat::Q4G64 => QuantBits::Q4,
                    WeightFormat::Q5G64 => QuantBits::Q5,
                    WeightFormat::Q6G64 => QuantBits::Q6,
                    WeightFormat::Q8G64 => QuantBits::Q8,
                    _ => unreachable!(),
                };
                let sv = weights.read_tensor_f32(&format!("{stem}.scales"))?;
                let bv = weights.read_tensor_f32(&format!("{stem}.biases"))?;
                dequantize_affine_g64_to_f32(bits, &w_raw, &sv, &bv, out_features, in_features)?
            }
            WeightFormat::Bf16 => decode_bytes_to_f32(crate::weights::Dtype::Bf16, &w_raw)?,
            WeightFormat::F32 => decode_bytes_to_f32(crate::weights::Dtype::F32, &w_raw)?,
            other => {
                return Err(MistralLarge5ModelError::InvalidInput(format!(
                    "CPU oracle unsupported format {other:?}"
                )))
            }
        };
        Ok(Self {
            out_features,
            in_features,
            data,
        })
    }

    fn from_gguf(
        gguf: &MistralLarge5GgufWeights,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, MistralLarge5ModelError> {
        let data = gguf.read_tensor_dequant_f32(name, out_features, in_features)?;
        Ok(Self {
            out_features,
            in_features,
            data,
        })
    }

    fn project_vec(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_features);
        let mut out = vec![0.0f32; self.out_features];
        for (o, dst) in out.iter_mut().enumerate().take(self.out_features) {
            let row = &self.data[o * self.in_features..(o + 1) * self.in_features];
            let acc: f64 = x
                .iter()
                .zip(row.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            *dst = acc as f32;
        }
        out
    }

    fn row(&self, idx: usize) -> &[f32] {
        &self.data[idx * self.in_features..(idx + 1) * self.in_features]
    }
}

struct CpuWideRes {
    read: Vec<f32>,
    write: Vec<f32>,
    retention: Vec<f32>,
}

enum CpuGdpProj {
    Fused {
        wqkv_gate: CpuLinear,
        w_decay_beta: CpuLinear,
    },
    Split {
        wq: CpuLinear,
        wk: CpuLinear,
        wv: CpuLinear,
        wgate: CpuLinear,
        w_alpha: CpuLinear,
        w_beta: CpuLinear,
    },
}

struct CpuGdp {
    proj: CpuGdpProj,
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
    o_proj: CpuLinear,
}

struct CpuDsaIndexer {
    wq_b: CpuLinear,
    wk: CpuLinear,
    weights_proj: CpuLinear,
    q_input_norm_w: Vec<f32>,
    q_input_norm_b: Vec<f32>,
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
}

enum CpuFullAttnQkv {
    Fused(CpuLinear),
    Split {
        wq: CpuLinear,
        wk: CpuLinear,
        wv: CpuLinear,
    },
}

struct CpuFullAttn {
    qkv: CpuFullAttnQkv,
    o_proj: CpuLinear,
    indexer: Option<CpuDsaIndexer>,
}

enum CpuAttn {
    Linear(CpuGdp),
    Full(CpuFullAttn),
}

struct CpuMoe {
    shortcut_read: Vec<f32>,
    shortcut_norm: Vec<f32>,
    gate: CpuLinear,
    router_biases: Vec<f32>,
    down_proj: CpuLinear,
    routed_norm: Vec<f32>,
    up_proj: CpuLinear,
    shared_w1: CpuLinear,
    shared_w2: CpuLinear,
    experts_w1: Vec<Vec<f32>>,
    experts_w2: Vec<Vec<f32>>,
}

enum CpuFfn {
    None,
    Dense { w1: CpuLinear, w2: CpuLinear },
    Moe(Box<CpuMoe>),
}

struct CpuLayer {
    attn_wr: CpuWideRes,
    input_norm: Vec<f32>,
    attn: CpuAttn,
    ffn_wr: Option<CpuWideRes>,
    post_norm: Option<Vec<f32>>,
    ffn: CpuFfn,
}

/// Mutable per-sequence state for [`MistralLarge5CpuModel`].
#[derive(Debug, Clone)]
pub struct MistralLarge5CpuCache {
    pub position: usize,
    gdp_histories: Vec<Vec<f32>>,
    gdp_states: Vec<Vec<f32>>,
    mqa_keys: Vec<Vec<f32>>,
    mqa_values: Vec<Vec<f32>>,
    dsa_keys: Vec<Vec<f32>>,
}

/// Output of one token or sequence pass through [`MistralLarge5CpuModel`].
#[derive(Debug, Clone)]
pub struct MistralLarge5CpuOutput {
    pub logits: Vec<f32>,
    pub last_hidden: Vec<f32>,
    pub block_readout_taps: Vec<Vec<f32>>,
}

/// Independent pure-Rust FP64/FP32 reference implementation for parity testing.
pub struct MistralLarge5CpuModel {
    config: MistralLarge5Config,
    embed_tokens: CpuLinear,
    layers: Vec<CpuLayer>,
    readout_logit: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: CpuLinear,
}

impl MistralLarge5CpuModel {
    pub fn load(dir: &Path) -> Result<Self, MistralLarge5ModelError> {
        let config = MistralLarge5Config::from_dir(dir)?;
        let weights = MistralLarge5Weights::open_dir(dir)?;
        let expert_idx = weights.build_expert_disk_index(&config)?;
        let tc = &config.text_config;

        let embed_tokens = CpuLinear::load(
            &weights,
            &weights.text_key("embed_tokens"),
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let readout_logit =
            weights.read_tensor_f32(&weights.text_key("wide_residual_readout.read_logit"))?;
        let final_norm = weights.read_tensor_f32(&weights.text_key("norm.weight"))?;
        let lm_head = CpuLinear::load(
            &weights,
            &format!("{}lm_head", weights.prefixes.lm_head),
            tc.vocab_size,
            tc.hidden_size,
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let p = weights.text_key(&format!("layers.{l}."));
            let attn_wr = CpuWideRes {
                read: weights.read_tensor_f32(&format!("{p}attention_wide_residual.read_logit"))?,
                write: weights
                    .read_tensor_f32(&format!("{p}attention_wide_residual.write_logit"))?,
                retention: weights
                    .read_tensor_f32(&format!("{p}attention_wide_residual.retention_logit"))?,
            };
            let input_norm = weights.read_tensor_f32(&format!("{p}input_layernorm.weight"))?;
            let attn = match tc.layer_types[l] {
                MistralLarge5LayerType::LinearAttention => CpuAttn::Linear(CpuGdp {
                    proj: CpuGdpProj::Fused {
                        wqkv_gate: CpuLinear::load(
                            &weights,
                            &format!("{p}self_attn.wqkv_gate"),
                            tc.gdp_wqkv_gate_dim(),
                            tc.hidden_size,
                        )?,
                        w_decay_beta: CpuLinear::load(
                            &weights,
                            &format!("{p}self_attn.w_decay_beta"),
                            tc.gdp_decay_beta_dim(),
                            tc.hidden_size,
                        )?,
                    },
                    conv: {
                        let conv_name = format!("{p}self_attn.conv1d.weight");
                        let conv_meta = weights.tensor(&conv_name)?;
                        validate_conv1d_weight_shape(
                            &conv_name,
                            &conv_meta.shape,
                            tc.gdp_conv_channels(),
                            tc.linear_conv_kernel_dim,
                        )?;
                        weights.read_tensor_f32(&conv_name)?
                    },
                    a_log: weights.read_tensor_f32(&format!("{p}self_attn.A_log"))?,
                    dt_bias: weights.read_tensor_f32(&format!("{p}self_attn.dt_bias"))?,
                    o_norm: weights.read_tensor_f32(&format!("{p}self_attn.o_norm.weight"))?,
                    o_proj: CpuLinear::load(
                        &weights,
                        &format!("{p}self_attn.o_proj"),
                        tc.hidden_size,
                        tc.gdp_o_in_dim(),
                    )?,
                }),
                MistralLarge5LayerType::FullAttention => {
                    let ibase = format!("{p}self_attn.indexer");
                    let indexer = if weights.has_tensor(&format!("{ibase}.wq_b.weight")) {
                        Some(CpuDsaIndexer {
                            wq_b: CpuLinear::load(
                                &weights,
                                &format!("{ibase}.wq_b"),
                                tc.index_n_heads * tc.index_head_dim,
                                tc.hidden_size,
                            )?,
                            wk: CpuLinear::load(
                                &weights,
                                &format!("{ibase}.wk"),
                                tc.index_head_dim,
                                tc.hidden_size,
                            )?,
                            weights_proj: CpuLinear::load(
                                &weights,
                                &format!("{ibase}.weights_proj"),
                                tc.index_n_heads,
                                tc.hidden_size,
                            )?,
                            q_input_norm_w: weights
                                .read_tensor_f32(&format!("{ibase}.q_input_norm.weight"))?,
                            q_input_norm_b: weights
                                .read_tensor_f32(&format!("{ibase}.q_input_norm.bias"))?,
                            k_norm_w: weights.read_tensor_f32(&format!("{ibase}.k_norm.weight"))?,
                            k_norm_b: weights.read_tensor_f32(&format!("{ibase}.k_norm.bias"))?,
                        })
                    } else {
                        None
                    };
                    CpuAttn::Full(CpuFullAttn {
                        qkv: CpuFullAttnQkv::Fused(CpuLinear::load(
                            &weights,
                            &format!("{p}self_attn.qkv_proj"),
                            tc.full_attn_qkv_dim(),
                            tc.hidden_size,
                        )?),
                        o_proj: CpuLinear::load(
                            &weights,
                            &format!("{p}self_attn.o_proj"),
                            tc.hidden_size,
                            tc.full_attn_q_dim(),
                        )?,
                        indexer,
                    })
                }
            };

            let (ffn_wr, post_norm, ffn) = match tc.ffn_layer_types[l] {
                FfnLayerType::None => (None, None, CpuFfn::None),
                FfnLayerType::Dense => (
                    Some(CpuWideRes {
                        read: weights
                            .read_tensor_f32(&format!("{p}ffn_wide_residual.read_logit"))?,
                        write: weights
                            .read_tensor_f32(&format!("{p}ffn_wide_residual.write_logit"))?,
                        retention: weights
                            .read_tensor_f32(&format!("{p}ffn_wide_residual.retention_logit"))?,
                    }),
                    Some(weights.read_tensor_f32(&format!("{p}post_attention_layernorm.weight"))?),
                    CpuFfn::Dense {
                        w1: CpuLinear::load(
                            &weights,
                            &format!("{p}mlp.w1"),
                            tc.intermediate_size,
                            tc.hidden_size,
                        )?,
                        w2: CpuLinear::load(
                            &weights,
                            &format!("{p}mlp.w2"),
                            tc.hidden_size,
                            tc.intermediate_size,
                        )?,
                    },
                ),
                FfnLayerType::Moe => {
                    let bank = expert_idx.trunk_layers[l].as_ref().expect("moe bank");
                    let mut experts_w1 = Vec::with_capacity(tc.n_routed_experts);
                    let mut experts_w2 = Vec::with_capacity(tc.n_routed_experts);
                    for eid in 0..tc.n_routed_experts {
                        experts_w1.push(decode_expert_matrix(&weights, bank, true, eid)?);
                        experts_w2.push(decode_expert_matrix(&weights, bank, false, eid)?);
                    }
                    (
                        Some(CpuWideRes {
                            read: weights
                                .read_tensor_f32(&format!("{p}ffn_wide_residual.read_logit"))?,
                            write: weights
                                .read_tensor_f32(&format!("{p}ffn_wide_residual.write_logit"))?,
                            retention: weights.read_tensor_f32(&format!(
                                "{p}ffn_wide_residual.retention_logit"
                            ))?,
                        }),
                        Some(
                            weights
                                .read_tensor_f32(&format!("{p}post_attention_layernorm.weight"))?,
                        ),
                        CpuFfn::Moe(Box::new(CpuMoe {
                            shortcut_read: weights.read_tensor_f32(&format!(
                                "{p}mlp.shortcut_wide_residual.read_logit"
                            ))?,
                            shortcut_norm: weights
                                .read_tensor_f32(&format!("{p}mlp.shortcut_norm.weight"))?,
                            gate: CpuLinear::load(
                                &weights,
                                &format!("{p}mlp.gate"),
                                tc.n_routed_experts,
                                tc.hidden_size,
                            )?,
                            router_biases: weights
                                .read_tensor_f32(&format!("{p}mlp.router_biases"))?,
                            down_proj: CpuLinear::load(
                                &weights,
                                &format!("{p}mlp.routed_expert_down_proj"),
                                tc.moe_latent_size,
                                tc.hidden_size,
                            )?,
                            routed_norm: weights
                                .read_tensor_f32(&format!("{p}mlp.routed_expert_norm.weight"))?,
                            up_proj: CpuLinear::load(
                                &weights,
                                &format!("{p}mlp.routed_expert_up_proj"),
                                tc.hidden_size,
                                tc.moe_latent_size,
                            )?,
                            shared_w1: {
                                let si = resolve_shared_expert_intermediate(
                                    &weights,
                                    &format!("{p}mlp.shared_experts.w1"),
                                    tc,
                                )?;
                                CpuLinear::load(
                                    &weights,
                                    &format!("{p}mlp.shared_experts.w1"),
                                    si,
                                    tc.hidden_size,
                                )?
                            },
                            shared_w2: {
                                let si = resolve_shared_expert_intermediate(
                                    &weights,
                                    &format!("{p}mlp.shared_experts.w1"),
                                    tc,
                                )?;
                                CpuLinear::load(
                                    &weights,
                                    &format!("{p}mlp.shared_experts.w2"),
                                    tc.hidden_size,
                                    si,
                                )?
                            },
                            experts_w1,
                            experts_w2,
                        })),
                    )
                }
            };
            layers.push(CpuLayer {
                attn_wr,
                input_norm,
                attn,
                ffn_wr,
                post_norm,
                ffn,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            readout_logit,
            final_norm,
            lm_head,
        })
    }

    /// Load an independent FP64/FP32 CPU reference oracle directly from a `nemochonk` GGUF path.
    pub fn load_gguf(path: impl AsRef<Path>) -> Result<Self, MistralLarge5ModelError> {
        let gguf = MistralLarge5GgufWeights::open(path)?;
        Self::from_gguf_weights(&gguf)
    }

    /// Build an independent FP64/FP32 CPU reference oracle from header-validated [`MistralLarge5GgufWeights`].
    pub fn from_gguf_weights(
        gguf: &MistralLarge5GgufWeights,
    ) -> Result<Self, MistralLarge5ModelError> {
        let config = gguf.config.clone();
        let tc = &config.text_config;
        let h = tc.hidden_size;
        let s = tc.num_residual_streams;
        let g_heads = tc.linear_num_key_heads;
        let dk = tc.linear_key_head_dim;
        let dv = tc.linear_value_head_dim;
        let steps = tc.linear_num_householder;
        let q_dim_gdp = g_heads * dk;
        let k_dim_gdp = g_heads * steps * dk;
        let v_dim_gdp = g_heads * steps * dv;
        let gate_dim_gdp = g_heads * dv;
        let beta_dim_gdp = g_heads * steps;
        let conv_k = tc.linear_conv_kernel_dim;
        let full_q_dim = tc.full_attn_q_dim();
        let full_kv_dim = tc.num_key_value_heads * tc.head_dim;

        let read_norm = |name: &str| -> Result<Vec<f32>, MistralLarge5ModelError> {
            let vals = gguf.read_tensor_f32(name)?;
            validate_nemochonk_text_norm_scale(name, &vals)?;
            Ok(vals)
        };

        let embed_tokens = CpuLinear::from_gguf(gguf, "token_embd.weight", tc.vocab_size, h)?;
        let readout_logit = invert_gguf_hc_read_weights(
            "hc_head_read.weight",
            &gguf.read_tensor_f32("hc_head_read.weight")?,
            s,
        )?;
        let final_norm = read_norm("output_norm.weight")?;
        let lm_head = if tc.tie_word_embeddings {
            CpuLinear::from_gguf(gguf, "token_embd.weight", tc.vocab_size, h)?
        } else {
            CpuLinear::from_gguf(gguf, "output.weight", tc.vocab_size, h)?
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let p = format!("blk.{l}.");
            let attn_wr = CpuWideRes {
                read: invert_gguf_hc_read_weights(
                    &format!("{p}hc_attn_read.weight"),
                    &gguf.read_tensor_f32(&format!("{p}hc_attn_read.weight"))?,
                    s,
                )?,
                write: invert_gguf_hc_write_weights(
                    &format!("{p}hc_attn_write.weight"),
                    &gguf.read_tensor_f32(&format!("{p}hc_attn_write.weight"))?,
                    s,
                )?,
                retention: invert_gguf_hc_mix_weights(
                    &format!("{p}hc_attn_mix.weight"),
                    &gguf.read_tensor_f32(&format!("{p}hc_attn_mix.weight"))?,
                    s,
                )?,
            };
            let input_norm = read_norm(&format!("{p}attn_norm.weight"))?;

            let attn = match tc.layer_types[l] {
                MistralLarge5LayerType::LinearAttention => CpuAttn::Linear(CpuGdp {
                    proj: CpuGdpProj::Split {
                        wq: CpuLinear::from_gguf(gguf, &format!("{p}attn_q.weight"), q_dim_gdp, h)?,
                        wk: CpuLinear::from_gguf(gguf, &format!("{p}attn_k.weight"), k_dim_gdp, h)?,
                        wv: CpuLinear::from_gguf(gguf, &format!("{p}attn_v.weight"), v_dim_gdp, h)?,
                        wgate: CpuLinear::from_gguf(
                            gguf,
                            &format!("{p}attn_gate.weight"),
                            gate_dim_gdp,
                            h,
                        )?,
                        w_alpha: CpuLinear::from_gguf(
                            gguf,
                            &format!("{p}ssm_alpha.weight"),
                            g_heads,
                            h,
                        )?,
                        w_beta: CpuLinear::from_gguf(
                            gguf,
                            &format!("{p}ssm_beta.weight"),
                            beta_dim_gdp,
                            h,
                        )?,
                    },
                    conv: unreorder_gguf_ssm_conv1d_weights(
                        &gguf.read_tensor_f32(&format!("{p}ssm_conv1d.weight"))?,
                        g_heads,
                        steps,
                        dk,
                        dv,
                        conv_k,
                    )?,
                    a_log: invert_gguf_ssm_a_weights(
                        &format!("{p}ssm_a.weight"),
                        &gguf.read_tensor_f32(&format!("{p}ssm_a.weight"))?,
                        g_heads,
                    )?,
                    dt_bias: gguf.read_tensor_f32(&format!("{p}ssm_dt.bias"))?,
                    o_norm: read_norm(&format!("{p}ssm_norm.weight"))?,
                    o_proj: CpuLinear::from_gguf(
                        gguf,
                        &format!("{p}attn_output.weight"),
                        h,
                        gate_dim_gdp,
                    )?,
                }),
                MistralLarge5LayerType::FullAttention => {
                    let indexer = if gguf
                        .shards
                        .tensor(&format!("{p}indexer.attn_q_b.weight"))
                        .is_some()
                    {
                        Some(CpuDsaIndexer {
                            wq_b: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}indexer.attn_q_b.weight"),
                                tc.index_n_heads * tc.index_head_dim,
                                h,
                            )?,
                            wk: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}indexer.attn_k.weight"),
                                tc.index_head_dim,
                                h,
                            )?,
                            weights_proj: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}indexer.proj.weight"),
                                tc.index_n_heads,
                                h,
                            )?,
                            q_input_norm_w: gguf
                                .read_tensor_f32(&format!("{p}indexer.q_norm.weight"))?,
                            q_input_norm_b: gguf
                                .read_tensor_f32(&format!("{p}indexer.q_norm.bias"))?,
                            k_norm_w: gguf.read_tensor_f32(&format!("{p}indexer.k_norm.weight"))?,
                            k_norm_b: gguf.read_tensor_f32(&format!("{p}indexer.k_norm.bias"))?,
                        })
                    } else {
                        None
                    };
                    CpuAttn::Full(CpuFullAttn {
                        qkv: CpuFullAttnQkv::Split {
                            wq: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}attn_q.weight"),
                                full_q_dim,
                                h,
                            )?,
                            wk: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}attn_k.weight"),
                                full_kv_dim,
                                h,
                            )?,
                            wv: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}attn_v.weight"),
                                full_kv_dim,
                                h,
                            )?,
                        },
                        o_proj: CpuLinear::from_gguf(
                            gguf,
                            &format!("{p}attn_output.weight"),
                            h,
                            full_q_dim,
                        )?,
                        indexer,
                    })
                }
            };

            let (ffn_wr, post_norm, ffn) = match tc.ffn_layer_types[l] {
                FfnLayerType::None => (None, None, CpuFfn::None),
                FfnLayerType::Dense => (
                    Some(CpuWideRes {
                        read: invert_gguf_hc_read_weights(
                            &format!("{p}hc_ffn_read.weight"),
                            &gguf.read_tensor_f32(&format!("{p}hc_ffn_read.weight"))?,
                            s,
                        )?,
                        write: invert_gguf_hc_write_weights(
                            &format!("{p}hc_ffn_write.weight"),
                            &gguf.read_tensor_f32(&format!("{p}hc_ffn_write.weight"))?,
                            s,
                        )?,
                        retention: invert_gguf_hc_mix_weights(
                            &format!("{p}hc_ffn_mix.weight"),
                            &gguf.read_tensor_f32(&format!("{p}hc_ffn_mix.weight"))?,
                            s,
                        )?,
                    }),
                    Some(read_norm(&format!("{p}ffn_norm.weight"))?),
                    CpuFfn::Dense {
                        w1: CpuLinear::from_gguf(
                            gguf,
                            &format!("{p}ffn_up.weight"),
                            tc.intermediate_size,
                            h,
                        )?,
                        w2: CpuLinear::from_gguf(
                            gguf,
                            &format!("{p}ffn_down.weight"),
                            h,
                            tc.intermediate_size,
                        )?,
                    },
                ),
                FfnLayerType::Moe => {
                    let bank =
                        gguf.expert_disk_index.trunk_layers[l]
                            .as_ref()
                            .ok_or_else(|| {
                                MistralLarge5ModelError::InvalidInput(format!(
                                    "missing GGUF expert bank for layer {l}"
                                ))
                            })?;
                    let mut experts_w1 = Vec::with_capacity(tc.n_routed_experts);
                    let mut experts_w2 = Vec::with_capacity(tc.n_routed_experts);
                    for eid in 0..tc.n_routed_experts {
                        experts_w1.push(gguf.read_expert_dequant_f32(bank, true, eid)?);
                        experts_w2.push(gguf.read_expert_dequant_f32(bank, false, eid)?);
                    }
                    let shared_inter = tc.moe_intermediate_size * tc.n_shared_experts;
                    (
                        Some(CpuWideRes {
                            read: invert_gguf_hc_read_weights(
                                &format!("{p}hc_ffn_read.weight"),
                                &gguf.read_tensor_f32(&format!("{p}hc_ffn_read.weight"))?,
                                s,
                            )?,
                            write: invert_gguf_hc_write_weights(
                                &format!("{p}hc_ffn_write.weight"),
                                &gguf.read_tensor_f32(&format!("{p}hc_ffn_write.weight"))?,
                                s,
                            )?,
                            retention: invert_gguf_hc_mix_weights(
                                &format!("{p}hc_ffn_mix.weight"),
                                &gguf.read_tensor_f32(&format!("{p}hc_ffn_mix.weight"))?,
                                s,
                            )?,
                        }),
                        Some(read_norm(&format!("{p}ffn_norm.weight"))?),
                        CpuFfn::Moe(Box::new(CpuMoe {
                            shortcut_read: invert_gguf_hc_read_weights(
                                &format!("{p}hc_moe_read.weight"),
                                &gguf.read_tensor_f32(&format!("{p}hc_moe_read.weight"))?,
                                s,
                            )?,
                            shortcut_norm: read_norm(&format!("{p}ffn_pre_exp_norm.weight"))?,
                            gate: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}ffn_gate_inp.weight"),
                                tc.n_routed_experts,
                                h,
                            )?,
                            router_biases: gguf.read_tensor_f32(&format!("{p}exp_probs_b.bias"))?,
                            down_proj: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}ffn_latent_down.weight"),
                                tc.moe_latent_size,
                                h,
                            )?,
                            routed_norm: read_norm(&format!("{p}ffn_routed_norm.weight"))?,
                            up_proj: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}ffn_latent_up.weight"),
                                h,
                                tc.moe_latent_size,
                            )?,
                            shared_w1: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}ffn_up_shexp.weight"),
                                shared_inter,
                                h,
                            )?,
                            shared_w2: CpuLinear::from_gguf(
                                gguf,
                                &format!("{p}ffn_down_shexp.weight"),
                                h,
                                shared_inter,
                            )?,
                            experts_w1,
                            experts_w2,
                        })),
                    )
                }
            };
            layers.push(CpuLayer {
                attn_wr,
                input_norm,
                attn,
                ffn_wr,
                post_norm,
                ffn,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            readout_logit,
            final_norm,
            lm_head,
        })
    }

    pub fn new_cache(&self) -> MistralLarge5CpuCache {
        let tc = &self.config.text_config;
        let lin_n = tc.linear_layer_count();
        let full_n = tc.full_attention_layer_count();
        MistralLarge5CpuCache {
            position: 0,
            gdp_histories: vec![vec![0.0; tc.gdp_conv_history_elems_per_layer()]; lin_n],
            gdp_states: vec![vec![0.0; tc.gdp_state_elems_per_layer()]; lin_n],
            mqa_keys: vec![Vec::new(); full_n],
            mqa_values: vec![Vec::new(); full_n],
            dsa_keys: vec![Vec::new(); full_n],
        }
    }

    pub fn forward_tokens(
        &self,
        cache: &mut MistralLarge5CpuCache,
        tokens: &[u32],
        capture_plan: Option<&MistralLarge5BlockReadoutPlan>,
    ) -> MistralLarge5CpuOutput {
        let tc = &self.config.text_config;
        let hidden = tc.hidden_size;
        let mut all_taps: Vec<Vec<f32>> = match capture_plan {
            Some(p) => p
                .target_layer_ids
                .iter()
                .map(|_| Vec::with_capacity(tokens.len() * hidden))
                .collect(),
            None => Vec::new(),
        };
        let mut last_hidden = vec![0.0f32; hidden];

        for &tok in tokens {
            let emb = self.embed_tokens.row(tok as usize).to_vec();
            let mut streams = vec![emb; tc.num_residual_streams];
            let mut lin_idx = 0usize;
            let mut full_idx = 0usize;

            for (l, layer) in self.layers.iter().enumerate() {
                let attn_in = cpu_wide_read_rmsnorm(
                    &streams,
                    &layer.attn_wr.read,
                    &layer.input_norm,
                    tc.rms_norm_eps,
                );

                let routed = if let CpuFfn::Moe(moe) = &layer.ffn {
                    let shortcut = cpu_wide_read_rmsnorm(
                        &streams,
                        &moe.shortcut_read,
                        &moe.shortcut_norm,
                        tc.rms_norm_eps,
                    );
                    let r_logits = moe.gate.project_vec(&shortcut);
                    let latent = moe.down_proj.project_vec(&shortcut);
                    let mut scored: Vec<(usize, f32, f32)> = r_logits
                        .iter()
                        .enumerate()
                        .map(|(e, &z)| {
                            let s = 1.0 / (1.0 + (-z).exp());
                            (e, s, s + moe.router_biases[e])
                        })
                        .collect();
                    scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                    scored.truncate(tc.num_experts_per_tok);
                    let w_sum: f32 = scored.iter().map(|x| x.1).sum::<f32>().max(1e-20);
                    let mut mix = vec![0.0f32; tc.moe_latent_size];
                    for &(eid, s, _) in &scored {
                        let w = s / w_sum * tc.routed_scaling_factor;
                        let ew1 = &moe.experts_w1[eid];
                        let ew2 = &moe.experts_w2[eid];
                        let mut h = vec![0.0f32; tc.moe_intermediate_size];
                        for o in 0..tc.moe_intermediate_size {
                            let row = &ew1[o * tc.moe_latent_size..(o + 1) * tc.moe_latent_size];
                            let dot: f64 = latent
                                .iter()
                                .zip(row.iter())
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            h[o] = clamped_squared_relu_f64(
                                dot,
                                f64::from(tc.activation_tanh_clamp_scale),
                            ) as f32;
                        }
                        for o in 0..tc.moe_latent_size {
                            let row = &ew2
                                [o * tc.moe_intermediate_size..(o + 1) * tc.moe_intermediate_size];
                            let dot: f64 = h
                                .iter()
                                .zip(row.iter())
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            mix[o] += w * (dot as f32);
                        }
                    }
                    cpu_rmsnorm_in_place(&mut mix, &moe.routed_norm, tc.rms_norm_eps);
                    Some(moe.up_proj.project_vec(&mix))
                } else {
                    None
                };

                let attn_out = match &layer.attn {
                    CpuAttn::Linear(gdp) => {
                        let channels = tc.gdp_conv_channels();
                        let heads = tc.linear_num_key_heads;
                        let dk = tc.linear_key_head_dim;
                        let dv = tc.linear_value_head_dim;
                        let steps = tc.linear_num_householder;
                        let (mut qkv, gate, decays, betas) = match &gdp.proj {
                            CpuGdpProj::Fused {
                                wqkv_gate,
                                w_decay_beta,
                            } => {
                                let packed = wqkv_gate.project_vec(&attn_in);
                                let params = w_decay_beta.project_vec(&attn_in);
                                (
                                    packed[..channels].to_vec(),
                                    packed[channels..].to_vec(),
                                    params[..heads].to_vec(),
                                    params[heads..].to_vec(),
                                )
                            }
                            CpuGdpProj::Split {
                                wq,
                                wk,
                                wv,
                                wgate,
                                w_alpha,
                                w_beta,
                            } => {
                                let q_v = wq.project_vec(&attn_in);
                                let k_raw = wk.project_vec(&attn_in);
                                let v_raw = wv.project_vec(&attn_in);
                                let gate_v = wgate.project_vec(&attn_in);
                                let alpha_v = w_alpha.project_vec(&attn_in);
                                let beta_raw = w_beta.project_vec(&attn_in);

                                let mut qkv_buf = Vec::with_capacity(channels);
                                qkv_buf.extend_from_slice(&q_v);
                                for h_i in 0..heads {
                                    for st_i in 0..steps {
                                        let src = (st_i * heads + h_i) * dk;
                                        qkv_buf.extend_from_slice(&k_raw[src..src + dk]);
                                    }
                                }
                                for h_i in 0..heads {
                                    for st_i in 0..steps {
                                        let src = (st_i * heads + h_i) * dv;
                                        qkv_buf.extend_from_slice(&v_raw[src..src + dv]);
                                    }
                                }
                                let mut beta_reordered = Vec::with_capacity(heads * steps);
                                for h_i in 0..heads {
                                    for st_i in 0..steps {
                                        beta_reordered.push(beta_raw[st_i * heads + h_i]);
                                    }
                                }
                                (qkv_buf, gate_v, alpha_v, beta_reordered)
                            }
                        };
                        let ksize = tc.linear_conv_kernel_dim;
                        let past = ksize - 1;
                        let hist = &mut cache.gdp_histories[lin_idx];
                        for (c, x) in qkv.iter_mut().enumerate() {
                            let w = &gdp.conv[c * ksize..(c + 1) * ksize];
                            let h = &mut hist[c * past..(c + 1) * past];
                            let mut y = f64::from(*x) * f64::from(w[past]);
                            for k in 0..past {
                                y += f64::from(h[k]) * f64::from(w[k]);
                            }
                            if past > 0 {
                                h.copy_within(1.., 0);
                                h[past - 1] = *x;
                            }
                            *x = (y / (1.0 + (-y).exp())) as f32;
                        }
                        let q_slice = &qkv[0..heads * dk];
                        let k_slice = &qkv[heads * dk..heads * dk + heads * steps * dk];
                        let v_slice = &qkv[heads * dk + heads * steps * dk..];
                        let state = &mut cache.gdp_states[lin_idx];
                        let mut out = vec![0.0f32; heads * dv];
                        for h in 0..heads {
                            let dt = f64::from(decays[h]) + f64::from(gdp.dt_bias[h]);
                            let sp = dt.max(0.0) + (-dt.abs()).exp().ln_1p();
                            let g_t = (-(f64::from(gdp.a_log[h]).exp()) * sp).exp();
                            let sb = h * dv * dk;
                            for s in &mut state[sb..sb + dv * dk] {
                                *s = (f64::from(*s) * g_t) as f32;
                            }
                            for st_i in 0..steps {
                                let k0 = (h * steps + st_i) * dk;
                                let v0 = (h * steps + st_i) * dv;
                                let kv = &k_slice[k0..k0 + dk];
                                let vv = &v_slice[v0..v0 + dv];
                                let kn2: f64 =
                                    kv.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                                let inv_k = (kn2 + 1e-6).sqrt().recip();
                                let b = 1.0 / (1.0 + (-f64::from(betas[h * steps + st_i])).exp());
                                for vi in 0..dv {
                                    let row = &mut state[sb + vi * dk..sb + (vi + 1) * dk];
                                    let pred: f64 = row
                                        .iter()
                                        .zip(kv.iter())
                                        .map(|(&s, &k)| f64::from(s) * f64::from(k) * inv_k)
                                        .sum();
                                    let delta = b * (f64::from(vv[vi]) - pred);
                                    for (s, &k) in row.iter_mut().zip(kv.iter()) {
                                        *s = (f64::from(*s) + delta * f64::from(k) * inv_k) as f32;
                                    }
                                }
                            }
                            let qv = &q_slice[h * dk..(h + 1) * dk];
                            let qn2: f64 = qv.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                            let q_scale = ((qn2 + 1e-6) * dk as f64).sqrt().recip();
                            let mut gated = vec![0.0f32; dv];
                            for vi in 0..dv {
                                let row = &state[sb + vi * dk..sb + (vi + 1) * dk];
                                let y = row
                                    .iter()
                                    .zip(qv.iter())
                                    .map(|(&s, &q)| f64::from(s) * f64::from(q))
                                    .sum::<f64>()
                                    * q_scale;
                                let gv = f64::from(gate[h * dv + vi]);
                                gated[vi] = (y * (gv / (1.0 + (-gv).exp()))) as f32;
                            }
                            cpu_rmsnorm_in_place(
                                &mut gated,
                                &gdp.o_norm[h * dv..(h + 1) * dv],
                                tc.rms_norm_eps,
                            );
                            out[h * dv..(h + 1) * dv].copy_from_slice(&gated);
                        }
                        lin_idx += 1;
                        gdp.o_proj.project_vec(&out)
                    }
                    CpuAttn::Full(full) => {
                        let qkv = match &full.qkv {
                            CpuFullAttnQkv::Fused(proj) => proj.project_vec(&attn_in),
                            CpuFullAttnQkv::Split { wq, wk, wv } => {
                                let mut combined = wq.project_vec(&attn_in);
                                combined.extend_from_slice(&wk.project_vec(&attn_in));
                                combined.extend_from_slice(&wv.project_vec(&attn_in));
                                combined
                            }
                        };
                        let hd = tc.head_dim;
                        let q_dim = tc.full_attn_q_dim();
                        cache.mqa_keys[full_idx].extend_from_slice(&qkv[q_dim..q_dim + hd]);
                        cache.mqa_values[full_idx].extend_from_slice(&qkv[q_dim + hd..]);
                        let total_kv = cache.mqa_keys[full_idx].len() / hd;

                        let selected: Vec<usize> = if let Some(idx) = &full.indexer {
                            let mut k_idx = idx.wk.project_vec(&attn_in);
                            cpu_layernorm_in_place(
                                &mut k_idx,
                                &idx.k_norm_w,
                                &idx.k_norm_b,
                                tc.indexer_norm_eps,
                            );
                            // Match GPU `dsa_tok_k_norm_store_f16` FP16 storage rounding.
                            for v in &mut k_idx {
                                *v = f16_to_f32(f32_to_f16_rne(*v));
                            }
                            cache.dsa_keys[full_idx].extend_from_slice(&k_idx);
                            if total_kv > tc.index_topk {
                                let mut qn = attn_in.clone();
                                cpu_layernorm_in_place(
                                    &mut qn,
                                    &idx.q_input_norm_w,
                                    &idx.q_input_norm_b,
                                    tc.indexer_norm_eps,
                                );
                                let iq = idx.wq_b.project_vec(&qn);
                                let iw = idx.weights_proj.project_vec(&attn_in);
                                let idim = tc.index_head_dim;
                                let d_scale = (idim as f64).sqrt().recip();
                                let h_scale = (tc.index_n_heads as f64).sqrt().recip();
                                let mut scored: Vec<(usize, f32)> = (0..total_kv)
                                    .map(|j| {
                                        let kk =
                                            &cache.dsa_keys[full_idx][j * idim..(j + 1) * idim];
                                        let mut s = 0.0f64;
                                        for h in 0..tc.index_n_heads {
                                            let qh = &iq[h * idim..(h + 1) * idim];
                                            let d: f64 = qh
                                                .iter()
                                                .zip(kk.iter())
                                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                                .sum::<f64>()
                                                * d_scale;
                                            s += d.max(0.0) * f64::from(iw[h]) * h_scale;
                                        }
                                        (j, s as f32)
                                    })
                                    .collect();
                                scored.sort_by(|a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                scored.truncate(tc.index_topk);
                                let mut inds: Vec<usize> =
                                    scored.into_iter().map(|x| x.0).collect();
                                inds.sort_unstable();
                                inds
                            } else {
                                (0..total_kv).collect()
                            }
                        } else {
                            (0..total_kv).collect()
                        };

                        let scale = (hd as f64).sqrt().recip();
                        let mut mixed = vec![0.0f32; q_dim];
                        for h in 0..tc.num_attention_heads {
                            let qh = &qkv[h * hd..(h + 1) * hd];
                            let mut scores = Vec::with_capacity(selected.len());
                            let mut max_s = f64::NEG_INFINITY;
                            for &j in &selected {
                                let kh = &cache.mqa_keys[full_idx][j * hd..(j + 1) * hd];
                                let dot: f64 = qh
                                    .iter()
                                    .zip(kh.iter())
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum();
                                let s = dot * scale;
                                if s > max_s {
                                    max_s = s;
                                }
                                scores.push(s);
                            }
                            let mut sum_e = 0.0f64;
                            for s in &mut scores {
                                *s = (*s - max_s).exp();
                                sum_e += *s;
                            }
                            let out_h = &mut mixed[h * hd..(h + 1) * hd];
                            for (&s, &j) in scores.iter().zip(selected.iter()) {
                                let w = (s / sum_e) as f32;
                                let vh = &cache.mqa_values[full_idx][j * hd..(j + 1) * hd];
                                for d in 0..hd {
                                    out_h[d] += w * vh[d];
                                }
                            }
                        }
                        full_idx += 1;
                        full.o_proj.project_vec(&mixed)
                    }
                };

                cpu_wide_write(
                    &mut streams,
                    &attn_out,
                    &layer.attn_wr.write,
                    &layer.attn_wr.retention,
                    tc.wide_residual_max_forget,
                );

                if let (Some(fwr), Some(pnorm)) = (&layer.ffn_wr, &layer.post_norm) {
                    let ffn_in = cpu_wide_read_rmsnorm(&streams, &fwr.read, pnorm, tc.rms_norm_eps);
                    let (w1, w2) = match &layer.ffn {
                        CpuFfn::Dense { w1, w2 } => (w1, w2),
                        CpuFfn::Moe(m) => (&m.shared_w1, &m.shared_w2),
                        CpuFfn::None => unreachable!(),
                    };
                    let mut h = w1.project_vec(&ffn_in);
                    for v in &mut h {
                        *v = clamped_squared_relu_f64(
                            f64::from(*v),
                            f64::from(tc.activation_tanh_clamp_scale),
                        ) as f32;
                    }
                    let mut ffn_out = w2.project_vec(&h);
                    if let Some(r) = routed {
                        for (a, b) in ffn_out.iter_mut().zip(r.iter()) {
                            *a += *b;
                        }
                    }
                    cpu_wide_write(
                        &mut streams,
                        &ffn_out,
                        &fwr.write,
                        &fwr.retention,
                        tc.wide_residual_max_forget,
                    );
                }

                if let Some(plan) = capture_plan {
                    for (slot, &tl) in plan.target_layer_ids.iter().enumerate() {
                        if tl == l {
                            all_taps[slot]
                                .extend_from_slice(&cpu_wide_read(&streams, &self.readout_logit));
                        }
                    }
                }
            }

            last_hidden = cpu_wide_read_rmsnorm(
                &streams,
                &self.readout_logit,
                &self.final_norm,
                tc.rms_norm_eps,
            );
            cache.position += 1;
        }

        let logits = self.lm_head.project_vec(&last_hidden);
        MistralLarge5CpuOutput {
            logits,
            last_hidden,
            block_readout_taps: all_taps,
        }
    }
}

fn cpu_wide_read(streams: &[Vec<f32>], logits: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; streams[0].len()];
    for (st, &l) in streams.iter().zip(logits.iter()) {
        let g = (1.0 / (1.0 + (-f64::from(l)).exp())) as f32;
        for (dst, &v) in out.iter_mut().zip(st.iter()) {
            *dst += g * v;
        }
    }
    out
}

fn cpu_rmsnorm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let w64: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    let mut out64 = vec![0.0f64; x.len()];
    let _ = rms_norm_f64(&x64, Some(&w64), f64::from(eps), &mut out64);
    for (dst, src) in x.iter_mut().zip(out64.iter()) {
        *dst = *src as f32;
    }
}

fn cpu_layernorm_in_place(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv = (var + f64::from(eps)).sqrt().recip();
    for i in 0..x.len() {
        x[i] = ((f64::from(x[i]) - mean) * inv * f64::from(w[i]) + f64::from(b[i])) as f32;
    }
}

fn cpu_wide_read_rmsnorm(streams: &[Vec<f32>], logits: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut x = cpu_wide_read(streams, logits);
    cpu_rmsnorm_in_place(&mut x, w, eps);
    x
}

fn cpu_wide_write(
    streams: &mut [Vec<f32>],
    update: &[f32],
    write_logit: &[f32],
    ret_logit: &[f32],
    max_forget: f32,
) {
    for (s, st) in streams.iter_mut().enumerate() {
        let keep = 1.0 - f64::from(max_forget) / (1.0 + f64::from(ret_logit[s]).exp());
        let gain = 2.0 / (1.0 + (-f64::from(write_logit[s])).exp());
        for (dst, &u) in st.iter_mut().zip(update.iter()) {
            *dst = (keep * f64::from(*dst) + gain * f64::from(u)) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_scratch_arena_bounds_logits_buf_to_max_logits_chunk_rows() {
        let cfg_json = serde_json::json!({
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_type": "mistral_large5",
            "text_config": {
                "model_type": "mistral_large5_text",
                "vocab_size": 262144,
                "hidden_size": 3072,
                "intermediate_size": 12288,
                "num_hidden_layers": 40,
                "num_attention_heads": 24,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "linear_num_key_heads": 24,
                "linear_num_value_heads": 24,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "linear_num_householder": 3,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "n_routed_experts": 512,
                "num_experts_per_tok": 10,
                "n_shared_experts": 1,
                "num_residual_streams": 3,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "max_position_embeddings": 262144,
                "layer_types": (0..40).map(|i| if i % 5 == 4 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(),
                "ffn_layer_types": (0..40).map(|i| if i < 12 { "none" } else { "moe" }).collect::<Vec<_>>()
            }
        })
        .to_string();
        let cfg = MistralLarge5Config::from_json_str(&cfg_json, Path::new("config.json"))
            .expect("parse canonical config");

        let scratch_64 = MistralLarge5Model::estimate_scratch_arena_bytes(
            &cfg,
            16_384,
            64,
            DEFAULT_DSA_TOK_MICRO_BATCH,
            true,
        );
        let scratch_2048 = MistralLarge5Model::estimate_scratch_arena_bytes(
            &cfg,
            16_384,
            2048,
            DEFAULT_DSA_TOK_MICRO_BATCH,
            true,
        );
        // At max_batch = 64, logits_buf is 64 MiB and total scratch stays well below 256 MiB.
        assert!(
            scratch_64 < 256 * 1024 * 1024,
            "expected max_batch=64 scratch < 256 MiB, got {scratch_64}"
        );
        // At max_batch = 2048, logits_buf stays capped at 64 MiB (saving 1.94 GiB vs unchunked 2.00 GiB),
        // keeping total scratch well under 2.00 GiB.
        assert!(
            scratch_2048 < 2 * 1024 * 1024 * 1024,
            "expected max_batch=2048 scratch < 2.00 GiB with MAX_LOGITS_CHUNK_ROWS=64, got {scratch_2048}"
        );
        let fixed = MistralLarge5Model::estimate_fixed_non_moe_gpu_bytes(
            &cfg,
            5_140_000_000,
            16_384,
            64,
            KvFormat::Bf16,
            32,
            512,
            1,
            true,
        );
        assert!(fixed > 5_140_000_000 + scratch_64);
    }

    #[test]
    fn elastic_prefix_cache_reserve_never_starves_min_moe_working_set() {
        let gib = 1024 * 1024 * 1024usize;
        let requested = 6 * gib;
        let hard_fixed = 9 * gib;
        let min_moe = 935_854_080usize;

        // Tight live UMA ceiling (e.g. 16 GiB on a busy 64 GiB Mac): reserve
        // scales elastically to 1/4 of post-minimum slack instead of failing boot.
        let tight_ceiling = 16 * gib;
        let tight_reserve = compute_elastic_prefix_cache_reserve_bytes(
            requested,
            tight_ceiling,
            hard_fixed,
            min_moe,
        );
        assert!(tight_reserve > 0);
        assert!(tight_reserve < requested);
        assert!(
            tight_ceiling - hard_fixed - tight_reserve > min_moe * 4,
            "streamed MoE must retain >4x min working set under tight ceiling"
        );

        // Plentiful UMA ceiling (e.g. 38 GiB): honors the full requested 6 GiB.
        let plenty_reserve =
            compute_elastic_prefix_cache_reserve_bytes(requested, 38 * gib, hard_fixed, min_moe);
        assert_eq!(plenty_reserve, requested);

        // Boundary ceiling right at hard_fixed + min_moe: reserves 0 so MoE still fits.
        let boundary_reserve = compute_elastic_prefix_cache_reserve_bytes(
            requested,
            hard_fixed + min_moe,
            hard_fixed,
            min_moe,
        );
        assert_eq!(boundary_reserve, 0);
    }

    #[test]
    fn gpu_argmax_rows_matches_cpu_reference_across_rows_and_ties() {
        let Ok(dev) = Device::open(&[
            SAMPLE_ARGMAX_ROWS_PARTIAL_KERNEL,
            SAMPLE_ARGMAX_ROWS_FINAL_KERNEL,
        ]) else {
            return;
        };
        let vocab = 1029usize; // non-power-of-two vocab covering tail loop
        let rows = 10usize;
        let mut scores = vec![-10.0f32; rows * vocab];
        let mut expected = Vec::with_capacity(rows);
        for r in 0..rows {
            let win = (r * 137 + 19) % vocab;
            scores[r * vocab + win] = 42.5;
            // Tie at a higher index must lose to the smaller index `win`.
            if win + 1 < vocab {
                scores[r * vocab + win + 1] = 42.5;
            }
            // Non-finite values must be ignored.
            scores[r * vocab + ((win + 7) % vocab)] = f32::NAN;
            scores[r * vocab + ((win + 11) % vocab)] = f32::INFINITY;
            expected.push(win as u32);
        }
        let logits_buf = dev
            .buffer_from_bytes(&f32_slice_to_bytes(&scores))
            .expect("upload scores");
        let greedy_ids_buf = dev.buffer(rows * size_of::<u32>()).unwrap();
        let greedy_valid_buf = dev.buffer(rows * size_of::<u32>()).unwrap();
        let argmax_val_partial = dev
            .buffer(rows * SAMPLE_ARGMAX_TILES * size_of::<f32>())
            .unwrap();
        let argmax_idx_partial = dev
            .buffer(rows * SAMPLE_ARGMAX_TILES * size_of::<u32>())
            .unwrap();

        let enc = dev.encode().expect("encode");
        enc.bind(0, &logits_buf);
        enc.bind(1, &greedy_valid_buf);
        enc.bind(2, &argmax_val_partial);
        enc.bind(3, &argmax_idx_partial);
        enc.set_u32x4(
            4,
            [vocab as u32, rows as u32, SAMPLE_ARGMAX_TILES as u32, 0],
        );
        enc.dispatch_threadgroups(
            SAMPLE_ARGMAX_ROWS_PARTIAL_KERNEL,
            SAMPLE_ARGMAX_TILES,
            rows,
            SAMPLE_ARGMAX_LANES,
        )
        .expect("partial");
        enc.bind(0, &argmax_val_partial);
        enc.bind(1, &argmax_idx_partial);
        enc.bind(2, &greedy_ids_buf);
        enc.bind(3, &greedy_valid_buf);
        enc.set_u32x4(
            4,
            [vocab as u32, rows as u32, SAMPLE_ARGMAX_TILES as u32, 1],
        );
        enc.dispatch(SAMPLE_ARGMAX_ROWS_FINAL_KERNEL, rows, 1, 1)
            .expect("final");
        enc.finish().expect("finish");

        let got = read_u32_buf(&greedy_ids_buf, rows).expect("read greedy ids");
        let valid = read_u32_buf(&greedy_valid_buf, rows).expect("read valid flags");
        assert_eq!(got, expected);
        assert_eq!(valid, vec![1u32; rows]);
    }

    #[test]
    fn geometry_derived_cold_and_contended_prefill_chunk_laws() {
        // B_cold(E=512, top_k=10) = clamp_align64(ceil(32*512/10)=1639, 512, 2048) = 1664 (>=48 GiB).
        let huge_uma = 64 * 1024 * 1024 * 1024;
        let mid_uma = 32 * 1024 * 1024 * 1024;
        assert_eq!(compute_cold_prefill_chunk_tokens(512, 10, huge_uma), 1664);
        assert_eq!(compute_cold_prefill_chunk_tokens(512, 10, mid_uma), 1024);
        assert_eq!(compute_cold_prefill_chunk_tokens(256, 8, huge_uma), 1024);
        assert_eq!(compute_cold_prefill_chunk_tokens(16, 4, huge_uma), 512);

        // B_contended_min(E, top_k) = clamp_align64(ceil(5*E/top_k), 128, 512).
        assert_eq!(compute_contended_prefill_min_rows(512, 10), 256);
        assert_eq!(compute_contended_prefill_min_rows(256, 8), 192);
        assert_eq!(compute_contended_prefill_min_rows(32, 8), 128);
        assert_eq!(compute_contended_prefill_min_rows(1024, 4), 512);
    }

    #[test]
    fn token_capacity_conserving_uma_accounting_avoids_double_charge() {
        let cfg_json = serde_json::json!({
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_type": "mistral_large5",
            "text_config": {
                "model_type": "mistral_large5_text",
                "vocab_size": 262144,
                "hidden_size": 3072,
                "intermediate_size": 12288,
                "num_hidden_layers": 40,
                "num_attention_heads": 24,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "linear_num_key_heads": 24,
                "linear_num_value_heads": 24,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "linear_num_householder": 3,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "n_routed_experts": 512,
                "num_experts_per_tok": 10,
                "n_shared_experts": 1,
                "num_residual_streams": 3,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "max_position_embeddings": 262144,
                "layer_types": (0..40)
                    .map(|i| if i % 5 == 4 { "full_attention" } else { "linear_attention" })
                    .collect::<Vec<_>>(),
                "ffn_layer_types": (0..40)
                    .map(|i| match i {
                        0..=3 => "dense",
                        4..=11 => "none",
                        _ => "moe",
                    })
                    .collect::<Vec<_>>(),
                "mtp_config": {
                    "num_nextn_predict_layers": 1,
                    "depth": 3
                }
            }
        })
        .to_string();
        let cfg = MistralLarge5Config::from_json_str(&cfg_json, Path::new("config.json"))
            .expect("config");
        let tc = &cfg.text_config;

        let context = 8192usize;
        let max_concurrency = 4usize;
        let pool_factor = 3usize;
        let t_pool_tokens = pool_factor * context;
        // Request a multi-GiB logical prefix cache budget: out-of-pool reserve only charges
        // prefix DSA + bounded GDP checkpoints, never double-charging in-pool KvPagePool bytes.
        let requested_prefix_hot_bytes = 4 * 1024 * 1024 * 1024usize;
        let r = compute_conserved_uma_reserves(
            tc,
            context,
            max_concurrency,
            t_pool_tokens,
            pool_factor,
            true,
            requested_prefix_hot_bytes,
        );

        let dsa_per_tok = tc.dsa_indexer_bytes_per_token();
        assert_eq!(r.total_trunk_dsa_bytes, t_pool_tokens * dsa_per_tok);
        assert_eq!(
            r.extra_lanes_uma_bytes,
            (max_concurrency - 1) * tc.total_gdp_state_bytes()
                + (t_pool_tokens - context) * dsa_per_tok
        );
        assert_eq!(r.mtp_factor, pool_factor);
        let mtp_dsa_per_tok = tc.index_head_dim * size_of::<u16>();
        assert_eq!(
            r.mtp_total_dsa_bytes,
            pool_factor * context * mtp_dsa_per_tok
        );
        // Lane-0's MTP buffer is already allocated inside mtp_dsa_buf; extra charge covers (mtp_factor - 1).
        assert_eq!(
            r.mtp_extra_dsa_bytes,
            (pool_factor - 1) * context * mtp_dsa_per_tok
        );
        let expected_out_of_pool_cap = context * (dsa_per_tok + mtp_dsa_per_tok)
            + MAX_PREFIX_GDP_CHECKPOINTS_RESERVE * tc.total_gdp_state_bytes();
        assert_eq!(r.planned_out_of_pool_prefix_bytes, expected_out_of_pool_cap);
        assert!(r.planned_out_of_pool_prefix_bytes < requested_prefix_hot_bytes);

        // Layer-disjoint ffn_hidden aliasing on moe_ws.inter_buf upper tail at B=2048.
        let alias = can_alias_ffn_hidden_on_moe_inter(tc, 2048).expect("B=2048 fits upper tail");
        let ffn_hidden_bytes = 2048 * tc.intermediate_size * size_of::<f32>();
        let moe_inter_bytes =
            2048 * tc.num_experts_per_tok * tc.moe_intermediate_size * size_of::<f32>();
        assert_eq!(alias.1, ffn_hidden_bytes);
        assert_eq!(alias.0, moe_inter_bytes - ffn_hidden_bytes);
        let decode_reserved_tail = SHARED_SIBLING_MAX_ROWS
            * tc.num_experts_per_tok
            * tc.moe_intermediate_size
            * size_of::<f32>();
        assert!(alias.0 >= decode_reserved_tail);
    }

    #[cfg(feature = "device-tests")]
    mod batched_parity_helpers {
        use crate::config::QUANT_GROUP_64;
        use crate::weights::{f32_to_bf16_rne, QuantBits};
        use std::collections::BTreeMap;
        use std::fs;
        use std::path::Path;
        use tempfile::TempDir;

        struct DetRng(u64);
        impl DetRng {
            fn new(seed: u64) -> Self {
                Self(seed)
            }
            fn next_u64(&mut self) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                self.0
            }
            fn next_f32(&mut self, scale: f32) -> f32 {
                let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            }
        }

        fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            out
        }

        fn f32_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        struct TensorEntry {
            dtype: &'static str,
            shape: Vec<usize>,
            bytes: Vec<u8>,
        }

        struct Builder {
            rng: DetRng,
            tensors: BTreeMap<String, TensorEntry>,
        }

        impl Builder {
            fn new(seed: u64) -> Self {
                Self {
                    rng: DetRng::new(seed),
                    tensors: BTreeMap::new(),
                }
            }

            fn add_bf16(
                &mut self,
                name: impl Into<String>,
                shape: Vec<usize>,
                scale: f32,
                bias: f32,
            ) {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n).map(|_| bias + self.rng.next_f32(scale)).collect();
                self.tensors.insert(
                    name.into(),
                    TensorEntry {
                        dtype: "BF16",
                        shape,
                        bytes: bf16_bytes(&vals),
                    },
                );
            }

            fn add_f32(
                &mut self,
                name: impl Into<String>,
                shape: Vec<usize>,
                scale: f32,
                bias: f32,
            ) {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n).map(|_| bias + self.rng.next_f32(scale)).collect();
                self.tensors.insert(
                    name.into(),
                    TensorEntry {
                        dtype: "F32",
                        shape,
                        bytes: f32_bytes(&vals),
                    },
                );
            }

            fn add_linear_q8(
                &mut self,
                stem: impl Into<String>,
                out_f: usize,
                in_f: usize,
                scale: f32,
            ) {
                let stem = stem.into();
                let vals: Vec<f32> = (0..out_f * in_f)
                    .map(|_| self.rng.next_f32(scale))
                    .collect();
                if in_f.is_multiple_of(QUANT_GROUP_64) {
                    let groups = in_f / QUANT_GROUP_64;
                    let words_per_row = QuantBits::Q8.packed_words_per_row(in_f);
                    let mut packed = vec![0u8; out_f * words_per_row * 4];
                    let mut scales_f32 = vec![0.0f32; out_f * groups];
                    let mut biases_f32 = vec![0.0f32; out_f * groups];
                    for r in 0..out_f {
                        let row_dst =
                            &mut packed[r * words_per_row * 4..(r + 1) * words_per_row * 4];
                        for g in 0..groups {
                            let c0 = g * QUANT_GROUP_64;
                            let sl = &vals[r * in_f + c0..r * in_f + c0 + QUANT_GROUP_64];
                            let min_v = sl.iter().copied().fold(f32::INFINITY, f32::min);
                            let max_v = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let sc = ((max_v - min_v) / 255.0).max(1e-6);
                            scales_f32[r * groups + g] = sc;
                            biases_f32[r * groups + g] = min_v;
                            for (i, &v) in sl.iter().enumerate() {
                                row_dst[c0 + i] =
                                    ((v - min_v) / sc).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                    self.tensors.insert(
                        format!("{stem}.weight"),
                        TensorEntry {
                            dtype: "U32",
                            shape: vec![out_f, words_per_row],
                            bytes: packed,
                        },
                    );
                    self.tensors.insert(
                        format!("{stem}.scales"),
                        TensorEntry {
                            dtype: "BF16",
                            shape: vec![out_f, groups],
                            bytes: bf16_bytes(&scales_f32),
                        },
                    );
                    self.tensors.insert(
                        format!("{stem}.biases"),
                        TensorEntry {
                            dtype: "BF16",
                            shape: vec![out_f, groups],
                            bytes: bf16_bytes(&biases_f32),
                        },
                    );
                } else {
                    self.tensors.insert(
                        format!("{stem}.weight"),
                        TensorEntry {
                            dtype: "BF16",
                            shape: vec![out_f, in_f],
                            bytes: bf16_bytes(&vals),
                        },
                    );
                }
            }

            fn add_mxfp4_bank(
                &mut self,
                stem: impl Into<String>,
                experts: usize,
                out_f: usize,
                in_f: usize,
            ) {
                let stem = stem.into();
                let mut w_bytes = vec![0u8; experts * out_f * (in_f / 2)];
                let mut s_bytes = vec![0u8; experts * out_f * (in_f / 32)];
                for b in &mut w_bytes {
                    let lo = (self.rng.next_u64() & 0x0F) as u8;
                    let hi = (self.rng.next_u64() & 0x0F) as u8;
                    *b = lo | (hi << 4);
                }
                for s in &mut s_bytes {
                    *s = 122 + (self.rng.next_u64() % 3) as u8;
                }
                self.tensors.insert(
                    format!("{stem}.weight"),
                    TensorEntry {
                        dtype: "U32",
                        shape: vec![experts, out_f, in_f / 8],
                        bytes: w_bytes,
                    },
                );
                self.tensors.insert(
                    format!("{stem}.scales"),
                    TensorEntry {
                        dtype: "U8",
                        shape: vec![experts, out_f, in_f / 32],
                        bytes: s_bytes,
                    },
                );
            }
        }

        fn write_safetensors(path: &Path, tensors: &BTreeMap<String, TensorEntry>) {
            let mut header_map = serde_json::Map::new();
            let mut offset = 0usize;
            let mut payload = Vec::new();
            for (name, entry) in tensors {
                let start = offset;
                let end = start + entry.bytes.len();
                header_map.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": entry.dtype,
                        "shape": entry.shape,
                        "data_offsets": [start, end],
                    }),
                );
                payload.extend_from_slice(&entry.bytes);
                offset = end;
            }
            let mut header_bytes =
                serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
            while !(8 + header_bytes.len()).is_multiple_of(16) {
                header_bytes.push(b' ');
            }
            let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
            file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(&header_bytes);
            file_bytes.extend_from_slice(&payload);
            fs::write(path, &file_bytes).expect("write safetensors");
        }

        pub fn build_mini_hybrid_checkpoint(index_topk: usize) -> TempDir {
            let dir = TempDir::new().expect("tempdir");
            let mut b = Builder::new(0x51A7_E999_u64);
            let vocab = 64usize;
            let h = 128usize;
            let inter = 128usize;
            let moe_latent = 64usize;
            let moe_inter = 128usize;
            let experts = 16usize;
            let top_k = 4usize;
            let lin_heads = 2usize;
            let lin_dk = 128usize;
            let lin_dv = 64usize;
            let lin_steps = 3usize;
            let conv_k = 4usize;
            let attn_heads = 2usize;
            let head_dim = 256usize;
            let idx_heads = 4usize;
            let idx_dim = 128usize;

            let q_ch = lin_heads * lin_dk;
            let k_ch = lin_heads * lin_steps * lin_dk;
            let v_ch = lin_heads * lin_steps * lin_dv;
            let channels = q_ch + k_ch + v_ch;
            let gate_ch = lin_heads * lin_dv;
            let db_dim = lin_heads * (1 + lin_steps);
            let mqa_q_dim = attn_heads * head_dim;
            let mqa_qkv_dim = (attn_heads + 2) * head_dim;

            b.add_linear_q8("language_model.model.embed_tokens", vocab, h, 0.15);
            b.add_f32(
                "language_model.model.wide_residual_readout.read_logit",
                vec![3],
                0.2,
                0.0,
            );
            b.add_bf16("language_model.model.norm.weight", vec![h], 0.05, 1.0);
            b.add_linear_q8("language_model.lm_head", vocab, h, 0.1);

            let layer_types = [
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
            ];
            let ffn_types = ["dense", "none", "moe", "moe"];

            for l in 0..4 {
                let p = format!("language_model.model.layers.{l}");
                b.add_f32(
                    format!("{p}.attention_wide_residual.read_logit"),
                    vec![3],
                    0.2,
                    0.0,
                );
                b.add_f32(
                    format!("{p}.attention_wide_residual.write_logit"),
                    vec![3],
                    0.2,
                    -2.0,
                );
                b.add_f32(
                    format!("{p}.attention_wide_residual.retention_logit"),
                    vec![3],
                    0.2,
                    2.0,
                );
                b.add_bf16(format!("{p}.input_layernorm.weight"), vec![h], 0.05, 1.0);

                if layer_types[l] == "linear_attention" {
                    b.add_linear_q8(
                        format!("{p}.self_attn.wqkv_gate"),
                        channels + gate_ch,
                        h,
                        0.06,
                    );
                    b.add_linear_q8(format!("{p}.self_attn.w_decay_beta"), db_dim, h, 0.06);
                    b.add_bf16(
                        format!("{p}.self_attn.conv1d.weight"),
                        vec![channels, conv_k, 1],
                        0.08,
                        0.0,
                    );
                    b.add_f32(format!("{p}.self_attn.A_log"), vec![lin_heads], 0.2, -1.5);
                    b.add_f32(format!("{p}.self_attn.dt_bias"), vec![lin_heads], 0.2, -1.0);
                    b.add_bf16(
                        format!("{p}.self_attn.o_norm.weight"),
                        vec![gate_ch],
                        0.05,
                        1.0,
                    );
                    b.add_linear_q8(format!("{p}.self_attn.o_proj"), h, gate_ch, 0.06);
                } else {
                    b.add_linear_q8(format!("{p}.self_attn.qkv_proj"), mqa_qkv_dim, h, 0.06);
                    b.add_linear_q8(format!("{p}.self_attn.o_proj"), h, mqa_q_dim, 0.06);
                    b.add_linear_q8(
                        format!("{p}.self_attn.indexer.wq_b"),
                        idx_heads * idx_dim,
                        h,
                        0.08,
                    );
                    b.add_linear_q8(format!("{p}.self_attn.indexer.wk"), idx_dim, h, 0.08);
                    b.add_linear_q8(
                        format!("{p}.self_attn.indexer.weights_proj"),
                        idx_heads,
                        h,
                        0.1,
                    );
                    b.add_bf16(
                        format!("{p}.self_attn.indexer.q_input_norm.weight"),
                        vec![h],
                        0.05,
                        1.0,
                    );
                    b.add_bf16(
                        format!("{p}.self_attn.indexer.q_input_norm.bias"),
                        vec![h],
                        0.02,
                        0.0,
                    );
                    b.add_bf16(
                        format!("{p}.self_attn.indexer.k_norm.weight"),
                        vec![idx_dim],
                        0.05,
                        1.0,
                    );
                    b.add_bf16(
                        format!("{p}.self_attn.indexer.k_norm.bias"),
                        vec![idx_dim],
                        0.02,
                        0.0,
                    );
                }

                if ffn_types[l] != "none" {
                    b.add_f32(
                        format!("{p}.ffn_wide_residual.read_logit"),
                        vec![3],
                        0.2,
                        0.0,
                    );
                    b.add_f32(
                        format!("{p}.ffn_wide_residual.write_logit"),
                        vec![3],
                        0.2,
                        -2.0,
                    );
                    b.add_f32(
                        format!("{p}.ffn_wide_residual.retention_logit"),
                        vec![3],
                        0.2,
                        2.0,
                    );
                    b.add_bf16(
                        format!("{p}.post_attention_layernorm.weight"),
                        vec![h],
                        0.05,
                        1.0,
                    );
                }
                if ffn_types[l] == "dense" {
                    b.add_linear_q8(format!("{p}.mlp.w1"), inter, h, 0.06);
                    b.add_linear_q8(format!("{p}.mlp.w2"), h, inter, 0.06);
                } else if ffn_types[l] == "moe" {
                    b.add_f32(
                        format!("{p}.mlp.shortcut_wide_residual.read_logit"),
                        vec![3],
                        0.2,
                        0.0,
                    );
                    b.add_bf16(format!("{p}.mlp.shortcut_norm.weight"), vec![h], 0.05, 1.0);
                    b.add_linear_q8(format!("{p}.mlp.gate"), experts, h, 0.1);
                    b.add_f32(format!("{p}.mlp.router_biases"), vec![experts], 0.05, 0.0);
                    b.add_linear_q8(
                        format!("{p}.mlp.routed_expert_down_proj"),
                        moe_latent,
                        h,
                        0.06,
                    );
                    b.add_bf16(
                        format!("{p}.mlp.routed_expert_norm.weight"),
                        vec![moe_latent],
                        0.05,
                        1.0,
                    );
                    b.add_linear_q8(
                        format!("{p}.mlp.routed_expert_up_proj"),
                        h,
                        moe_latent,
                        0.06,
                    );
                    b.add_linear_q8(format!("{p}.mlp.shared_experts.w1"), inter, h, 0.06);
                    b.add_linear_q8(format!("{p}.mlp.shared_experts.w2"), h, inter, 0.06);
                    b.add_mxfp4_bank(
                        format!("{p}.mlp.switch_mlp.w1"),
                        experts,
                        moe_inter,
                        moe_latent,
                    );
                    b.add_mxfp4_bank(
                        format!("{p}.mlp.switch_mlp.w2"),
                        experts,
                        moe_latent,
                        moe_inter,
                    );
                }
            }

            let mp = "language_model.mtp";
            let l0 = "language_model.mtp.layers.0";
            b.add_bf16(format!("{mp}.norm_e.weight"), vec![h], 0.05, 1.0);
            b.add_bf16(format!("{mp}.norm_h.weight"), vec![h], 0.05, 1.0);
            b.add_linear_q8(format!("{mp}.eagle_linear"), h, 2 * h, 0.05);
            b.add_bf16(format!("{mp}.norm.weight"), vec![h], 0.05, 1.0);
            b.add_bf16(format!("{l0}.input_layernorm.weight"), vec![h], 0.05, 1.0);
            b.add_bf16(
                format!("{l0}.post_attention_layernorm.weight"),
                vec![h],
                0.05,
                1.0,
            );
            b.add_linear_q8(format!("{l0}.self_attn.qkv_proj"), mqa_qkv_dim, h, 0.06);
            b.add_linear_q8(format!("{l0}.self_attn.o_proj"), h, mqa_q_dim, 0.06);
            b.add_linear_q8(
                format!("{l0}.self_attn.indexer.wq_b"),
                idx_heads * idx_dim,
                h,
                0.08,
            );
            b.add_linear_q8(format!("{l0}.self_attn.indexer.wk"), idx_dim, h, 0.08);
            b.add_linear_q8(
                format!("{l0}.self_attn.indexer.weights_proj"),
                idx_heads,
                h,
                0.1,
            );
            b.add_bf16(
                format!("{l0}.self_attn.indexer.q_input_norm.weight"),
                vec![h],
                0.05,
                1.0,
            );
            b.add_bf16(
                format!("{l0}.self_attn.indexer.q_input_norm.bias"),
                vec![h],
                0.02,
                0.0,
            );
            b.add_bf16(
                format!("{l0}.self_attn.indexer.k_norm.weight"),
                vec![idx_dim],
                0.05,
                1.0,
            );
            b.add_bf16(
                format!("{l0}.self_attn.indexer.k_norm.bias"),
                vec![idx_dim],
                0.02,
                0.0,
            );
            b.add_bf16(format!("{l0}.mlp.shortcut_norm.weight"), vec![h], 0.05, 1.0);
            b.add_linear_q8(format!("{l0}.mlp.gate"), experts, h, 0.1);
            b.add_f32(format!("{l0}.mlp.router_biases"), vec![experts], 0.05, 0.0);
            b.add_linear_q8(
                format!("{l0}.mlp.routed_expert_down_proj"),
                moe_latent,
                h,
                0.06,
            );
            b.add_bf16(
                format!("{l0}.mlp.routed_expert_norm.weight"),
                vec![moe_latent],
                0.05,
                1.0,
            );
            b.add_linear_q8(
                format!("{l0}.mlp.routed_expert_up_proj"),
                h,
                moe_latent,
                0.06,
            );
            b.add_linear_q8(format!("{l0}.mlp.shared_experts.w1"), inter, h, 0.06);
            b.add_linear_q8(format!("{l0}.mlp.shared_experts.w2"), h, inter, 0.06);
            b.add_mxfp4_bank(
                format!("{l0}.mlp.switch_mlp.w1"),
                experts,
                moe_inter,
                moe_latent,
            );
            b.add_mxfp4_bank(
                format!("{l0}.mlp.switch_mlp.w2"),
                experts,
                moe_latent,
                moe_inter,
            );

            let mut text_map = serde_json::Map::new();
            text_map.insert("model_type".into(), serde_json::json!("mistral_large5"));
            text_map.insert("vocab_size".into(), serde_json::json!(vocab));
            text_map.insert("hidden_size".into(), serde_json::json!(h));
            text_map.insert("num_hidden_layers".into(), serde_json::json!(4));
            text_map.insert("layer_types".into(), serde_json::json!(layer_types));
            text_map.insert("ffn_layer_types".into(), serde_json::json!(ffn_types));
            text_map.insert("num_residual_streams".into(), serde_json::json!(3));
            text_map.insert("wide_residual_max_forget".into(), serde_json::json!(0.1));
            text_map.insert("linear_num_key_heads".into(), serde_json::json!(lin_heads));
            text_map.insert(
                "linear_num_value_heads".into(),
                serde_json::json!(lin_heads),
            );
            text_map.insert("linear_key_head_dim".into(), serde_json::json!(lin_dk));
            text_map.insert("linear_value_head_dim".into(), serde_json::json!(lin_dv));
            text_map.insert(
                "linear_num_householder".into(),
                serde_json::json!(lin_steps),
            );
            text_map.insert("linear_conv_kernel_dim".into(), serde_json::json!(conv_k));
            text_map.insert("num_attention_heads".into(), serde_json::json!(attn_heads));
            text_map.insert("num_key_value_heads".into(), serde_json::json!(1));
            text_map.insert("head_dim".into(), serde_json::json!(head_dim));
            text_map.insert("v_head_dim".into(), serde_json::json!(head_dim));
            text_map.insert("index_topk".into(), serde_json::json!(index_topk));
            text_map.insert("index_n_heads".into(), serde_json::json!(idx_heads));
            text_map.insert("index_head_dim".into(), serde_json::json!(idx_dim));
            text_map.insert("indexer_norm_eps".into(), serde_json::json!(1e-6));
            text_map.insert("n_routed_experts".into(), serde_json::json!(experts));
            text_map.insert("num_experts_per_tok".into(), serde_json::json!(top_k));
            text_map.insert("n_shared_experts".into(), serde_json::json!(1));
            text_map.insert("moe_latent_size".into(), serde_json::json!(moe_latent));
            text_map.insert("moe_intermediate_size".into(), serde_json::json!(moe_inter));
            text_map.insert("intermediate_size".into(), serde_json::json!(inter));
            text_map.insert("routed_scaling_factor".into(), serde_json::json!(3.16));
            text_map.insert(
                "activation_tanh_clamp_scale".into(),
                serde_json::json!(16.0),
            );
            text_map.insert("scoring_func".into(), serde_json::json!("sigmoid"));
            text_map.insert("router_bias_space".into(), serde_json::json!("score"));
            text_map.insert("norm_topk_prob".into(), serde_json::json!(true));
            text_map.insert("use_load_balancing_bias".into(), serde_json::json!(true));
            text_map.insert("shortcut_moe_pos1".into(), serde_json::json!(true));
            text_map.insert("rms_norm_eps".into(), serde_json::json!(1e-5));
            text_map.insert("tie_word_embeddings".into(), serde_json::json!(false));
            text_map.insert("unemb_logits_in_fp32".into(), serde_json::json!(true));
            text_map.insert("bos_token_id".into(), serde_json::json!(1));
            text_map.insert("eos_token_id".into(), serde_json::json!(2));
            text_map.insert("pad_token_id".into(), serde_json::json!(11));
            text_map.insert(
                "mtp_config".into(),
                serde_json::json!({
                    "num_nextn_predict_layers": 1,
                    "depth": 3,
                    "shortcut_moe": true,
                    "index_topk": index_topk
                }),
            );
            let cfg_doc = serde_json::json!({
                "architectures": ["MistralLarge5ForConditionalGeneration"],
                "model_type": "mistral_large5",
                "text_config": serde_json::Value::Object(text_map)
            });
            fs::write(
                dir.path().join("config.json"),
                serde_json::to_string_pretty(&cfg_doc).unwrap(),
            )
            .expect("write config.json");
            write_safetensors(&dir.path().join("model.safetensors"), &b.tensors);
            dir
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn batched_c1_vs_c2_decode_parity_across_index_topk_boundary() {
        let dir = batched_parity_helpers::build_mini_hybrid_checkpoint(6);
        let opts = MistralLarge5RuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            kv_pool_pages: Some(64),
            kv_format: KvFormat::Bf16,
            planned_extra_uma_bytes: 0,
            ..Default::default()
        };
        let mut model = MistralLarge5Model::open(dir.path(), opts).expect("open model");

        let prompt0 = [1u32, 7, 13, 21, 34, 5, 19, 42, 8];
        let prompt1 = [1u32, 50, 3, 18, 29, 44, 11, 6, 37];

        let mut ref0 = model.new_session().expect("ref0");
        let mut ref1 = model.new_session().expect("ref1");
        let mut bat0 = model.new_session().expect("bat0");
        let mut bat1 = model.new_session().expect("bat1");

        let out_r0 = model
            .forward_tokens(
                &mut ref0,
                &prompt0,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("prefill ref0");
        let out_r1 = model
            .forward_tokens(
                &mut ref1,
                &prompt1,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("prefill ref1");
        let out_b0 = model
            .forward_tokens(
                &mut bat0,
                &prompt0,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("prefill bat0");
        let out_b1 = model
            .forward_tokens(
                &mut bat1,
                &prompt1,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("prefill bat1");

        let mut tok_r0 = out_r0.greedy_tokens[0];
        let mut tok_r1 = out_r1.greedy_tokens[0];
        let mut tok_b0 = out_b0.greedy_tokens[0];
        let mut tok_b1 = out_b1.greedy_tokens[0];
        assert_eq!(tok_b0, tok_r0);
        assert_eq!(tok_b1, tok_r1);

        // Cross index_topk=6 boundary over 8 decode steps with batched c=2 vs c=1 reference.
        for step in 0..8 {
            let sr0 = model
                .forward_tokens(
                    &mut ref0,
                    &[tok_r0],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("decode ref0");
            let sr1 = model
                .forward_tokens(
                    &mut ref1,
                    &[tok_r1],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("decode ref1");
            tok_r0 = sr0.greedy_tokens[0];
            tok_r1 = sr1.greedy_tokens[0];

            let mut slices = [
                MistralDecodeLaneSlice {
                    session: &mut bat0,
                    tokens: std::slice::from_ref(&tok_b0),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: &mut bat1,
                    tokens: std::slice::from_ref(&tok_b1),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
            ];
            let sb = model
                .forward_lanes_batched(&mut slices, BatchedLogitMode::GreedyLastRowPerLane)
                .expect("batched c=2 decode");
            tok_b0 = sb.lane_greedy_tokens[0][0];
            tok_b1 = sb.lane_greedy_tokens[1][0];
            assert_eq!(
                tok_b0, tok_r0,
                "lane 0 greedy mismatch vs c=1 baseline at step {step}"
            );
            assert_eq!(
                tok_b1, tok_r1,
                "lane 1 greedy mismatch vs c=1 baseline at step {step}"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn batched_c2_mtp_verify_and_rollback_parity_vs_m1() {
        let dir = batched_parity_helpers::build_mini_hybrid_checkpoint(6);
        let opts = MistralLarge5RuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            kv_pool_pages: Some(64),
            kv_format: KvFormat::Bf16,
            mtp_kv_pool_pages: Some(16),
            ..Default::default()
        };
        let mut model = MistralLarge5Model::open(dir.path(), opts).expect("open model");

        let prompt0 = [1u32, 8, 15, 22, 29, 36, 43, 50, 57];
        let prompt1 = [1u32, 58, 49, 40, 31, 22, 13, 4, 17];

        let mut ref0 = model.new_session().expect("ref0");
        let mut ref1 = model.new_session().expect("ref1");
        let mut bat0 = model.new_session().expect("bat0");
        let mut bat1 = model.new_session().expect("bat1");

        model.enable_session_mtp(&mut ref0).expect("mtp ref0");
        model.enable_session_mtp(&mut ref1).expect("mtp ref1");
        model.enable_session_mtp(&mut bat0).expect("mtp bat0");
        model.enable_session_mtp(&mut bat1).expect("mtp bat1");

        let p_r0 = model
            .forward_tokens(
                &mut ref0,
                &prompt0,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("ref0 prefill");
        let p_r1 = model
            .forward_tokens(
                &mut ref1,
                &prompt1,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("ref1 prefill");
        let p_b0 = model
            .forward_tokens(
                &mut bat0,
                &prompt0,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("bat0 prefill");
        let p_b1 = model
            .forward_tokens(
                &mut bat1,
                &prompt1,
                LogitMode::GreedyLastRow,
                &[],
                None,
                false,
            )
            .expect("bat1 prefill");

        let anc0 = p_r0.greedy_tokens[0];
        let anc1 = p_r1.greedy_tokens[0];
        assert_eq!(anc0, p_b0.greedy_tokens[0]);
        assert_eq!(anc1, p_b1.greedy_tokens[0]);

        // Batched 1-CB draft vs single-lane propose_mtp must match bit-exact.
        let dr0 = model.propose_mtp(&mut ref0, anc0, 3).expect("propose ref0");
        let dr1 = model.propose_mtp(&mut ref1, anc1, 3).expect("propose ref1");
        let db = model
            .propose_mtp_batched_1cb(&mut [(&mut bat0, anc0), (&mut bat1, anc1)], 3)
            .expect("propose_mtp_batched_1cb");
        assert_eq!(db[0].draft_tokens, dr0.draft_tokens);
        assert_eq!(db[1].draft_tokens, dr1.draft_tokens);

        // Intentionally diverge draft[1] so keep=2 partial accept + GDP TreeNonDestructive rollback fires on both lanes.
        let wrong0 = (dr0.draft_tokens[1] + 7) % 64;
        let wrong1 = (dr1.draft_tokens[1] + 11) % 64;
        let win0 = [anc0, dr0.draft_tokens[0], wrong0, dr0.draft_tokens[2]];
        let win1 = [anc1, dr1.draft_tokens[0], wrong1, dr1.draft_tokens[2]];

        // Step 1-token reference path for kept prefix (2 tokens = [anchor, d0]).
        let mut ref0_next = 0u32;
        for &tok in &win0[..2] {
            let o = model
                .forward_tokens(
                    &mut ref0,
                    &[tok],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("ref0 kept");
            ref0_next = o.greedy_tokens[0];
        }
        let mut ref1_next = 0u32;
        for &tok in &win1[..2] {
            let o = model
                .forward_tokens(
                    &mut ref1,
                    &[tok],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("ref1 kept");
            ref1_next = o.greedy_tokens[0];
        }

        let pre_pos0 = bat0.position;
        let pre_pos1 = bat1.position;
        let bat_verify = {
            let mut slices = [
                MistralDecodeLaneSlice {
                    session: &mut bat0,
                    tokens: &win0,
                    capture_gdp_tree_snaps: true,
                    capture_mtp_h_gpu: true,
                },
                MistralDecodeLaneSlice {
                    session: &mut bat1,
                    tokens: &win1,
                    capture_gdp_tree_snaps: true,
                    capture_mtp_h_gpu: true,
                },
            ];
            model
                .forward_lanes_batched(&mut slices, BatchedLogitMode::GreedyAllRows)
                .expect("batched mtp verify")
        };

        assert_eq!(bat_verify.lane_greedy_tokens[0][1], ref0_next);
        assert_eq!(bat_verify.lane_greedy_tokens[1][1], ref1_next);

        model
            .finalize_batched_mtp_verify_lane(&mut bat0, pre_pos0, &win0, 2)
            .expect("finalize bat0");
        model
            .finalize_batched_mtp_verify_lane(&mut bat1, pre_pos1, &win1, 2)
            .expect("finalize bat1");
        assert_eq!(bat0.position, pre_pos0 + 2);
        assert_eq!(bat1.position, pre_pos1 + 2);

        // Next round after rollback must execute pending_gdp_rollback cleanly and match M=1 reference.
        let mut b_tok0 = bat_verify.lane_greedy_tokens[0][1];
        let mut b_tok1 = bat_verify.lane_greedy_tokens[1][1];
        let mut r_tok0 = ref0_next;
        let mut r_tok1 = ref1_next;
        for step in 0..3 {
            let r0_step = model
                .forward_tokens(
                    &mut ref0,
                    &[r_tok0],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("ref0 post-rollback");
            let r1_step = model
                .forward_tokens(
                    &mut ref1,
                    &[r_tok1],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("ref1 post-rollback");
            r_tok0 = r0_step.greedy_tokens[0];
            r_tok1 = r1_step.greedy_tokens[0];

            let mut slices = [
                MistralDecodeLaneSlice {
                    session: &mut bat0,
                    tokens: std::slice::from_ref(&b_tok0),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: &mut bat1,
                    tokens: std::slice::from_ref(&b_tok1),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
            ];
            let b_step = model
                .forward_lanes_batched(&mut slices, BatchedLogitMode::GreedyLastRowPerLane)
                .expect("batched post-rollback");
            b_tok0 = b_step.lane_greedy_tokens[0][0];
            b_tok1 = b_step.lane_greedy_tokens[1][0];
            assert_eq!(b_tok0, r_tok0, "lane 0 rollback divergence at step {step}");
            assert_eq!(b_tok1, r_tok1, "lane 1 rollback divergence at step {step}");
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn intermediate_prefill_scan_large_vs_small_chunk_parity() {
        let dir = batched_parity_helpers::build_mini_hybrid_checkpoint(6);
        let opts = MistralLarge5RuntimeOptions {
            max_context: 128,
            max_batch_tokens: 64,
            kv_pool_pages: Some(64),
            kv_format: KvFormat::Bf16,
            ..Default::default()
        };
        let mut model = MistralLarge5Model::open(dir.path(), opts).expect("open model");

        let tokens: Vec<u32> = (0..22).map(|i| ((i * 7 + 3) % 64) as u32).collect();

        // Large-chunk path: 18-token LogitMode::None -> StepPhase::IntermediatePrefillScan,
        // followed by final 4-token FinalPrefillChunk.
        let mut sess_large = model.new_session().expect("sess_large");
        let mid_large = model
            .forward_tokens(
                &mut sess_large,
                &tokens[..18],
                LogitMode::None,
                &[],
                None,
                false,
            )
            .expect("large intermediate scan");
        assert!(mid_large.logits.is_empty());
        assert!(mid_large.greedy_tokens.is_empty());
        let out_large = model
            .forward_tokens(
                &mut sess_large,
                &tokens[18..],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .expect("large final chunk");

        // Small-chunk path: 8 + 8 (<= 16) + 6 final.
        let mut sess_small = model.new_session().expect("sess_small");
        model
            .forward_tokens(
                &mut sess_small,
                &tokens[..8],
                LogitMode::None,
                &[],
                None,
                false,
            )
            .expect("small chunk 0");
        model
            .forward_tokens(
                &mut sess_small,
                &tokens[8..16],
                LogitMode::None,
                &[],
                None,
                false,
            )
            .expect("small chunk 1");
        let out_small = model
            .forward_tokens(
                &mut sess_small,
                &tokens[16..],
                LogitMode::LastRow,
                &[],
                None,
                false,
            )
            .expect("small final chunk");

        let cmp = compare_logits(&out_large.logits, &out_small.logits);
        assert!(
            cmp.cosine_similarity >= 0.9999 && cmp.max_abs_diff <= 1e-2,
            "large vs small prefill logits diverged: cos={} max_diff={}",
            cmp.cosine_similarity,
            cmp.max_abs_diff
        );
        assert_eq!(cmp.argmax_a, cmp.argmax_b);

        let mut tok_l = cmp.argmax_a as u32;
        let mut tok_s = cmp.argmax_b as u32;
        for step in 0..4 {
            let nl = model
                .forward_tokens(
                    &mut sess_large,
                    &[tok_l],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("decode large");
            let ns = model
                .forward_tokens(
                    &mut sess_small,
                    &[tok_s],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("decode small");
            tok_l = nl.greedy_tokens[0];
            tok_s = ns.greedy_tokens[0];
            assert_eq!(tok_l, tok_s, "post-prefill decode mismatch at step {step}");
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn concurrent_5wave_1cb_matches_serial_bit_exact() {
        let dir = batched_parity_helpers::build_mini_hybrid_checkpoint(6);
        let base_opts = MistralLarge5RuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            kv_pool_pages: Some(64),
            kv_format: KvFormat::Bf16,
            planned_extra_uma_bytes: 0,
            enable_concurrent_1cb: false,
            ..Default::default()
        };
        let conc_opts = MistralLarge5RuntimeOptions {
            enable_concurrent_1cb: true,
            ..base_opts.clone()
        };
        let mut serial_model = MistralLarge5Model::open(dir.path(), base_opts).expect("serial");
        let mut conc_model = MistralLarge5Model::open(dir.path(), conc_opts).expect("concurrent");

        let prompt0 = [1u32, 7, 13, 21, 34, 5, 19, 42, 8];
        let prompt1 = [1u32, 50, 3, 18, 29, 44, 11, 6, 37];

        let mut s0 = serial_model.new_session().expect("s0");
        let mut s1 = serial_model.new_session().expect("s1");
        let mut c0 = conc_model.new_session().expect("c0");
        let mut c1 = conc_model.new_session().expect("c1");

        let os0 = serial_model
            .forward_tokens(&mut s0, &prompt0, LogitMode::LastRow, &[], None, false)
            .expect("prefill s0");
        let oc0 = conc_model
            .forward_tokens(&mut c0, &prompt0, LogitMode::LastRow, &[], None, false)
            .expect("prefill c0");
        let os1 = serial_model
            .forward_tokens(&mut s1, &prompt1, LogitMode::LastRow, &[], None, false)
            .expect("prefill s1");
        let oc1 = conc_model
            .forward_tokens(&mut c1, &prompt1, LogitMode::LastRow, &[], None, false)
            .expect("prefill c1");

        let mut tok_s0 = compare_logits(&os0.logits, &oc0.logits).argmax_a as u32;
        let mut tok_c0 = compare_logits(&os0.logits, &oc0.logits).argmax_b as u32;
        let mut tok_s1 = compare_logits(&os1.logits, &oc1.logits).argmax_a as u32;
        let mut tok_c1 = compare_logits(&os1.logits, &oc1.logits).argmax_b as u32;
        assert_eq!(tok_s0, tok_c0);
        assert_eq!(tok_s1, tok_c1);

        // Compare c=1 single-token decode (M=1) and c=2 batched decode (M=2, M=4 verify).
        for step in 0..4 {
            let ls = serial_model
                .forward_tokens(&mut s0, &[tok_s0], LogitMode::LastRow, &[], None, false)
                .expect("serial c=1");
            let lc = conc_model
                .forward_tokens(&mut c0, &[tok_c0], LogitMode::LastRow, &[], None, false)
                .expect("concurrent c=1");
            let cmp = compare_logits(&ls.logits, &lc.logits);
            assert!(
                cmp.max_abs_diff <= 1e-4 && cmp.argmax_a == cmp.argmax_b,
                "c=1 serial vs concurrent diverged at step {step}: max_diff={} argmax=({}, {})",
                cmp.max_abs_diff,
                cmp.argmax_a,
                cmp.argmax_b
            );
            tok_s0 = cmp.argmax_a as u32;
            tok_c0 = cmp.argmax_b as u32;
        }

        // Compare c=2 batched decode (M=2) and M=4 verify rows.
        for step in 0..4 {
            let mut ss = [
                MistralDecodeLaneSlice {
                    session: &mut s0,
                    tokens: std::slice::from_ref(&tok_s0),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: &mut s1,
                    tokens: std::slice::from_ref(&tok_s1),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
            ];
            let mut cs = [
                MistralDecodeLaneSlice {
                    session: &mut c0,
                    tokens: std::slice::from_ref(&tok_c0),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: &mut c1,
                    tokens: std::slice::from_ref(&tok_c1),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
            ];
            let bs = serial_model
                .forward_lanes_batched(&mut ss, BatchedLogitMode::GreedyLastRowPerLane)
                .expect("serial c=2");
            let bc = conc_model
                .forward_lanes_batched(&mut cs, BatchedLogitMode::GreedyLastRowPerLane)
                .expect("concurrent c=2");
            assert_eq!(
                bs.lane_greedy_tokens, bc.lane_greedy_tokens,
                "c=2 serial vs concurrent greedy mismatch at step {step}"
            );
            tok_s0 = bs.lane_greedy_tokens[0][0];
            tok_c0 = bc.lane_greedy_tokens[0][0];
            tok_s1 = bs.lane_greedy_tokens[1][0];
            tok_c1 = bc.lane_greedy_tokens[1][0];
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn t_batched_4lane_decode_and_mtp_1cb_parity() {
        let dir = batched_parity_helpers::build_mini_hybrid_checkpoint(6);
        let opts = MistralLarge5RuntimeOptions {
            max_context: 128,
            max_batch_tokens: 32,
            kv_pool_pages: Some(64),
            kv_format: KvFormat::Bf16,
            mtp_kv_pool_pages: Some(32),
            ..Default::default()
        };
        let mut model = MistralLarge5Model::open(dir.path(), opts).expect("open model");

        let prompts: [[u32; 9]; 4] = [
            [1u32, 8, 15, 22, 29, 36, 43, 50, 57],
            [1u32, 58, 49, 40, 31, 22, 13, 4, 17],
            [1u32, 3, 19, 27, 44, 12, 55, 6, 33],
            [1u32, 61, 42, 25, 11, 48, 30, 9, 20],
        ];

        let mut refs: Vec<MistralLarge5SessionState> =
            (0..4).map(|_| model.new_session().expect("ref")).collect();
        let mut bats: Vec<MistralLarge5SessionState> =
            (0..4).map(|_| model.new_session().expect("bat")).collect();
        for sess in refs.iter_mut().chain(bats.iter_mut()) {
            model.enable_session_mtp(sess).expect("enable mtp");
        }
        assert!(
            model.q2_draft_lm_head_bytes() > 0,
            "Q2DraftLmHead must be built for Q8 lm_head"
        );

        let mut ref_anchors = [0u32; 4];
        let mut bat_anchors = [0u32; 4];
        for i in 0..4 {
            let pr = model
                .forward_tokens(
                    &mut refs[i],
                    &prompts[i],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("ref prefill");
            let pb = model
                .forward_tokens(
                    &mut bats[i],
                    &prompts[i],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("bat prefill");
            ref_anchors[i] = pr.greedy_tokens[0];
            bat_anchors[i] = pb.greedy_tokens[0];
            assert_eq!(bat_anchors[i], ref_anchors[i]);
        }

        // Round 1: batched c=4 1-CB MTP draft (`depth = 1`, total verify M = 4 * 2 = 8)
        // must match 4 independent single-lane sessions bit-for-bit across both propose
        // and verify (including partial/all-accept + GDP rollback + GPU-resident MTP taps).
        for round in 0..2 {
            let mut ref_drafts = Vec::with_capacity(4);
            for i in 0..4 {
                ref_drafts.push(
                    model
                        .propose_mtp(&mut refs[i], ref_anchors[i], 1)
                        .expect("ref propose"),
                );
            }
            let bat_drafts = {
                let [b0, b1, b2, b3] = bats.as_mut_slice() else {
                    unreachable!();
                };
                model
                    .propose_mtp_batched_1cb(
                        &mut [
                            (b0, bat_anchors[0]),
                            (b1, bat_anchors[1]),
                            (b2, bat_anchors[2]),
                            (b3, bat_anchors[3]),
                        ],
                        1,
                    )
                    .expect("c=4 propose_mtp_batched_1cb")
            };
            for i in 0..4 {
                assert_eq!(
                    bat_drafts[i].draft_tokens, ref_drafts[i].draft_tokens,
                    "round {round} lane {i} c=4 1-CB draft mismatch"
                );
            }

            let mut ref_emitted = Vec::with_capacity(4);
            for i in 0..4 {
                let win = [ref_anchors[i], ref_drafts[i].draft_tokens[0]];
                let vo = model
                    .verify_mtp_with_keep_hook(&mut refs[i], &win, |em| em.len())
                    .expect("ref verify");
                ref_emitted.push(vo.emitted_tokens);
            }

            let bat_wins: Vec<[u32; 2]> = (0..4)
                .map(|i| [bat_anchors[i], bat_drafts[i].draft_tokens[0]])
                .collect();
            let pre_positions: Vec<usize> = bats.iter().map(|s| s.position).collect();
            let bat_verify = {
                let [b0, b1, b2, b3] = bats.as_mut_slice() else {
                    unreachable!();
                };
                let mut slices = [
                    MistralDecodeLaneSlice {
                        session: b0,
                        tokens: &bat_wins[0],
                        capture_gdp_tree_snaps: true,
                        capture_mtp_h_gpu: true,
                    },
                    MistralDecodeLaneSlice {
                        session: b1,
                        tokens: &bat_wins[1],
                        capture_gdp_tree_snaps: true,
                        capture_mtp_h_gpu: true,
                    },
                    MistralDecodeLaneSlice {
                        session: b2,
                        tokens: &bat_wins[2],
                        capture_gdp_tree_snaps: true,
                        capture_mtp_h_gpu: true,
                    },
                    MistralDecodeLaneSlice {
                        session: b3,
                        tokens: &bat_wins[3],
                        capture_gdp_tree_snaps: true,
                        capture_mtp_h_gpu: true,
                    },
                ];
                model
                    .forward_lanes_batched(&mut slices, BatchedLogitMode::GreedyAllRows)
                    .expect("c=4 batched verify")
            };

            for i in 0..4 {
                let greedy = &bat_verify.lane_greedy_tokens[i];
                let raw_accepted = greedy
                    .iter()
                    .zip(bat_wins[i][1..].iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let keep = raw_accepted + 1;
                assert_eq!(
                    &greedy[..keep],
                    ref_emitted[i].as_slice(),
                    "round {round} lane {i} c=4 verify mismatch"
                );
                model
                    .finalize_batched_mtp_verify_lane(
                        &mut bats[i],
                        pre_positions[i],
                        &bat_wins[i],
                        keep,
                    )
                    .expect("finalize c=4 lane");
                ref_anchors[i] = *ref_emitted[i].last().unwrap();
                bat_anchors[i] = greedy[keep - 1];
            }
        }

        // Also validate c=4 1-token batched decode after MTP verify matches single-lane decode.
        for step in 0..3 {
            for i in 0..4 {
                let r = model
                    .forward_tokens(
                        &mut refs[i],
                        &[ref_anchors[i]],
                        LogitMode::GreedyLastRow,
                        &[],
                        None,
                        false,
                    )
                    .expect("ref decode");
                ref_anchors[i] = r.greedy_tokens[0];
            }
            let cur_bats = bat_anchors;
            let [b0, b1, b2, b3] = bats.as_mut_slice() else {
                unreachable!();
            };
            let mut slices = [
                MistralDecodeLaneSlice {
                    session: b0,
                    tokens: std::slice::from_ref(&cur_bats[0]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b1,
                    tokens: std::slice::from_ref(&cur_bats[1]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b2,
                    tokens: std::slice::from_ref(&cur_bats[2]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b3,
                    tokens: std::slice::from_ref(&cur_bats[3]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
            ];
            let sb = model
                .forward_lanes_batched(&mut slices, BatchedLogitMode::GreedyLastRowPerLane)
                .expect("c=4 decode");
            for i in 0..4 {
                bat_anchors[i] = sb.lane_greedy_tokens[i][0];
                assert_eq!(
                    bat_anchors[i], ref_anchors[i],
                    "post-MTP c=4 decode mismatch lane {i} step {step}"
                );
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn t_batched_3_and_8lane_mtp_1cb_and_decode_parity() {
        let dir = batched_parity_helpers::build_mini_hybrid_checkpoint(6);
        let opts = MistralLarge5RuntimeOptions {
            max_context: 64,
            max_batch_tokens: 32,
            kv_pool_pages: Some(96),
            kv_format: KvFormat::Bf16,
            mtp_kv_pool_pages: Some(48),
            ..Default::default()
        };
        let mut model = MistralLarge5Model::open(dir.path(), opts).expect("open model");

        let prompts: [[u32; 7]; 8] = [
            [1u32, 8, 15, 22, 29, 36, 43],
            [1u32, 58, 49, 40, 31, 22, 13],
            [1u32, 3, 19, 27, 44, 12, 55],
            [1u32, 61, 42, 25, 11, 48, 30],
            [1u32, 5, 14, 23, 32, 41, 50],
            [1u32, 52, 43, 34, 25, 16, 7],
            [1u32, 9, 21, 33, 45, 57, 18],
            [1u32, 60, 47, 35, 24, 10, 2],
        ];

        let mut refs: Vec<MistralLarge5SessionState> =
            (0..8).map(|_| model.new_session().expect("ref")).collect();
        let mut bats: Vec<MistralLarge5SessionState> =
            (0..8).map(|_| model.new_session().expect("bat")).collect();
        for sess in refs.iter_mut().chain(bats.iter_mut()) {
            model.enable_session_mtp(sess).expect("enable mtp");
        }

        let mut ref_anchors = [0u32; 8];
        let mut bat_anchors = [0u32; 8];
        for i in 0..8 {
            let pr = model
                .forward_tokens(
                    &mut refs[i],
                    &prompts[i],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("ref prefill");
            let pb = model
                .forward_tokens(
                    &mut bats[i],
                    &prompts[i],
                    LogitMode::GreedyLastRow,
                    &[],
                    None,
                    false,
                )
                .expect("bat prefill");
            ref_anchors[i] = pr.greedy_tokens[0];
            bat_anchors[i] = pb.greedy_tokens[0];
        }

        // 1. Verify c=8 full-width 1-CB MTP draft (depth = 2 -> M = 8, hitting `r8` + `Q2DraftLmHead`)
        // matches 8 independent single-lane proposals bit-for-bit.
        let ref_d8: Vec<Vec<u32>> = (0..8)
            .map(|i| {
                model
                    .propose_mtp(&mut refs[i], ref_anchors[i], 2)
                    .expect("ref8")
                    .draft_tokens
            })
            .collect();
        let bat_d8 = {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = bats.as_mut_slice() else {
                unreachable!();
            };
            model
                .propose_mtp_batched_1cb(
                    &mut [
                        (b0, bat_anchors[0]),
                        (b1, bat_anchors[1]),
                        (b2, bat_anchors[2]),
                        (b3, bat_anchors[3]),
                        (b4, bat_anchors[4]),
                        (b5, bat_anchors[5]),
                        (b6, bat_anchors[6]),
                        (b7, bat_anchors[7]),
                    ],
                    2,
                )
                .expect("c=8 propose_mtp_batched_1cb")
        };
        for i in 0..8 {
            assert_eq!(bat_d8[i].draft_tokens, ref_d8[i], "c=8 lane {i} mismatch");
        }

        // 2. Verify c=8 batched 1-token decode matches 8 independent single-lane decodes.
        for step in 0..2 {
            for i in 0..8 {
                let r = model
                    .forward_tokens(
                        &mut refs[i],
                        &[ref_anchors[i]],
                        LogitMode::GreedyLastRow,
                        &[],
                        None,
                        false,
                    )
                    .expect("ref c=8 decode");
                ref_anchors[i] = r.greedy_tokens[0];
            }
            let cur_bats = bat_anchors;
            let [b0, b1, b2, b3, b4, b5, b6, b7] = bats.as_mut_slice() else {
                unreachable!();
            };
            let mut slices = [
                MistralDecodeLaneSlice {
                    session: b0,
                    tokens: std::slice::from_ref(&cur_bats[0]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b1,
                    tokens: std::slice::from_ref(&cur_bats[1]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b2,
                    tokens: std::slice::from_ref(&cur_bats[2]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b3,
                    tokens: std::slice::from_ref(&cur_bats[3]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b4,
                    tokens: std::slice::from_ref(&cur_bats[4]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b5,
                    tokens: std::slice::from_ref(&cur_bats[5]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b6,
                    tokens: std::slice::from_ref(&cur_bats[6]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
                MistralDecodeLaneSlice {
                    session: b7,
                    tokens: std::slice::from_ref(&cur_bats[7]),
                    capture_gdp_tree_snaps: false,
                    capture_mtp_h_gpu: false,
                },
            ];
            let sb = model
                .forward_lanes_batched(&mut slices, BatchedLogitMode::GreedyLastRowPerLane)
                .expect("c=8 decode");
            for i in 0..8 {
                bat_anchors[i] = sb.lane_greedy_tokens[i][0];
                assert_eq!(
                    bat_anchors[i], ref_anchors[i],
                    "c=8 decode mismatch lane {i} step {step}"
                );
            }
        }

        // 3. After fresh decode tokens, verify c=3 odd-lane 1-CB MTP draft matches single-lane.
        let ref_d3: Vec<Vec<u32>> = (0..3)
            .map(|i| {
                model
                    .propose_mtp(&mut refs[i], ref_anchors[i], 2)
                    .expect("ref3")
                    .draft_tokens
            })
            .collect();
        let bat_d3 = {
            let [b0, b1, b2, ..] = bats.as_mut_slice() else {
                unreachable!();
            };
            model
                .propose_mtp_batched_1cb(
                    &mut [
                        (b0, bat_anchors[0]),
                        (b1, bat_anchors[1]),
                        (b2, bat_anchors[2]),
                    ],
                    2,
                )
                .expect("c=3 propose_mtp_batched_1cb")
        };
        for i in 0..3 {
            assert_eq!(bat_d3[i].draft_tokens, ref_d3[i], "c=3 lane {i} mismatch");
        }
    }
}
