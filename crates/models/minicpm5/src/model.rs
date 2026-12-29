#![forbid(unsafe_code)]

//! Metal GPU inference runtime for `minicpm5_moe` (`MiniCPM5MoEForCausalLM`).
//!
//! Composes strictly on top of Genie's model-agnostic `crates/metal` primitives
//! (`linear_dispatch`, `nn_core`, `nn_attn`, `nn_attn_paged`, `nn_moe_grouped`)
//! and `KvPagePool` / `RadixCache` with zero edits to tuned Metal shaders.

use std::cell::RefCell;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use blocks::moe_cache::{
    plan_moe_residency_context_first, ContextFirstResidencyInputs, ExpertHotsetProfile,
    ExpertResidencyPolicy, LayerExpertSpec, MoeLayerCache, StepPhase, UmaResidencyPlan,
    EXPERT_HOTSET_VERSION, SLOT_ABSENT,
};
use metal::io::{
    configure_cold_file_nocache, AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError,
    IoSubmission, IoWaitFence, PreadTransport,
};
use metal::kv_pool::{
    encode_attention_paged, encode_attention_paged_batch_decode,
    encode_attention_split_online_paged, encode_cache_write_v_paged, encode_rope_k_paged,
    encode_rope_qgate_kv_paged_batch, encode_rope_qkv_paged_batch_tree, KvFormat, KvPagePool,
    KvPoolLayout, PagedBatchDecodeConfig, PagedBatchLaneDesc, PagedBatchQkvConfig, PhysicalPage,
    DEFAULT_KV_PAGE_SIZE, MULTIROW_MAX_Q_LEN, PAGED_KV_KERNELS,
};
use metal::metallib::MOE_SPLIT_GROUPED_KERNELS;
use metal::nn::linear_dispatch::{
    encode_embed_gather, encode_linear_typed, required_embed_kernels, required_linear_kernels,
    required_moe_kernels, EmbedWeightFormat, HardwareTier, LinearParams, LinearScratch,
    MoeWeightFormat, WeightFormat,
};
use metal::nn::loop_ops::{
    encode_bf16_matmul_row_f32, encode_moe_route_topk, required_loop_ops_kernels,
    MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace, MoeScoringKind,
    MAX_MOE_INDIRECT_GEMV_TOKENS,
};
use metal::nn::moe::{
    can_piggyback_moe_shared_q4_r1, encode_moe_bucketed_gemm_tensor_w13_wave_with_options,
    encode_moe_bucketed_gemm_tensor_w13_with_options,
    encode_moe_bucketed_gemm_tensor_w4a8_w13_wave,
    encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue, encode_moe_bucketed_gemm_w13_wave,
    encode_moe_bucketed_gemm_w13_with_epilogue, encode_moe_combine_canonical,
    encode_moe_indirect_gemv_w13_wave, encode_moe_indirect_gemv_w13_with_epilogue,
    encode_moe_preplanned_indirect_gemv_w13_with_shared_r1,
    encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue,
    encode_moe_route_and_indirect_gemv_w13_with_epilogue,
    encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue, MoeCombineEpilogue,
    MoeSharedQ4Weights, MoeTensorDispatchOptions, MoeW13Weights,
};
use metal::nn::moe_pool::{
    MoeLayerSlotPool, MoeSlotPool, MoeSlotWriteTarget, MoeStreamWorkspace,
    MOE_SCATTER_WAVE_Y_BF16_KERNEL, MOE_SCATTER_WAVE_Y_F32_KERNEL,
};
use metal::nn::quant_tensor::{
    encode_attention_decode_tensor_paged_split, encode_attention_prefill_tensor_paged,
    encode_attention_prefill_tensor_paged_split, encode_mul_sigmoid_to_f16_g64, encode_q4_gemv_mxu,
    encode_q4_matmul_w4a16_mxu, encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16,
    encode_q4_matmul_w4a8_mxu, encode_rmsnorm_to_f16_g64, encode_rmsnorm_to_i8_g64,
    encode_split3_bf16_to_f32, encode_swiglu_concat_bf16_to_f16_g64,
    encode_swiglu_concat_bf16_to_i8_g64, supports_attention_prefill_tensor_paged,
    tensor_split_attn_plan, tensor_split_decode_attn_plan,
    uses_attention_decode_tensor_paged_split, uses_attention_prefill_tensor_paged_split,
    MxuEpilogue, MxuQ4Weight, MxuSchedule, ATTENTION_PREFILL_TENSOR_PAGED_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL, ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL,
    QUANT_TENSOR_KERNELS,
};
use metal::nn::quant_tensor::{
    encode_attention_decode_tensor_paged_split_stage_at, encode_attention_tensor_split_combine_at,
};
use metal::nn::relpos_prefill::MoeTensorPrefillScratch;
use metal::nn::{
    attention_split_count, encode_add, encode_attention_combine,
    encode_attention_prefill_mma_paged, encode_bf16_matmul_bfloat_mma, encode_f32_to_f16_g64_into,
    encode_f32_to_i8_g64_into, encode_mul_sigmoid_to_i8_g64, encode_q4_decode_g64_add_f32,
    encode_q4_decode_g64_fused3_f32, encode_q4_decode_g64_gate_up_swiglu_f32, encode_rmsnorm,
    q4_tensor_padded_rows, skinny_padded_rows, skinny_row_sums_bytes,
    supports_attention_prefill_mma_paged, w4a8_codes_bytes, w4a8_scales_bytes, ActivationFormat,
    AttentionShape, AttentionSplitShape, Buffer, DeferredCommit, Device, Encoder, F32Act, GpuError,
    ATTENTION_SPLIT_MAX_SLICES, MUL_SIGMOID_TO_I8_G64_KERNEL, Q4_DECODE_G64_KERNELS,
};

use crate::config::{MiniCpm5Config, MiniCpm5ConfigError};
use crate::weights::{
    expand_affine_meta_to_g64_bf16, DiskSpan, ExpertProjDiskIndex, GpuLinear2d,
    MappedDenseMlpWeights, MappedMiniCpm5Weights, MappedMlpWeights, MiniCpm5LayerExpertDiskIndex,
    MiniCpm5Weights, MiniCpm5WeightsError,
};

/// Default maximum batch size allocated in workspace buffers.
pub const DEFAULT_MINICPM5_MAX_BATCH_TOKENS: usize = 512;

/// Default maximum context length when caller leaves context unspecified.
pub const DEFAULT_MINICPM5_MAX_CONTEXT_TOKENS: usize = 8192;

/// Default maximum concurrent lanes supported by [`MiniCpm5Model`].
pub const DEFAULT_MINICPM5_MAX_LANES: usize = 8;

/// Environment variable controlling opt-in `L -> L+1` prefill router lookahead
/// prefetch (off by default; set to `1`, `true`, or `on` to enable).
pub const MOE_PREFILL_LOOKAHEAD_ENV: &str = "GENIE_MOE_PREFILL_LOOKAHEAD";

/// Conservative fallback NVMe read bandwidth (bytes/sec) used to bound speculative
/// `L -> L+1` lookahead prefetch depth against the measured GPU wave compute shadow.
const ASSUMED_NVME_BANDWIDTH_BYTES_PER_SEC: f64 = 3.0e9;

/// Kernel names dispatched directly by [`MiniCpm5Model`].
const SPLIT_QGATE_KERNEL: &str = "split_qgate";
const ROPE_Q_KERNEL: &str = "rope_q";
const MUL_SIGMOID_KERNEL: &str = "mul_sigmoid";
const SWIGLU_MUL_KERNEL: &str = "swiglu_mul";
const ADD_KERNEL: &str = "add";
const ADD_VEC4_KERNEL: &str = "add_vec4";
const RMSNORM_KERNEL: &str = "rmsnorm";
const ATTENTION_COMBINE_KERNEL: &str = "attention_combine";
const ATTENTION_PREFILL_MMA_BF16_KERNEL: &str = "attention_prefill_mma_paged_bf16";
const ATTENTION_PREFILL_MMA_INT8_KERNEL: &str = "attention_prefill_mma_paged_int8";
const ATTENTION_PREFILL_MMA_FP32_KERNEL: &str = "attention_prefill_mma_paged_fp32";

/// Errors returned while opening or running [`MiniCpm5Model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiniCpm5ModelError {
    Config(String),
    Weights(String),
    Gpu(String),
    Io(String),
    ContextExceeded { requested: usize, limit: usize },
    InvalidInput(String),
}

impl fmt::Display for MiniCpm5ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(reason) => write!(formatter, "MiniCPM5 config error: {reason}"),
            Self::Weights(reason) => write!(formatter, "MiniCPM5 weights error: {reason}"),
            Self::Gpu(reason) => write!(formatter, "MiniCPM5 GPU error: {reason}"),
            Self::Io(reason) => write!(formatter, "MiniCPM5 I/O error: {reason}"),
            Self::ContextExceeded { requested, limit } => {
                write!(
                    formatter,
                    "context length {requested} exceeds limit {limit}"
                )
            }
            Self::InvalidInput(reason) => write!(formatter, "invalid MiniCPM5 input: {reason}"),
        }
    }
}

impl std::error::Error for MiniCpm5ModelError {}

impl From<MiniCpm5ConfigError> for MiniCpm5ModelError {
    fn from(error: MiniCpm5ConfigError) -> Self {
        Self::Config(error.to_string())
    }
}

impl From<MiniCpm5WeightsError> for MiniCpm5ModelError {
    fn from(error: MiniCpm5WeightsError) -> Self {
        Self::Weights(error.to_string())
    }
}

impl From<GpuError> for MiniCpm5ModelError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error.to_string())
    }
}

impl From<IoError> for MiniCpm5ModelError {
    fn from(error: IoError) -> Self {
        Self::Io(error.to_string())
    }
}

impl From<blocks::moe_cache::MoeCacheError> for MiniCpm5ModelError {
    fn from(error: blocks::moe_cache::MoeCacheError) -> Self {
        Self::InvalidInput(format!("MoE cache state error: {error}"))
    }
}

/// KV cache precision and pool sizing options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MiniCpm5KvConfig {
    pub format: KvFormat,
    pub page_size: usize,
    pub capacity_pages: Option<usize>,
}

impl Default for MiniCpm5KvConfig {
    fn default() -> Self {
        Self {
            format: KvFormat::Bf16,
            page_size: DEFAULT_KV_PAGE_SIZE,
            capacity_pages: None,
        }
    }
}

/// Options controlling [`MiniCpm5Model::open`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MiniCpm5OpenOptions {
    pub max_context_tokens: usize,
    pub max_batch_tokens: usize,
    pub max_lanes: usize,
    pub kv: MiniCpm5KvConfig,
    /// Intermediate activation precision for prefill and batched projections
    /// (`Bf16` default; `Auto`/`Int8` unlock Apple10 MXU W4A8 linear + W4A8 MoE).
    pub activation_format: ActivationFormat,
}

impl Default for MiniCpm5OpenOptions {
    fn default() -> Self {
        Self {
            max_context_tokens: DEFAULT_MINICPM5_MAX_CONTEXT_TOKENS,
            max_batch_tokens: DEFAULT_MINICPM5_MAX_BATCH_TOKENS,
            max_lanes: DEFAULT_MINICPM5_MAX_LANES,
            kv: MiniCpm5KvConfig::default(),
            activation_format: ActivationFormat::default(),
        }
    }
}

/// Expert residency and streaming options passed alongside [`MiniCpm5OpenOptions`].
///
/// Kept as a separate struct so existing [`MiniCpm5OpenOptions`] struct literals
/// outside `crates/models/minicpm5` continue to compile unchanged.
#[derive(Debug, Clone, Default)]
pub struct MiniCpm5ResidencyOptions {
    pub expert_residency: ExpertResidencyPolicy,
    pub auto_expert_pool_cap_bytes: Option<usize>,
    pub co_resident_models: usize,
    pub burst_step_width: usize,
    pub hotset_profile: Option<ExpertHotsetProfile>,
}

impl MiniCpm5ResidencyOptions {
    /// Set the routed-expert residency policy (`Auto`, `ForceResident`, or `CappedBytes`).
    pub fn with_expert_residency(mut self, policy: ExpertResidencyPolicy) -> Self {
        self.expert_residency = policy;
        self
    }

    /// Set an optional [`ExpertResidencyPolicy::Auto`]-only expert pool cap in bytes.
    pub fn with_auto_expert_pool_cap_bytes(mut self, cap_bytes: Option<usize>) -> Self {
        self.auto_expert_pool_cap_bytes = cap_bytes;
        self
    }

    /// Set the effective co-resident model count `N_eff` for multi-model `Auto` caps.
    pub fn with_co_resident_models(mut self, co_resident_models: usize) -> Self {
        self.co_resident_models = co_resident_models.max(1);
        self
    }

    /// Set the coupon-collector burst step width `W_step` for `B_moe_sustain`.
    pub fn with_burst_step_width(mut self, burst_step_width: usize) -> Self {
        self.burst_step_width = burst_step_width.max(1);
        self
    }

    /// Attach a validated [`ExpertHotsetProfile`] (v2) for concave slot allocation.
    pub fn with_hotset_profile(mut self, profile: Option<ExpertHotsetProfile>) -> Self {
        self.hotset_profile = profile;
        self
    }
}

/// Which rows to project through `lm_head`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniCpm5LogitMode {
    /// Project only the last token row (default for prefill + single-token decode).
    LastRow,
    /// Project every input token row (`[tokens, vocab_size]`).
    AllRows,
}

/// KV cache bytes per token across all layers of `config` for `format`.
pub fn minicpm5_kv_bytes_per_token(config: &MiniCpm5Config, format: KvFormat) -> usize {
    config
        .num_hidden_layers
        .saturating_mul(config.num_key_value_heads)
        .saturating_mul(format.bytes_per_token_per_head(config.head_dim))
}

/// Collect every Metal kernel needed by [`MiniCpm5Model`] across all supported
/// precision formats and hardware tiers.
pub fn required_minicpm5_kernels() -> Vec<&'static str> {
    let mut out = required_loop_ops_kernels();
    let linear_formats = [
        WeightFormat::Q4G64,
        WeightFormat::Q5G64,
        WeightFormat::Q6G64,
        WeightFormat::Q8G64,
        WeightFormat::Bf16,
        WeightFormat::F32,
    ];
    for tier in HardwareTier::ALL {
        out.extend(required_linear_kernels(&linear_formats, tier, true));
        out.extend(required_moe_kernels(
            &[
                MoeWeightFormat::Q4G64,
                MoeWeightFormat::Q5G64,
                MoeWeightFormat::Q6G64,
                MoeWeightFormat::Q8G64,
                MoeWeightFormat::Bf16,
                MoeWeightFormat::F32,
            ],
            tier,
        ));
    }
    out.extend(required_embed_kernels(&[
        EmbedWeightFormat::Q4G64,
        EmbedWeightFormat::Q5G64,
        EmbedWeightFormat::Q6G64,
        EmbedWeightFormat::Q8G64,
        EmbedWeightFormat::Bf16,
        EmbedWeightFormat::F32,
    ]));
    out.extend_from_slice(MOE_SPLIT_GROUPED_KERNELS);
    out.extend_from_slice(PAGED_KV_KERNELS);
    out.extend_from_slice(QUANT_TENSOR_KERNELS);
    out.extend_from_slice(Q4_DECODE_G64_KERNELS);
    out.extend_from_slice(&[
        MOE_SCATTER_WAVE_Y_BF16_KERNEL,
        MOE_SCATTER_WAVE_Y_F32_KERNEL,
        SPLIT_QGATE_KERNEL,
        ROPE_Q_KERNEL,
        MUL_SIGMOID_KERNEL,
        MUL_SIGMOID_TO_I8_G64_KERNEL,
        SWIGLU_MUL_KERNEL,
        ADD_KERNEL,
        ADD_VEC4_KERNEL,
        RMSNORM_KERNEL,
        ATTENTION_COMBINE_KERNEL,
        ATTENTION_PREFILL_MMA_BF16_KERNEL,
        ATTENTION_PREFILL_MMA_INT8_KERNEL,
        ATTENTION_PREFILL_MMA_FP32_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_HD128_BF16_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_HD256_BF16_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_BF16_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_INT8_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_BF16_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_INT8_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL,
        ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL,
    ]);
    out.sort_unstable();
    out.dedup();
    out
}

/// Reusable KV page snapshot for prefix-cache sharing across sessions.
#[derive(Debug, Clone)]
pub struct MiniCpm5Checkpoint {
    /// Complete immutable pages (each holds `page_size` tokens).
    pub pages: Vec<Arc<PhysicalPage>>,
    /// Number of tokens covered (`pages.len() * page_size`).
    pub token_count: usize,
}

/// Per-sequence paged KV state for [`MiniCpm5Model`].
pub struct MiniCpm5Session {
    pages: Vec<Arc<PhysicalPage>>,
    seq_len: usize,
    page_size: usize,
    max_context_tokens: usize,
}

impl MiniCpm5Session {
    fn new(page_size: usize, max_context_tokens: usize) -> Self {
        Self {
            pages: Vec::new(),
            seq_len: 0,
            page_size,
            max_context_tokens,
        }
    }

    /// Number of tokens currently stored in this session's KV cache.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Number of physical pages held by this session.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Borrow the physical KV pages currently owned by this session.
    pub fn pages(&self) -> &[Arc<PhysicalPage>] {
        &self.pages
    }

    /// Reset the session, releasing all page references back to the pool.
    pub fn reset(&mut self) {
        self.pages.clear();
        self.seq_len = 0;
    }

    /// Truncate the session's KV cache back to `new_seq_len` (no-op if
    /// `new_seq_len >= self.seq_len`), releasing any trailing physical pages
    /// beyond `new_seq_len.div_ceil(page_size)` back to the pool.
    ///
    /// Safe for speculative rejection rollback because MiniCPM5 is pure paged
    /// attention with no recurrent state outside the KV pages.
    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len >= self.seq_len {
            return;
        }
        self.seq_len = new_seq_len;
        let needed_pages = new_seq_len.div_ceil(self.page_size);
        self.pages.truncate(needed_pages);
    }

    /// Capture an immutable checkpoint of all full pages currently populated.
    ///
    /// Complete pages are shared zero-copy via `Arc<PhysicalPage>`.
    pub fn capture_full_pages(&self) -> MiniCpm5Checkpoint {
        let full_pages = self.seq_len / self.page_size;
        MiniCpm5Checkpoint {
            pages: self.pages[..full_pages].to_vec(),
            token_count: full_pages * self.page_size,
        }
    }

    /// Restore a session from a shared [`MiniCpm5Checkpoint`] (zero-copy).
    pub fn restore_from_checkpoint(&mut self, checkpoint: &MiniCpm5Checkpoint) {
        self.pages = checkpoint.pages.clone();
        self.seq_len = checkpoint.token_count;
    }

    /// Restore a session directly from owned `Arc<PhysicalPage>` handles (zero-copy).
    pub fn restore_from_pages(&mut self, pages: Vec<Arc<PhysicalPage>>, token_count: usize) {
        self.pages = pages;
        self.seq_len = token_count;
    }

    /// Number of new physical KV pages needed from the pool to append `add_tokens`,
    /// including `+1` when appending into a shared partial tail page requires COW.
    pub fn additional_pages_needed(&self, add_tokens: usize) -> usize {
        let end_tokens = self.seq_len.saturating_add(add_tokens);
        let needed_pages = end_tokens.div_ceil(self.page_size);
        let growth = needed_pages.saturating_sub(self.pages.len());
        let cow_extra = if !self.seq_len.is_multiple_of(self.page_size) {
            let tail_idx = self.seq_len / self.page_size;
            usize::from(
                self.pages
                    .get(tail_idx)
                    .is_some_and(|tail_arc| Arc::strong_count(tail_arc) > 1),
            )
        } else {
            0
        };
        growth + cow_extra
    }

    /// Ensure pages are allocated for writing `[start_pos .. start_pos + add_tokens)`
    /// with copy-on-write cloning if a partially filled tail page is shared.
    fn ensure_writable_pages_at(
        &mut self,
        pool: &Arc<KvPagePool>,
        start_pos: usize,
        add_tokens: usize,
    ) -> Result<Vec<u32>, MiniCpm5ModelError> {
        let end_tokens = start_pos
            .checked_add(add_tokens)
            .ok_or_else(|| MiniCpm5ModelError::InvalidInput("sequence length overflow".into()))?;
        if end_tokens > self.max_context_tokens {
            return Err(MiniCpm5ModelError::ContextExceeded {
                requested: end_tokens,
                limit: self.max_context_tokens,
            });
        }
        let needed_pages = end_tokens.div_ceil(self.page_size);

        // Copy-on-write if we are appending into a shared partial tail page.
        if !start_pos.is_multiple_of(self.page_size) {
            let tail_idx = start_pos / self.page_size;
            if let Some(tail_arc) = self.pages.get_mut(tail_idx) {
                if Arc::strong_count(tail_arc) > 1 {
                    let fresh = pool.allocate()?;
                    fresh.write_bytes(tail_arc.as_bytes())?;
                    *tail_arc = Arc::new(fresh);
                }
            }
        }

        while self.pages.len() < needed_pages {
            self.pages.push(Arc::new(pool.allocate()?));
        }

        Ok(self.pages.iter().map(|p| p.slot_id()).collect())
    }

    /// Ensure pages are allocated for writing `[seq_len .. seq_len + add_tokens)`
    /// with copy-on-write cloning if a partially filled tail page is shared.
    fn ensure_writable_pages(
        &mut self,
        pool: &Arc<KvPagePool>,
        add_tokens: usize,
    ) -> Result<Vec<u32>, MiniCpm5ModelError> {
        self.ensure_writable_pages_at(pool, self.seq_len, add_tokens)
    }
}

/// Handle to a deferred GPU decode forward committed via [`Encoder::finish_deferred`].
pub struct MiniCpm5DeferredForward {
    commit: DeferredCommit,
    lane_tokens: Vec<usize>,
}

/// Reusable GPU scratch workspace for [`MiniCpm5Model`].
struct MiniCpm5Workspace {
    max_tokens: usize,
    max_lanes: usize,
    page_table_stride: usize,
    token_ids: [Buffer; 2],
    hidden: Buffer,
    norm_buf: Buffer,
    qkv_out: Buffer,
    q_proj_out: Buffer,
    q_buf: Buffer,
    gate_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out: Buffer,
    o_out: Buffer,
    mlp_gate_up: Buffer,
    mlp_gate: Buffer,
    mlp_up: Buffer,
    mlp_act: Buffer,
    mlp_act_half: Buffer,
    mlp_act_scales: Buffer,
    mlp_out: Buffer,
    shared_out: Buffer,
    router_logits: Buffer,
    logits_out: Buffer,
    page_table: [Buffer; 2],
    batch_lanes: [Buffer; 2],
    split_partial: Buffer,
    split_meta: Buffer,
    linear_act_scratch: Buffer,
    linear_row_sums: Buffer,
    linear_w4a8_codes: Buffer,
    linear_w4a8_scales: Buffer,
    moe_ws: Option<RefCell<MoeGroupedWorkspace>>,
    moe_tensor_scratch: Option<MoeTensorPrefillScratch>,
}

impl MiniCpm5Workspace {
    fn allocate(
        device: &Device,
        config: &MiniCpm5Config,
        max_tokens: usize,
        max_lanes: usize,
        max_context_tokens: usize,
        page_size: usize,
    ) -> Result<Self, GpuError> {
        let h = config.hidden_size;
        let q_out = config.q_proj_out_features();
        let attn_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.kv_proj_out_features();
        let qkv_dim = q_out + 2 * kv_dim;
        let max_inter = config
            .intermediate_size
            .max(config.shared_intermediate_size())
            .max(1);
        let max_k = h.max(attn_dim).max(max_inter);
        let max_lanes = max_lanes.max(1);
        let page_table_stride = max_context_tokens.div_ceil(page_size).max(1);

        let act_rows = q4_tensor_padded_rows(max_tokens).max(skinny_padded_rows(max_tokens));
        let linear_act_bytes = act_rows * max_k * 2;
        let linear_row_sums_bytes = skinny_row_sums_bytes(max_k).max(64);
        let w4a8_codes_len = w4a8_codes_bytes(max_tokens, max_k).max(64);
        let w4a8_scales_len = w4a8_scales_bytes(max_tokens, max_k).max(64);
        let qkv_out_bytes = (max_tokens * qkv_dim * 2).max(qkv_dim * 4);
        let mlp_gate_up_bytes = (max_tokens * 2 * max_inter * 2).max(2 * max_inter * 4);
        let mlp_act_scales_len = w4a8_scales_bytes(max_tokens, max_inter).max(64);

        // Initial split-KV buffers sized for single-token decode up to
        // ATTENTION_SPLIT_MAX_SLICES (64); grown lazily if split tensor prefill
        // needs a larger workspace.
        let split_partial_bytes =
            config.num_attention_heads * ATTENTION_SPLIT_MAX_SLICES * config.head_dim * 4;
        let split_meta_bytes = config.num_attention_heads * ATTENTION_SPLIT_MAX_SLICES * 2 * 4;

        let (moe_ws, moe_tensor_scratch) = if config.moe_layer_count() > 0 {
            let ws = MoeGroupedWorkspace::allocate(
                device,
                max_tokens,
                config.n_routed_experts,
                config.num_experts_per_tok,
                h,
                config.moe_intermediate_size,
            )?;
            let tensor_scratch = if device.supports_moe_tensor_gemm() {
                MoeTensorPrefillScratch::allocate_with_inter(
                    device,
                    max_tokens,
                    config.num_experts_per_tok,
                    h,
                    config.moe_intermediate_size,
                )
                .ok()
            } else {
                None
            };
            (Some(RefCell::new(ws)), tensor_scratch)
        } else {
            (None, None)
        };

        Ok(Self {
            max_tokens,
            max_lanes,
            page_table_stride,
            token_ids: [
                device.buffer(max_tokens * 4)?,
                device.buffer(max_tokens * 4)?,
            ],
            hidden: device.buffer(max_tokens * h * 4)?,
            norm_buf: device.buffer(max_tokens * h * 4)?,
            qkv_out: device.buffer(qkv_out_bytes)?,
            q_proj_out: device.buffer(max_tokens * q_out * 4)?,
            q_buf: device.buffer(max_tokens * attn_dim * 4)?,
            gate_buf: device.buffer(max_tokens * attn_dim * 4)?,
            k_buf: device.buffer(max_tokens * kv_dim * 4)?,
            v_buf: device.buffer(max_tokens * kv_dim * 4)?,
            attn_out: device.buffer(max_tokens * attn_dim * 4)?,
            o_out: device.buffer(max_tokens * h * 4)?,
            mlp_gate_up: device.buffer(mlp_gate_up_bytes)?,
            mlp_gate: device.buffer(max_tokens * max_inter * 4)?,
            mlp_up: device.buffer(max_tokens * max_inter * 4)?,
            mlp_act: device.buffer(max_tokens * max_inter * 4)?,
            mlp_act_half: device.buffer(max_tokens * max_inter * 2)?,
            mlp_act_scales: device.buffer(mlp_act_scales_len)?,
            mlp_out: device.buffer(max_tokens * h * 4)?,
            shared_out: device.buffer(max_tokens * h * 4)?,
            router_logits: device.buffer(max_tokens * config.n_routed_experts.max(1) * 4)?,
            logits_out: device.buffer(max_tokens * config.vocab_size * 4)?,
            page_table: [
                device.buffer(max_lanes * page_table_stride * 4)?,
                device.buffer(max_lanes * page_table_stride * 4)?,
            ],
            batch_lanes: [
                device.buffer(max_lanes * PagedBatchLaneDesc::BYTES)?,
                device.buffer(max_lanes * PagedBatchLaneDesc::BYTES)?,
            ],
            split_partial: device.buffer(split_partial_bytes.max(64))?,
            split_meta: device.buffer(split_meta_bytes.max(64))?,
            linear_act_scratch: device.buffer(linear_act_bytes.max(64))?,
            linear_row_sums: device.buffer(linear_row_sums_bytes)?,
            linear_w4a8_codes: device.buffer(w4a8_codes_len)?,
            linear_w4a8_scales: device.buffer(w4a8_scales_len)?,
            moe_ws,
            moe_tensor_scratch,
        })
    }

    fn ensure_split_scratch(
        &mut self,
        device: &Device,
        partial_bytes: usize,
        meta_bytes: usize,
    ) -> Result<(), GpuError> {
        if partial_bytes > self.split_partial.len() {
            self.split_partial = device.buffer(partial_bytes)?;
        }
        if meta_bytes > self.split_meta.len() {
            self.split_meta = device.buffer(meta_bytes)?;
        }
        Ok(())
    }

    fn linear_scratch(&self, activation_format: ActivationFormat) -> LinearScratch<'_> {
        match activation_format {
            ActivationFormat::Fp32 => LinearScratch::new(),
            ActivationFormat::Bf16 => LinearScratch::new()
                .with_activation(Some(&self.linear_act_scratch))
                .with_skinny_row_sums(Some(&self.linear_row_sums)),
            ActivationFormat::Auto | ActivationFormat::Int8 => LinearScratch::new()
                .with_activation(Some(&self.linear_act_scratch))
                .with_skinny_row_sums(Some(&self.linear_row_sums))
                .with_w4a8_codes(Some(&self.linear_w4a8_codes))
                .with_mxu_or_w4a8_scales(Some(&self.linear_w4a8_scales)),
        }
    }

    fn resident_bytes(&self) -> usize {
        self.token_ids[0].len()
            + self.token_ids[1].len()
            + self.hidden.len()
            + self.norm_buf.len()
            + self.qkv_out.len()
            + self.q_proj_out.len()
            + self.q_buf.len()
            + self.gate_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.attn_out.len()
            + self.o_out.len()
            + self.mlp_gate_up.len()
            + self.mlp_gate.len()
            + self.mlp_up.len()
            + self.mlp_act.len()
            + self.mlp_act_half.len()
            + self.mlp_act_scales.len()
            + self.mlp_out.len()
            + self.shared_out.len()
            + self.router_logits.len()
            + self.logits_out.len()
            + self.page_table[0].len()
            + self.page_table[1].len()
            + self.batch_lanes[0].len()
            + self.batch_lanes[1].len()
            + self.split_partial.len()
            + self.split_meta.len()
            + self.linear_act_scratch.len()
            + self.linear_row_sums.len()
            + self.linear_w4a8_codes.len()
            + self.linear_w4a8_scales.len()
    }
}

struct PendingPrefetch {
    pool_index: usize,
    loads: Vec<(u32, u32)>,
    submission: IoSubmission,
}

/// Ensures an in-flight `MTLIOCommandQueue` submission is waited to completion
/// even if an intermediate GPU encoding step returns `Err` or unwinds.
struct InFlightIoGuard {
    submission: Option<IoSubmission>,
}

impl InFlightIoGuard {
    fn new(submission: IoSubmission) -> Self {
        Self {
            submission: Some(submission),
        }
    }

    fn wait(mut self) -> Result<(), IoError> {
        match self.submission.take() {
            Some(sub) => sub.wait_until_completed(),
            None => Ok(()),
        }
    }
}

impl Drop for InFlightIoGuard {
    fn drop(&mut self) {
        if let Some(sub) = self.submission.take() {
            let _ = sub.wait_until_completed();
        }
    }
}

struct MiniCpm5MoeStreamState {
    disk_index: Vec<MiniCpm5LayerExpertDiskIndex>,
    model_layer_to_pool: Vec<Option<usize>>,
    transport: AnyIoTransport,
    is_pread: bool,
    meta_files: Vec<std::fs::File>,
    pool: MoeSlotPool,
    caches: Vec<MoeLayerCache>,
    promoted_resident: Vec<bool>,
    stream_ws: MoeStreamWorkspace,
    topk_scratch: Vec<u32>,
    topk_weights_scratch: Vec<f32>,
    lookahead_topk_scratch: Vec<u32>,
    pending_prefetch: Option<PendingPrefetch>,
    lookahead_enabled: bool,
    gpu_wave_ewma_secs: f64,
    poisoned: bool,
    #[cfg(test)]
    fault_next_io: bool,
    #[cfg(test)]
    fault_next_lookahead_io: bool,
    #[cfg(test)]
    lookahead_enabled_override: Option<bool>,
    #[cfg(test)]
    lookahead_submissions: usize,
    #[cfg(test)]
    lookahead_rollbacks: usize,
    #[cfg(test)]
    last_wave_count: usize,
    #[cfg(test)]
    preplanned_shared_r1_hits: usize,
}

impl MiniCpm5MoeStreamState {
    fn is_all_promoted(&self) -> bool {
        self.promoted_resident.iter().all(|&p| p)
    }

    fn advance_all_completed_epochs(&mut self) {
        let completed = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(completed);
        }
    }

    fn lookahead_enabled(&self) -> bool {
        #[cfg(test)]
        if let Some(ov) = self.lookahead_enabled_override {
            return ov;
        }
        self.lookahead_enabled
    }

    fn record_gpu_wave_time(&mut self, elapsed_secs: f64) {
        if !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
            return;
        }
        self.gpu_wave_ewma_secs = if self.gpu_wave_ewma_secs > 0.0 {
            0.7 * self.gpu_wave_ewma_secs + 0.3 * elapsed_secs
        } else {
            elapsed_secs
        };
    }

    fn drain_pending_prefetch(&mut self, device: &Device) -> Result<(), MiniCpm5ModelError> {
        let Some(pf) = self.pending_prefetch.take() else {
            return Ok(());
        };
        if let Err(err) = pf.submission.wait_until_completed() {
            self.caches[pf.pool_index].rollback_unverified_pairs(&pf.loads);
            #[cfg(test)]
            {
                self.lookahead_rollbacks += 1;
            }
            return Err(MiniCpm5ModelError::Io(err.to_string()));
        }
        if let Err(err) = normalize_affine_meta_for_loads(
            &self.disk_index[pf.pool_index],
            self.pool.layer(pf.pool_index).expect("valid pool_index"),
            &self.meta_files,
            &pf.loads,
        ) {
            self.caches[pf.pool_index].rollback_unverified_pairs(&pf.loads);
            #[cfg(test)]
            {
                self.lookahead_rollbacks += 1;
            }
            return Err(err);
        }
        self.verify_and_promote_layer(device, pf.pool_index);
        Ok(())
    }

    fn cleanup_on_error(&mut self, device: &Device) {
        let drain_ok = device
            .encode_plain()
            .and_then(|enc| enc.flush_and_wait())
            .is_ok();
        if let Some(pf) = self.pending_prefetch.take() {
            let dma_ok = pf.submission.wait_until_completed().is_ok();
            let norm_ok = drain_ok
                && dma_ok
                && normalize_affine_meta_for_loads(
                    &self.disk_index[pf.pool_index],
                    self.pool.layer(pf.pool_index).expect("valid pool_index"),
                    &self.meta_files,
                    &pf.loads,
                )
                .is_ok();
            if !norm_ok {
                self.caches[pf.pool_index].rollback_unverified_pairs(&pf.loads);
            }
        }
        self.advance_all_completed_epochs();
        for cache in &mut self.caches {
            cache.release_all_pins();
        }
        if !drain_ok {
            self.poisoned = true;
        }
    }

    fn verify_and_promote_layer(&mut self, device: &Device, pool_index: usize) {
        if self.promoted_resident[pool_index] {
            return;
        }
        if !self.caches[pool_index].is_identity_mode()
            || !self.caches[pool_index].is_fully_resident()
        {
            return;
        }
        if let Some(layer_pool) = self.pool.layer(pool_index) {
            layer_pool.include_in_residency(device);
            self.promoted_resident[pool_index] = true;
        }
    }
}

/// RAII cleanup guard ensuring mid-forward errors or panics drain GPU work,
/// await/roll back any in-flight `L -> L+1` prefetch, and release all pins.
struct StreamForwardGuard<'a> {
    stream: Option<&'a RefCell<MiniCpm5MoeStreamState>>,
    device: &'a Device,
    armed: bool,
}

impl<'a> StreamForwardGuard<'a> {
    fn new(stream: Option<&'a RefCell<MiniCpm5MoeStreamState>>, device: &'a Device) -> Self {
        Self {
            stream,
            device,
            armed: stream.is_some(),
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamForwardGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(stream_ref) = self.stream {
            match stream_ref.try_borrow_mut() {
                Ok(mut st) => st.cleanup_on_error(self.device),
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "StreamForwardGuard cleanup skipped due to active stream borrow: {err}"
                    );
                }
            }
        }
    }
}

fn open_nocache_meta_files(
    shard_paths: &[std::path::PathBuf],
) -> Result<Vec<std::fs::File>, IoError> {
    let mut files = Vec::with_capacity(shard_paths.len());
    for path in shard_paths {
        let file = std::fs::File::open(path).map_err(|err| IoError::FileOpen {
            path: path.clone(),
            reason: err.to_string(),
        })?;
        configure_cold_file_nocache(&file);
        files.push(file);
    }
    Ok(files)
}

fn read_span_exact_at(
    meta_files: &[std::fs::File],
    span: DiskSpan,
) -> Result<Vec<u8>, MiniCpm5ModelError> {
    let Some(file) = meta_files.get(span.shard_index) else {
        return Err(MiniCpm5ModelError::Io(format!(
            "metadata shard index {} out of bounds",
            span.shard_index
        )));
    };
    let mut buf = vec![0u8; span.byte_len];
    #[cfg(unix)]
    file.read_exact_at(&mut buf, span.file_offset)
        .map_err(|e| MiniCpm5ModelError::Io(format!("pread metadata failed: {e}")))?;
    #[cfg(not(unix))]
    {
        let _ = file;
        return Err(MiniCpm5ModelError::Io(
            "metadata pread requires unix".into(),
        ));
    }
    Ok(buf)
}

fn push_proj_dma_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    proj: &ExpertProjDiskIndex,
    eid: usize,
    target: MoeSlotWriteTarget<'a>,
) {
    let skip_meta_dma = proj.needs_cpu_meta_norm();
    match (proj, target) {
        (
            ExpertProjDiskIndex::Affine {
                packed,
                scales,
                biases,
                ..
            },
            MoeSlotWriteTarget::Affine {
                packed: dst_p,
                packed_offset,
                scales: dst_s,
                scales_offset,
                biases: dst_b,
                biases_offset,
                ..
            },
        ) => {
            ops.push(IoBatchOp {
                span: packed[eid].to_read_span(packed_offset),
                dst: dst_p,
            });
            if !skip_meta_dma {
                ops.push(IoBatchOp {
                    span: scales[eid].to_read_span(scales_offset),
                    dst: dst_s,
                });
                ops.push(IoBatchOp {
                    span: biases[eid].to_read_span(biases_offset),
                    dst: dst_b,
                });
            }
        }
        (
            ExpertProjDiskIndex::Bf16 { weight } | ExpertProjDiskIndex::F32 { weight },
            MoeSlotWriteTarget::Dense {
                weight: dst_w,
                weight_offset,
                ..
            },
        ) => {
            ops.push(IoBatchOp {
                span: weight[eid].to_read_span(weight_offset),
                dst: dst_w,
            });
        }
        _ => unreachable!("disk index precision matches pool slot target"),
    }
}

fn build_loads_dma_ops<'a>(
    idx: &MiniCpm5LayerExpertDiskIndex,
    layer_pool: &'a MoeLayerSlotPool,
    loads: &[(u32, u32)],
) -> Result<Vec<IoBatchOp<'a>>, MiniCpm5ModelError> {
    let mut ops = Vec::with_capacity(loads.len() * 9);
    for &(eid_u32, slot_u32) in loads {
        let eid = eid_u32 as usize;
        let slot = slot_u32 as usize;
        push_proj_dma_ops(
            &mut ops,
            &idx.gate,
            eid,
            layer_pool.w13_gate_slot_target(slot)?,
        );
        push_proj_dma_ops(&mut ops, &idx.up, eid, layer_pool.w13_up_slot_target(slot)?);
        push_proj_dma_ops(&mut ops, &idx.down, eid, layer_pool.w2_slot_target(slot)?);
    }
    Ok(ops)
}

fn normalize_proj_meta(
    proj: &ExpertProjDiskIndex,
    eid: usize,
    target: MoeSlotWriteTarget<'_>,
    meta_files: &[std::fs::File],
) -> Result<(), MiniCpm5ModelError> {
    if !proj.needs_cpu_meta_norm() {
        return Ok(());
    }
    match (proj, target) {
        (
            ExpertProjDiskIndex::Affine {
                group_size,
                scales_dtype,
                biases_dtype,
                scales,
                biases,
                ..
            },
            MoeSlotWriteTarget::Affine {
                scales: dst_s,
                scales_offset,
                scales_bytes,
                biases: dst_b,
                biases_offset,
                biases_bytes,
                ..
            },
        ) => {
            let raw_s = read_span_exact_at(meta_files, scales[eid])?;
            let exp_s = expand_affine_meta_to_g64_bf16(&raw_s, *scales_dtype, *group_size);
            if exp_s.len() != scales_bytes {
                return Err(MiniCpm5ModelError::Io(format!(
                    "expanded scales length {} != slot capacity {scales_bytes}",
                    exp_s.len()
                )));
            }
            let mut dst_s = dst_s.clone();
            dst_s.write_range(scales_offset, &exp_s)?;

            let raw_b = read_span_exact_at(meta_files, biases[eid])?;
            let exp_b = expand_affine_meta_to_g64_bf16(&raw_b, *biases_dtype, *group_size);
            if exp_b.len() != biases_bytes {
                return Err(MiniCpm5ModelError::Io(format!(
                    "expanded biases length {} != slot capacity {biases_bytes}",
                    exp_b.len()
                )));
            }
            let mut dst_b = dst_b.clone();
            dst_b.write_range(biases_offset, &exp_b)?;
            Ok(())
        }
        _ => Ok(()),
    }
}

fn normalize_affine_meta_for_loads(
    idx: &MiniCpm5LayerExpertDiskIndex,
    layer_pool: &MoeLayerSlotPool,
    meta_files: &[std::fs::File],
    loads: &[(u32, u32)],
) -> Result<(), MiniCpm5ModelError> {
    if !idx.needs_cpu_meta_norm() || loads.is_empty() {
        return Ok(());
    }
    for &(eid_u32, slot_u32) in loads {
        let eid = eid_u32 as usize;
        let slot = slot_u32 as usize;
        normalize_proj_meta(
            &idx.gate,
            eid,
            layer_pool.w13_gate_slot_target(slot)?,
            meta_files,
        )?;
        normalize_proj_meta(
            &idx.up,
            eid,
            layer_pool.w13_up_slot_target(slot)?,
            meta_files,
        )?;
        normalize_proj_meta(&idx.down, eid, layer_pool.w2_slot_target(slot)?, meta_files)?;
    }
    Ok(())
}

fn load_and_normalize_wave_sync(
    st: &mut MiniCpm5MoeStreamState,
    pool_index: usize,
    loads: &[(u32, u32)],
    requires_fence_before_load: bool,
    wait_epoch: u64,
) -> Result<(), MiniCpm5ModelError> {
    if loads.is_empty() {
        return Ok(());
    }
    let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
    let ops = build_loads_dma_ops(&st.disk_index[pool_index], layer_pool, loads)?;
    if !ops.is_empty() {
        let wait_fence: Option<IoWaitFence<'_>> = if requires_fence_before_load {
            st.pool.fence().io_wait_fence(wait_epoch)
        } else {
            None
        };
        st.transport.load_batch_sync(&ops, wait_fence)?;
    }
    normalize_affine_meta_for_loads(
        &st.disk_index[pool_index],
        layer_pool,
        &st.meta_files,
        loads,
    )
}

/// GPU-resident or NVMe-streamed `minicpm5_moe` inference model.
pub struct MiniCpm5Model {
    device: Device,
    config: MiniCpm5Config,
    weights: MappedMiniCpm5Weights,
    kv_pool: Arc<KvPagePool>,
    kv_layout: KvPoolLayout,
    ws: MiniCpm5Workspace,
    residency_plan: Option<UmaResidencyPlan>,
    moe_stream: Option<RefCell<MiniCpm5MoeStreamState>>,
    max_context_tokens: usize,
    max_lanes: usize,
    activation_format: ActivationFormat,
    weight_format_label: String,
    non_expert_weight_bytes: u64,
    total_weight_bytes: u64,
    header_digest: [u8; 32],
}

fn format_weight_label(config: &MiniCpm5Config) -> String {
    match &config.quantization {
        Some(q) => {
            if q.group_size == 128 {
                format!("q{}g128->g64", q.bits)
            } else if q.overrides.values().any(|ov| {
                matches!(
                    ov,
                    crate::config::MiniCpm5ModuleQuantization::Affine { bits, .. }
                        if *bits != q.bits
                )
            }) {
                format!("q{}g{}-dynamic", q.bits, q.group_size)
            } else {
                format!("q{}g{}", q.bits, q.group_size)
            }
        }
        None => "bf16".to_string(),
    }
}

impl MiniCpm5Model {
    /// Open a `minicpm5_moe` checkpoint directory and map weights onto Metal GPU
    /// using default Context-First Default-Lazy expert residency (`Auto`).
    pub fn open(dir: &Path, options: MiniCpm5OpenOptions) -> Result<Self, MiniCpm5ModelError> {
        Self::open_with_extra_kernels(dir, options, &[])
    }

    /// Open a `minicpm5_moe` checkpoint directory onto Metal GPU, also compiling
    /// `extra_kernels` (e.g. GPU sampling kernels) into the device pipeline table.
    pub fn open_with_extra_kernels(
        dir: &Path,
        options: MiniCpm5OpenOptions,
        extra_kernels: &[&'static str],
    ) -> Result<Self, MiniCpm5ModelError> {
        Self::open_with_residency(
            dir,
            options,
            MiniCpm5ResidencyOptions::default(),
            extra_kernels,
        )
    }

    /// Open a `minicpm5_moe` checkpoint directory onto Metal GPU with explicit
    /// [`MiniCpm5ResidencyOptions`] and `extra_kernels`.
    pub fn open_with_residency(
        dir: &Path,
        options: MiniCpm5OpenOptions,
        residency: MiniCpm5ResidencyOptions,
        extra_kernels: &[&'static str],
    ) -> Result<Self, MiniCpm5ModelError> {
        if options.kv.format == KvFormat::HqK4V3 {
            return Err(MiniCpm5ModelError::InvalidInput(
                "minicpm5 does not support KvFormat::HqK4V3; use bf16, int8, or fp32".into(),
            ));
        }
        let config = MiniCpm5Config::load(dir)?;
        let weights = MiniCpm5Weights::open(dir, config)?;
        Self::from_weights_with_residency(&weights, options, residency, extra_kernels)
    }

    /// Build a GPU model from already-validated [`MiniCpm5Weights`].
    pub fn from_weights(
        weights: &MiniCpm5Weights,
        options: MiniCpm5OpenOptions,
    ) -> Result<Self, MiniCpm5ModelError> {
        Self::from_weights_with_extra_kernels(weights, options, &[])
    }

    /// Build a GPU model from already-validated [`MiniCpm5Weights`], precompiling
    /// `extra_kernels` onto the Metal device.
    pub fn from_weights_with_extra_kernels(
        weights: &MiniCpm5Weights,
        options: MiniCpm5OpenOptions,
        extra_kernels: &[&'static str],
    ) -> Result<Self, MiniCpm5ModelError> {
        Self::from_weights_with_residency(
            weights,
            options,
            MiniCpm5ResidencyOptions::default(),
            extra_kernels,
        )
    }

    /// Build a GPU model from already-validated [`MiniCpm5Weights`] with explicit
    /// [`MiniCpm5ResidencyOptions`] and `extra_kernels`.
    pub fn from_weights_with_residency(
        weights: &MiniCpm5Weights,
        options: MiniCpm5OpenOptions,
        residency: MiniCpm5ResidencyOptions,
        extra_kernels: &[&'static str],
    ) -> Result<Self, MiniCpm5ModelError> {
        Self::from_weights_inner(weights, options, residency, extra_kernels, false)
    }

    #[cfg(test)]
    pub(crate) fn from_weights_with_residency_pread(
        weights: &MiniCpm5Weights,
        options: MiniCpm5OpenOptions,
        residency: MiniCpm5ResidencyOptions,
    ) -> Result<Self, MiniCpm5ModelError> {
        Self::from_weights_inner(weights, options, residency, &[], true)
    }

    fn from_weights_inner(
        weights: &MiniCpm5Weights,
        options: MiniCpm5OpenOptions,
        residency: MiniCpm5ResidencyOptions,
        extra_kernels: &[&'static str],
        force_pread: bool,
    ) -> Result<Self, MiniCpm5ModelError> {
        if options.kv.format == KvFormat::HqK4V3 {
            return Err(MiniCpm5ModelError::InvalidInput(
                "minicpm5 does not support KvFormat::HqK4V3; use bf16, int8, or fp32".into(),
            ));
        }
        if weights.config.topk_group < weights.config.n_group {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "GPU MoE router currently supports ungrouped routing (topk_group == n_group); got topk_group={}, n_group={}",
                weights.config.topk_group, weights.config.n_group
            )));
        }
        let max_context_tokens = options.max_context_tokens.max(1);
        let max_lanes = options.max_lanes.max(1);
        let max_batch_tokens = options.max_batch_tokens.max(max_lanes);
        let mut kernels = required_minicpm5_kernels();
        if !extra_kernels.is_empty() {
            kernels.extend_from_slice(extra_kernels);
            kernels.sort_unstable();
            kernels.dedup();
        }
        let device = Device::open(&kernels)?;

        let kv_layout = KvPoolLayout::new(
            options.kv.format,
            weights.config.num_hidden_layers,
            options.kv.page_size,
            weights.config.num_key_value_heads,
            weights.config.head_dim,
        )?;
        let base_pages = max_context_tokens.div_ceil(options.kv.page_size).max(4);
        let default_pages = base_pages.saturating_mul(max_lanes);
        let capacity_pages = options
            .kv
            .capacity_pages
            .unwrap_or(default_pages)
            .max(base_pages);
        let kv_pool = KvPagePool::new(&device, kv_layout, capacity_pages)?;

        let ws = MiniCpm5Workspace::allocate(
            &device,
            &weights.config,
            max_batch_tokens,
            max_lanes,
            max_context_tokens,
            options.kv.page_size,
        )?;

        let disk_index = weights.build_expert_disk_index()?;
        let residency_plan = if disk_index.is_empty() {
            None
        } else {
            let layer_specs: Vec<LayerExpertSpec> = disk_index
                .iter()
                .map(|idx| LayerExpertSpec {
                    num_experts: idx.num_experts,
                    top_k: idx.top_k,
                    bytes_per_expert: idx.bytes_per_expert,
                    visit_weight: 1,
                })
                .collect();
            let recommended_max_working_set_bytes = device.recommended_max_working_set_bytes();
            let total_uma_bytes =
                metal::os::total_memory_bytes().unwrap_or(recommended_max_working_set_bytes);
            let fixed_non_expert_bytes = (weights.non_expert_weight_bytes as usize)
                .saturating_add(kv_pool.buffer().len())
                .saturating_add(ws.resident_bytes());
            let mut inputs = ContextFirstResidencyInputs::new(
                recommended_max_working_set_bytes,
                total_uma_bytes,
                fixed_non_expert_bytes,
                0, // Native split-w13 pool requires zero interleave staging.
                layer_specs,
                residency.expert_residency,
            )
            .with_auto_expert_pool_cap_bytes(residency.auto_expert_pool_cap_bytes)
            .with_co_resident_models(residency.co_resident_models)
            .with_burst_step_width(residency.burst_step_width)
            .with_hotset_profile(residency.hotset_profile.as_ref());
            // Keep explicit CappedBytes/Auto plans deterministic on synthetic tests
            // where host total_uma_bytes is always huge.
            if inputs.burst_step_width == 0 {
                inputs.burst_step_width = 1;
            }
            Some(plan_moe_residency_context_first(&inputs)?)
        };

        let is_streamed = residency_plan
            .as_ref()
            .is_some_and(UmaResidencyPlan::is_streamed);
        let mapped = if is_streamed {
            weights.upload_trunk_to_gpu(&device)?
        } else {
            weights.upload_to_gpu(&device)?
        };

        let moe_stream = if is_streamed {
            let plan = residency_plan.as_ref().expect("streamed plan exists");
            let transport = if force_pread {
                AnyIoTransport::Pread(PreadTransport::open(weights.shard_paths())?)
            } else {
                AnyIoTransport::open_auto(&device, weights.shard_paths())?
            };
            let is_pread = matches!(transport, AnyIoTransport::Pread(_));
            let needs_meta_files = disk_index
                .iter()
                .any(MiniCpm5LayerExpertDiskIndex::needs_cpu_meta_norm);
            let meta_files = if needs_meta_files {
                open_nocache_meta_files(weights.shard_paths())?
            } else {
                Vec::new()
            };

            let mut model_layer_to_pool = vec![None; weights.config.num_hidden_layers];
            let mut layer_pools = Vec::with_capacity(disk_index.len());
            let mut caches = Vec::with_capacity(disk_index.len());
            for (pool_idx, idx) in disk_index.iter().enumerate() {
                model_layer_to_pool[idx.model_layer] = Some(pool_idx);
                let slots = plan.layer_slots[pool_idx];
                layer_pools.push(MoeLayerSlotPool::allocate_split(
                    &device,
                    slots,
                    idx.precision,
                )?);
                caches.push(MoeLayerCache::new(idx.num_experts, slots)?);
            }
            let pool = MoeSlotPool::new(&device, layer_pools, None)?;
            let stream_ws = MoeStreamWorkspace::allocate(
                &device,
                max_batch_tokens,
                weights.config.num_experts_per_tok,
                weights.config.hidden_size,
            )?;
            let max_assign = max_batch_tokens.saturating_mul(weights.config.num_experts_per_tok);
            let num_moe_layers = disk_index.len();
            Some(RefCell::new(MiniCpm5MoeStreamState {
                disk_index,
                model_layer_to_pool,
                transport,
                is_pread,
                meta_files,
                pool,
                caches,
                promoted_resident: vec![false; num_moe_layers],
                stream_ws,
                topk_scratch: Vec::with_capacity(max_assign),
                topk_weights_scratch: Vec::with_capacity(max_assign),
                lookahead_topk_scratch: Vec::with_capacity(max_assign),
                pending_prefetch: None,
                lookahead_enabled: std::env::var(MOE_PREFILL_LOOKAHEAD_ENV)
                    .ok()
                    .is_some_and(|v| {
                        let trimmed = v.trim();
                        trimmed == "1"
                            || trimmed.eq_ignore_ascii_case("true")
                            || trimmed.eq_ignore_ascii_case("on")
                    }),
                gpu_wave_ewma_secs: 0.0,
                poisoned: false,
                #[cfg(test)]
                fault_next_io: false,
                #[cfg(test)]
                fault_next_lookahead_io: false,
                #[cfg(test)]
                lookahead_enabled_override: None,
                #[cfg(test)]
                lookahead_submissions: 0,
                #[cfg(test)]
                lookahead_rollbacks: 0,
                #[cfg(test)]
                last_wave_count: 0,
                #[cfg(test)]
                preplanned_shared_r1_hits: 0,
            }))
        } else {
            None
        };

        let weight_format_label = format_weight_label(&weights.config);

        Ok(Self {
            device,
            config: weights.config.clone(),
            weights: mapped,
            kv_pool,
            kv_layout,
            ws,
            residency_plan,
            moe_stream,
            max_context_tokens,
            max_lanes,
            activation_format: options.activation_format,
            weight_format_label,
            non_expert_weight_bytes: weights.non_expert_weight_bytes,
            total_weight_bytes: weights.total_weight_bytes(),
            header_digest: weights.header_digest(),
        })
    }

    /// Model configuration.
    pub const fn config(&self) -> &MiniCpm5Config {
        &self.config
    }

    /// Borrow the underlying Metal device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Resolved startup UMA residency plan for routed MoE experts, if any.
    pub fn residency_plan(&self) -> Option<&UmaResidencyPlan> {
        self.residency_plan.as_ref()
    }

    /// Whether every MoE layer is running on the zero-indirection full-resident
    /// path (`ForceResident` or verified in-place Identity-Slot promotion).
    pub fn is_fully_promoted_resident(&self) -> bool {
        match &self.moe_stream {
            None => true,
            Some(stream_ref) => stream_ref.borrow().is_all_promoted(),
        }
    }

    /// Live GPU weight footprint in bytes (non-expert weights + active streamed
    /// pool/staging/lookahead bytes, or full `total_weight_bytes()` when `ForceResident`).
    pub fn resident_weight_bytes(&self) -> u64 {
        match &self.moe_stream {
            None => self.total_weight_bytes,
            Some(stream_ref) => {
                let st = stream_ref.borrow();
                self.non_expert_weight_bytes
                    .saturating_add(st.pool.resident_bytes() as u64)
                    .saturating_add(st.stream_ws.resident_bytes() as u64)
            }
        }
    }

    /// Maximum routed tokens observed across streamed MoE layer caches (`0` when `FullResident`).
    pub fn expert_hotset_routed_tokens(&self) -> u64 {
        let Some(stream) = self.moe_stream.as_ref() else {
            return 0;
        };
        stream
            .borrow()
            .caches
            .iter()
            .map(MoeLayerCache::routed_tokens)
            .max()
            .unwrap_or(0)
    }

    /// Export a v2 [`ExpertHotsetProfile`] (including `sorted_mass`) from live
    /// streamed layer caches when at least `min_tokens` routed tokens have been
    /// observed. Returns `None` when not streamed, empty, or below `min_tokens`.
    pub fn export_expert_hotset(
        &self,
        weights_digest: &str,
        min_tokens: u64,
    ) -> Option<ExpertHotsetProfile> {
        if self.expert_hotset_routed_tokens() < min_tokens {
            return None;
        }
        let st = self.moe_stream.as_ref()?.borrow();
        if st.caches.is_empty() {
            return None;
        }
        let top_k_per_layer: Vec<usize> = st.disk_index.iter().map(|idx| idx.top_k).collect();
        Some(ExpertHotsetProfile::from_caches_with_top_k(
            weights_digest,
            &st.caches,
            &top_k_per_layer,
        ))
    }

    /// Prewarm free `Probation` slots in the streamed `MoeSlotPool` from a
    /// validated [`ExpertHotsetProfile`], sorting per-layer reads ascending by
    /// safetensors shard/file offset for sequential NVMe I/O.
    ///
    /// Returns the number of experts loaded across all layers (`Ok(0)` when not
    /// streamed). Rolls back any failing layer's cache state cleanly.
    pub fn prewarm_expert_hotset(
        &mut self,
        profile: &ExpertHotsetProfile,
    ) -> Result<usize, MiniCpm5ModelError> {
        let Some(stream_ref) = self.moe_stream.as_ref() else {
            return Ok(0);
        };
        let mut st = stream_ref.borrow_mut();
        if st.poisoned {
            return Err(MiniCpm5ModelError::Io(
                "cannot prewarm poisoned MoE stream state".into(),
            ));
        }
        if !(1..=EXPERT_HOTSET_VERSION).contains(&profile.version)
            || profile.num_layers != st.caches.len()
        {
            metal::log_warn!(
                metal::log::LogDomain::Metal,
                model = crate::MODEL_TYPE,
                "ignoring incompatible expert-hotset profile during prewarm (version={}, profile_layers={}, model_layers={})",
                profile.version,
                profile.num_layers,
                st.caches.len()
            );
            return Ok(0);
        }
        st.drain_pending_prefetch(&self.device)?;
        st.advance_all_completed_epochs();

        let mut total_prewarmed = 0usize;
        for layer_hotset in &profile.layers {
            let pool_idx = layer_hotset.layer;
            if pool_idx >= st.caches.len()
                || pool_idx >= st.disk_index.len()
                || st.promoted_resident[pool_idx]
            {
                continue;
            }
            let num_experts = st.caches[pool_idx].num_experts();
            let slot_count = st.caches[pool_idx].slot_count();
            let free_slots = slot_count.saturating_sub(st.caches[pool_idx].resident_count());
            if free_slots == 0 {
                continue;
            }
            let mut candidates: Vec<u32> = Vec::with_capacity(free_slots);
            for &eid in &layer_hotset.hot_experts {
                if (eid as usize) >= num_experts
                    || st.caches[pool_idx].slot_of(eid).is_some()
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

            let saved_cache = st.caches[pool_idx].clone();
            let mut claimed: Vec<(u32, u32)> = Vec::with_capacity(candidates.len());
            let mut seed_err: Option<blocks::moe_cache::MoeCacheError> = None;
            for &eid in candidates.iter().rev() {
                match st.caches[pool_idx].seed_probation(eid) {
                    Ok(Some(slot)) => claimed.push((eid, slot)),
                    Ok(None) => {
                        if st.caches[pool_idx].resident_count() >= slot_count {
                            break;
                        }
                    }
                    Err(err) => {
                        seed_err = Some(err);
                        break;
                    }
                }
            }
            if let Some(err) = seed_err {
                metal::log_warn!(
                    metal::log::LogDomain::Metal,
                    model = crate::MODEL_TYPE,
                    "expert-hotset seed failed on layer {pool_idx} ({err}); rolling back layer slots"
                );
                st.caches[pool_idx] = saved_cache;
                continue;
            }
            if claimed.is_empty() {
                continue;
            }
            let idx_ref = &st.disk_index[pool_idx];
            claimed.sort_unstable_by_key(|&(eid, _)| idx_ref.sort_key(eid as usize));

            let load_res: Result<(), MiniCpm5ModelError> = (|| {
                let layer_pool = st.pool.layer(pool_idx).expect("valid pool_idx");
                let ops = build_loads_dma_ops(&st.disk_index[pool_idx], layer_pool, &claimed)?;
                if !ops.is_empty() {
                    st.transport.load_batch_sync(&ops, None)?;
                }
                normalize_affine_meta_for_loads(
                    &st.disk_index[pool_idx],
                    layer_pool,
                    &st.meta_files,
                    &claimed,
                )?;
                Ok(())
            })();
            if let Err(err) = load_res {
                metal::log_warn!(
                    metal::log::LogDomain::Metal,
                    model = crate::MODEL_TYPE,
                    "expert-hotset prewarm failed on layer {pool_idx} ({err}); rolling back layer slots"
                );
                st.caches[pool_idx] = saved_cache;
                continue;
            }
            total_prewarmed += claimed.len();
            st.verify_and_promote_layer(&self.device, pool_idx);
        }
        Ok(total_prewarmed)
    }

    /// Total mapped weight bytes.
    pub const fn total_weight_bytes(&self) -> u64 {
        self.total_weight_bytes
    }

    /// Fast header SHA-256 digest for prefix-cache namespacing.
    pub const fn header_digest(&self) -> [u8; 32] {
        self.header_digest
    }

    /// Shared physical KV page pool.
    pub fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    /// KV pool layout.
    pub const fn kv_layout(&self) -> KvPoolLayout {
        self.kv_layout
    }

    /// Configured KV cache precision.
    pub const fn kv_format(&self) -> KvFormat {
        self.kv_layout.format
    }

    /// Configured intermediate activation precision for prefill/batched projections.
    pub const fn activation_format(&self) -> ActivationFormat {
        self.activation_format
    }

    /// Override the intermediate activation precision for subsequent forwards.
    pub fn set_activation_format(&mut self, format: ActivationFormat) {
        self.activation_format = format;
    }

    /// Canonical weight format label for startup logs (`"q4g64"`, `"q4g128->g64"`, etc.).
    pub fn weight_format_label(&self) -> &str {
        &self.weight_format_label
    }

    /// Maximum context tokens configured for this model.
    pub const fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    /// Maximum concurrent lanes supported by this model's workspace.
    pub const fn max_lanes(&self) -> usize {
        self.max_lanes
    }

    /// Maximum batch chunk size allocated in workspace scratch.
    pub const fn max_batch_tokens(&self) -> usize {
        self.ws.max_tokens
    }

    /// Name of the underlying Metal device.
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Create a fresh sequence session backed by this model's KV pool.
    pub fn new_session(&self) -> MiniCpm5Session {
        MiniCpm5Session::new(self.kv_layout.page_size, self.max_context_tokens)
    }

    /// Run a single-sequence forward pass over `tokens` (automatically chunking if
    /// `tokens.len() > max_batch_tokens`), updating `session`'s paged KV cache and
    /// returning logits in FP32.
    ///
    /// - `MiniCpm5LogitMode::LastRow` returns `[vocab_size]`.
    /// - `MiniCpm5LogitMode::AllRows` returns `[tokens.len() * vocab_size]`.
    pub fn forward(
        &mut self,
        session: &mut MiniCpm5Session,
        tokens: &[u32],
        logit_mode: MiniCpm5LogitMode,
    ) -> Result<Vec<f32>, MiniCpm5ModelError> {
        if tokens.is_empty() {
            return Err(MiniCpm5ModelError::InvalidInput(
                "forward requires at least 1 token".into(),
            ));
        }
        for &tok in tokens {
            if (tok as usize) >= self.config.vocab_size {
                return Err(MiniCpm5ModelError::InvalidInput(format!(
                    "token ID {tok} out of range for vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }

        let chunk_cap = self.ws.max_tokens;
        let mut all_logits = if logit_mode == MiniCpm5LogitMode::AllRows {
            Vec::with_capacity(tokens.len() * self.config.vocab_size)
        } else {
            Vec::new()
        };

        let mut start = 0usize;
        while start < tokens.len() {
            let end = (start + chunk_cap).min(tokens.len());
            let is_last_chunk = end == tokens.len();
            let chunk = &tokens[start..end];
            let chunk_mode = match logit_mode {
                MiniCpm5LogitMode::AllRows => Some(MiniCpm5LogitMode::AllRows),
                MiniCpm5LogitMode::LastRow if is_last_chunk => Some(MiniCpm5LogitMode::LastRow),
                MiniCpm5LogitMode::LastRow => None,
            };
            let phase = if chunk.len() == 1 {
                StepPhase::DecodeOrVerify
            } else if is_last_chunk {
                StepPhase::FinalPrefillChunk
            } else {
                StepPhase::IntermediatePrefillScan
            };
            let chunk_logits = self.forward_chunk_with_phase(session, chunk, chunk_mode, phase)?;
            if logit_mode == MiniCpm5LogitMode::AllRows {
                all_logits.extend_from_slice(&chunk_logits);
            } else if is_last_chunk {
                return Ok(chunk_logits);
            }
            start = end;
        }
        Ok(all_logits)
    }

    /// Execute one batched decode step (`1` token per active lane, `1..=self.max_lanes()` lanes),
    /// sharing all linear projections, Layer 0 dense SwiGLU, Layers 1..27 grouped MoE GEMV,
    /// shared expert SwiGLU, fused QKV RoPE/KV write, and `lm_head` across concurrent lanes.
    ///
    /// Returns flat `[lanes.len() * vocab_size]` FP32 logits in lane order.
    pub fn forward_decode_batch(
        &mut self,
        lanes: &mut [(&mut MiniCpm5Session, u32)],
    ) -> Result<Vec<f32>, MiniCpm5ModelError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 {
            return Err(MiniCpm5ModelError::InvalidInput(
                "forward_decode_batch requires at least 1 lane".into(),
            ));
        }
        if num_lanes > self.max_lanes {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "forward_decode_batch got {num_lanes} lanes, exceeding max_lanes {}",
                self.max_lanes
            )));
        }
        if num_lanes == 1 {
            let (ref mut sess, tok) = lanes[0];
            return self.forward(sess, &[tok], MiniCpm5LogitMode::LastRow);
        }

        let single_tokens: Vec<[u32; 1]> = lanes.iter().map(|(_, tok)| [*tok]).collect();
        let mut specs: Vec<(&mut MiniCpm5Session, &[u32], bool)> = lanes
            .iter_mut()
            .zip(single_tokens.iter())
            .map(|((sess, _), tok_arr)| (&mut **sess, tok_arr.as_slice(), true))
            .collect();
        let per_lane = self.forward_lanes_inner(&mut specs)?;
        let mut flat = Vec::with_capacity(num_lanes * self.config.vocab_size);
        for v in per_lane.into_iter().flatten() {
            flat.extend_from_slice(&v);
        }
        Ok(flat)
    }

    /// Execute a multi-lane batched prefill / mixed-length forward pass across `1..=self.max_lanes()`
    /// concurrent sessions whose combined token count is `<= self.max_batch_tokens()`.
    ///
    /// Each entry is `(session, tokens, need_last_row_logits)`. Returns one `Option<Vec<f32>>`
    /// (`[vocab_size]`) per lane in submission order (`None` for state-only lanes).
    pub fn forward_prefill_batch(
        &mut self,
        lanes: &mut [(&mut MiniCpm5Session, &[u32], bool)],
    ) -> Result<Vec<Option<Vec<f32>>>, MiniCpm5ModelError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 {
            return Err(MiniCpm5ModelError::InvalidInput(
                "forward_prefill_batch requires at least 1 lane".into(),
            ));
        }
        if num_lanes > self.max_lanes {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "forward_prefill_batch got {num_lanes} lanes, exceeding max_lanes {}",
                self.max_lanes
            )));
        }
        if num_lanes == 1 {
            let (ref mut sess, toks, need_logits) = lanes[0];
            let mode = if need_logits {
                Some(MiniCpm5LogitMode::LastRow)
            } else {
                None
            };
            let phase = if toks.len() == 1 {
                StepPhase::DecodeOrVerify
            } else {
                StepPhase::FinalPrefillChunk
            };
            let logits = self.forward_chunk_with_phase(sess, toks, mode, phase)?;
            return Ok(vec![need_logits.then_some(logits)]);
        }
        self.forward_lanes_inner(lanes)
    }

    fn ensure_attention_scratch_for_shapes(
        &mut self,
        shapes: &[AttentionShape],
    ) -> Result<(), MiniCpm5ModelError> {
        let mut need_partial = 0usize;
        let mut need_meta = 0usize;
        let can_batch_decode_split = shapes.len() >= 2
            && self.activation_format != ActivationFormat::Fp32
            && self.device.supports_w4a8_mxu()
            && shapes.iter().all(|&s| {
                s.tokens == 1 && uses_attention_decode_tensor_paged_split(self.kv_layout, s)
            });
        if can_batch_decode_split {
            let mut sum_partial = 0usize;
            let mut sum_meta = 0usize;
            for &shape in shapes {
                let plan = tensor_split_decode_attn_plan(self.kv_layout, shape)?;
                sum_partial += (plan.partial_bytes + 15) & !15;
                sum_meta += (plan.meta_bytes + 15) & !15;
            }
            need_partial = need_partial.max(sum_partial);
            need_meta = need_meta.max(sum_meta);
        } else {
            for &shape in shapes {
                let total_kv = shape.offset + shape.tokens;
                if shape.tokens >= 2
                    && self.activation_format != ActivationFormat::Fp32
                    && self.device.supports_w4a8_mxu()
                    && uses_attention_prefill_tensor_paged_split(self.kv_layout, shape)
                {
                    let plan = tensor_split_attn_plan(self.kv_layout, shape)?;
                    need_partial = need_partial.max(plan.partial_bytes);
                    need_meta = need_meta.max(plan.meta_bytes);
                } else if shape.tokens == 1
                    && self.activation_format != ActivationFormat::Fp32
                    && self.device.supports_w4a8_mxu()
                    && uses_attention_decode_tensor_paged_split(self.kv_layout, shape)
                {
                    let plan = tensor_split_decode_attn_plan(self.kv_layout, shape)?;
                    need_partial = need_partial.max(plan.partial_bytes);
                    need_meta = need_meta.max(plan.meta_bytes);
                } else if shape.tokens == 1 {
                    let splits = attention_split_count(total_kv);
                    if splits > 1 {
                        need_partial = need_partial.max(splits * shape.qheads * shape.head_dim * 4);
                        need_meta = need_meta.max(splits * shape.qheads * 2 * 4);
                    }
                }
            }
        }
        if need_partial > 0 || need_meta > 0 {
            self.ws
                .ensure_split_scratch(&self.device, need_partial, need_meta)?;
        }
        Ok(())
    }

    /// Whether 1-step async GPU lookahead decode is supported without host-GPU hazards.
    ///
    /// Dynamically enabled once all MoE layers are promoted to the zero-indirection
    /// full-resident path (`ForceResident` or verified Identity-Slot promotion).
    pub fn supports_lookahead_decode(&self) -> bool {
        self.is_fully_promoted_resident()
    }

    /// Encode and commit a 1-token-per-lane batched decode step (`1..=self.max_lanes()`)
    /// using double-buffered `slot & 1` host token IDs and KV page tables, invoking
    /// `after_logits(encoder, logits_buf)` inside the same command buffer (e.g. GPU
    /// sampling) before committing asynchronously via [`Encoder::finish_deferred`].
    pub fn forward_lanes_slot_deferred<F>(
        &mut self,
        lanes: &mut [(&mut MiniCpm5Session, u32)],
        slot: usize,
        after_logits: F,
    ) -> Result<MiniCpm5DeferredForward, MiniCpm5ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let num_lanes = lanes.len();
        if num_lanes == 0 || num_lanes > self.max_lanes {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "forward_lanes_slot_deferred got {num_lanes} lanes (max {})",
                self.max_lanes
            )));
        }
        let slot = slot & 1;
        let mut tok_bytes = Vec::with_capacity(num_lanes * 4);
        for (_, tok) in lanes.iter() {
            if (*tok as usize) >= self.config.vocab_size {
                return Err(MiniCpm5ModelError::InvalidInput(format!(
                    "token ID {tok} out of range for vocab_size {}",
                    self.config.vocab_size
                )));
            }
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        self.ws.token_ids[slot].write_range(0, &tok_bytes)?;

        let mut sessions: Vec<&mut MiniCpm5Session> =
            lanes.iter_mut().map(|(s, _)| &mut **s).collect();
        self.encode_decode_lanes_deferred(&mut sessions, None, 0, slot, after_logits)
    }

    /// Encode and commit a 1-token-per-lane batched decode step reading each lane's
    /// input token ID directly from GPU `token_bufs[lane]` (`u32` at byte offset `0`)
    /// at logical position `session.seq_len() + pos_offset` using double-buffered
    /// `slot & 1` KV page tables and lane descriptors.
    pub fn forward_lanes_from_token_bufs_deferred<F>(
        &mut self,
        sessions: &mut [&mut MiniCpm5Session],
        token_bufs: &[Buffer],
        pos_offset: usize,
        slot: usize,
        after_logits: F,
    ) -> Result<MiniCpm5DeferredForward, MiniCpm5ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let num_lanes = sessions.len();
        if num_lanes == 0 || num_lanes != token_bufs.len() || num_lanes > self.max_lanes {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "forward_lanes_from_token_bufs_deferred invalid lane/token_buf count ({num_lanes}/{}, max {})",
                token_bufs.len(),
                self.max_lanes
            )));
        }
        self.encode_decode_lanes_deferred(
            sessions,
            Some(token_bufs),
            pos_offset,
            slot,
            after_logits,
        )
    }

    /// Wait for a deferred decode forward committed by [`Self::forward_lanes_slot_deferred`]
    /// or [`Self::forward_lanes_from_token_bufs_deferred`], advancing `seq_len` for each
    /// session passed in `sessions` (pass `&mut []` to discard an aborted lookahead step).
    pub fn finish_deferred_lanes(
        &self,
        deferred: MiniCpm5DeferredForward,
        sessions: &mut [&mut MiniCpm5Session],
    ) -> Result<(), MiniCpm5ModelError> {
        deferred.commit.wait()?;
        for (sess, &toks) in sessions.iter_mut().zip(deferred.lane_tokens.iter()) {
            sess.seq_len += toks;
        }
        Ok(())
    }

    fn encode_decode_lanes_deferred<F>(
        &mut self,
        sessions: &mut [&mut MiniCpm5Session],
        gpu_token_bufs: Option<&[Buffer]>,
        pos_offset: usize,
        slot: usize,
        after_logits: F,
    ) -> Result<MiniCpm5DeferredForward, MiniCpm5ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let slot = slot & 1;
        let num_lanes = sessions.len();
        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let attn_dim = num_q * hd;
        let pt_stride = self.ws.page_table_stride;

        let mut lane_offsets = Vec::with_capacity(num_lanes);
        let mut lane_shapes = Vec::with_capacity(num_lanes);
        for sess in sessions.iter() {
            let start_pos = sess.seq_len.checked_add(pos_offset).ok_or_else(|| {
                MiniCpm5ModelError::InvalidInput("sequence length overflow".into())
            })?;
            let end_pos = start_pos.checked_add(1).ok_or_else(|| {
                MiniCpm5ModelError::InvalidInput("sequence length overflow".into())
            })?;
            if end_pos > sess.max_context_tokens {
                return Err(MiniCpm5ModelError::ContextExceeded {
                    requested: end_pos,
                    limit: sess.max_context_tokens,
                });
            }
            lane_offsets.push(start_pos);
            lane_shapes.push(AttentionShape {
                tokens: 1,
                qheads: num_q,
                kv_heads: num_kv,
                head_dim: hd,
                offset: start_pos,
                capacity: self.max_context_tokens,
                scale: 1.0 / (hd as f32).sqrt(),
            });
        }
        self.ensure_attention_scratch_for_shapes(&lane_shapes)?;

        for (lane_idx, (sess, &start_pos)) in
            sessions.iter_mut().zip(lane_offsets.iter()).enumerate()
        {
            let page_ids = sess.ensure_writable_pages_at(&self.kv_pool, start_pos, 1)?;
            let mut pt_bytes = Vec::with_capacity(page_ids.len() * 4);
            for &pid in &page_ids {
                pt_bytes.extend_from_slice(&pid.to_le_bytes());
            }
            self.ws.page_table[slot].write_range(lane_idx * pt_stride * 4, &pt_bytes)?;
        }

        let mut desc_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
        for (lane_idx, &start_pos) in lane_offsets.iter().enumerate() {
            let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
            let mut ancestor_masks = [0u32; MULTIROW_MAX_Q_LEN];
            depths[0] = 0;
            ancestor_masks[0] = 1;
            PagedBatchLaneDesc {
                row_offset: lane_idx as u32,
                rows: 1,
                token_base: start_pos as u32,
                rotary_angle: start_pos as u32,
                splits: 1,
                chunk: 0,
                partial_offset: 0,
                meta_offset: 0,
                depths,
                ancestor_masks,
            }
            .push_words(&mut desc_words);
        }
        let mut desc_bytes = Vec::with_capacity(desc_words.len() * 4);
        for word in desc_words {
            desc_bytes.extend_from_slice(&word.to_le_bytes());
        }
        self.ws.batch_lanes[slot].write_range(0, &desc_bytes)?;

        if !self.is_fully_promoted_resident() {
            return Err(MiniCpm5ModelError::InvalidInput(
                "deferred lookahead decode requires fully promoted resident MoE".into(),
            ));
        }
        let encoder = self.device.encode()?;
        let encode_result: Result<(), MiniCpm5ModelError> = (|| {
            // 1. Embedding gather -> ws.hidden [num_lanes, h].
            match gpu_token_bufs {
                Some(bufs) if num_lanes == 1 => {
                    encode_embed_gather(
                        &encoder,
                        1,
                        self.config.vocab_size,
                        h,
                        self.weights.embed_tokens.as_embed_weight(),
                        &bufs[0],
                        &self.ws.hidden,
                    )?;
                }
                Some(bufs) => {
                    for (lane_idx, tok_buf) in bufs.iter().enumerate() {
                        let dst_view =
                            self.device
                                .buffer_view(&self.ws.hidden, lane_idx * h * 4, h * 4)?;
                        encode_embed_gather(
                            &encoder,
                            1,
                            self.config.vocab_size,
                            h,
                            self.weights.embed_tokens.as_embed_weight(),
                            tok_buf,
                            &dst_view,
                        )?;
                    }
                }
                None => {
                    encode_embed_gather(
                        &encoder,
                        num_lanes,
                        self.config.vocab_size,
                        h,
                        self.weights.embed_tokens.as_embed_weight(),
                        &self.ws.token_ids[slot],
                        &self.ws.hidden,
                    )?;
                }
            }

            // 2. Transformer layers.
            let num_layers = self.weights.layers.len();
            let mut input_norm_ready = false;
            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                let fuse_qgate_rope = self.config.use_gated_attention;
                let (q_for_rope, k_for_rope, v_for_rope) = self.encode_layer_qkv_and_split(
                    &encoder,
                    layer,
                    num_lanes,
                    fuse_qgate_rope,
                    input_norm_ready,
                )?;

                // Fused [Q/gate split +] Q RoPE + paged K RoPE/write + paged V write across all lanes.
                let q_rotated = if fuse_qgate_rope {
                    encode_rope_qgate_kv_paged_batch(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: 1,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_buf,
                        &self.ws.gate_buf,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[slot],
                        &self.ws.batch_lanes[slot],
                    )?;
                    &self.ws.q_buf
                } else {
                    encode_rope_qkv_paged_batch_tree(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: 1,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_proj_out,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[slot],
                        &self.ws.batch_lanes[slot],
                    )?;
                    &self.ws.q_proj_out
                };

                // Causal paged GQA attention into contiguous `ws.attn_out`.
                let max_visible = lane_offsets.iter().copied().max().unwrap_or(0) + 1;
                let batch_decode_cap = 512;
                let gate_already_applied = if max_visible <= batch_decode_cap {
                    let gate_opt = self.config.use_gated_attention.then_some(&self.ws.gate_buf);
                    encode_attention_paged_batch_decode(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchDecodeConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            qheads: num_q,
                            scale: 1.0 / (hd as f32).sqrt(),
                        },
                        q_rotated,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[slot],
                        &self.ws.attn_out,
                        &self.ws.batch_lanes[slot],
                        gate_opt,
                    )?;
                    gate_opt.is_some()
                } else if num_lanes == 1 {
                    self.encode_paged_attention(
                        &encoder,
                        layer_idx,
                        lane_shapes[0],
                        q_rotated,
                        &self.ws.page_table[slot],
                        &self.ws.attn_out,
                    )?;
                    false
                } else if self.activation_format != ActivationFormat::Fp32
                    && encoder.supports_w4a8_mxu()
                    && lane_shapes.iter().all(|&s| {
                        s.tokens == 1 && uses_attention_decode_tensor_paged_split(self.kv_layout, s)
                    })
                {
                    self.encode_batched_decode_tensor_paged_split(
                        &encoder,
                        layer_idx,
                        &lane_shapes,
                        q_rotated,
                        &self.ws.page_table[slot],
                        pt_stride,
                    )?;
                    false
                } else {
                    for (lane_idx, &shape) in lane_shapes.iter().enumerate() {
                        let q_byte_off = lane_idx * attn_dim * 4;
                        let q_byte_len = attn_dim * 4;
                        let q_view = self.device.buffer_view(q_rotated, q_byte_off, q_byte_len)?;
                        let out_view =
                            self.device
                                .buffer_view(&self.ws.attn_out, q_byte_off, q_byte_len)?;
                        let pt_view = self.device.buffer_view(
                            &self.ws.page_table[slot],
                            lane_idx * pt_stride * 4,
                            pt_stride * 4,
                        )?;
                        self.encode_paged_attention(
                            &encoder, layer_idx, shape, &q_view, &pt_view, &out_view,
                        )?;
                    }
                    false
                };

                // Gated output + o_proj + residual add.
                self.encode_layer_o_proj_add(&encoder, layer, num_lanes, gate_already_applied)?;

                // Post-attention RMSNorm + Dense/MoE MLP + residual add (+ fused next RMSNorm).
                let next_norm = if num_lanes == 1 {
                    if layer_idx + 1 < num_layers {
                        Some(&self.weights.layers[layer_idx + 1].input_layernorm)
                    } else {
                        Some(&self.weights.final_norm)
                    }
                } else if layer_idx + 1 == num_layers {
                    Some(&self.weights.final_norm)
                } else {
                    None
                };
                input_norm_ready = self.encode_layer_mlp(
                    &encoder,
                    layer_idx,
                    layer,
                    num_lanes,
                    next_norm,
                    StepPhase::DecodeOrVerify,
                )?;
            }

            // 3. Final RMSNorm + lm_head -> ws.logits_out [num_lanes, vocab_size].
            if !input_norm_ready {
                encode_rmsnorm(
                    &encoder,
                    &self.ws.hidden,
                    &self.weights.final_norm,
                    &self.ws.norm_buf,
                    h,
                    num_lanes,
                    self.config.rms_norm_eps,
                )?;
            }
            self.encode_linear_proj(
                &encoder,
                &self.weights.lm_head,
                num_lanes,
                &self.ws.norm_buf,
                &self.ws.logits_out,
            )?;

            // 4. Caller tail (e.g. GPU sampling into double-buffered token slot).
            after_logits(&encoder, &self.ws.logits_out)?;
            Ok(())
        })();

        match encode_result {
            Ok(()) => {
                let commit = encoder.finish_deferred()?;
                Ok(MiniCpm5DeferredForward {
                    commit,
                    lane_tokens: vec![1; num_lanes],
                })
            }
            Err(err) => {
                let _ = encoder.finish();
                Err(err)
            }
        }
    }

    fn forward_chunk_with_phase(
        &mut self,
        session: &mut MiniCpm5Session,
        tokens: &[u32],
        logit_mode: Option<MiniCpm5LogitMode>,
        phase: StepPhase,
    ) -> Result<Vec<f32>, MiniCpm5ModelError> {
        if tokens.is_empty() {
            return Err(MiniCpm5ModelError::InvalidInput(
                "forward_chunk requires at least 1 token".into(),
            ));
        }
        if tokens.len() > self.ws.max_tokens {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "chunk length {} exceeds max_batch_tokens {}",
                tokens.len(),
                self.ws.max_tokens
            )));
        }
        if let Some(ref stream_ref) = self.moe_stream {
            if stream_ref.borrow().poisoned {
                return Err(MiniCpm5ModelError::Io(
                    "MoE stream state poisoned after failed GPU drain".into(),
                ));
            }
        }
        let t_len = tokens.len();
        let offset = session.seq_len;
        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;

        let attn_shape = AttentionShape {
            tokens: t_len,
            qheads: num_q,
            kv_heads: num_kv,
            head_dim: hd,
            offset,
            capacity: self.max_context_tokens,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        self.ensure_attention_scratch_for_shapes(&[attn_shape])?;

        let page_ids = session.ensure_writable_pages(&self.kv_pool, t_len)?;

        // Upload token IDs and page table to shared Metal buffers (slot 0).
        let mut tok_bytes = Vec::with_capacity(t_len * 4);
        for &tok in tokens {
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        self.ws.token_ids[0].write_range(0, &tok_bytes)?;

        let mut pt_bytes = Vec::with_capacity(page_ids.len() * 4);
        for &pid in &page_ids {
            pt_bytes.extend_from_slice(&pid.to_le_bytes());
        }
        self.ws.page_table[0].write_range(0, &pt_bytes)?;

        let use_fused_qkv_rope = t_len <= MULTIROW_MAX_Q_LEN;
        if use_fused_qkv_rope {
            let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
            let mut ancestor_masks = [0u32; MULTIROW_MAX_Q_LEN];
            for r in 0..t_len {
                depths[r] = r as u32;
                ancestor_masks[r] = ((1u64 << (r + 1)) - 1) as u32;
            }
            let mut desc_words = Vec::with_capacity(PagedBatchLaneDesc::WORDS);
            PagedBatchLaneDesc {
                row_offset: 0,
                rows: t_len as u32,
                token_base: offset as u32,
                rotary_angle: offset as u32,
                splits: 1,
                chunk: 0,
                partial_offset: 0,
                meta_offset: 0,
                depths,
                ancestor_masks,
            }
            .push_words(&mut desc_words);
            let mut desc_bytes = Vec::with_capacity(desc_words.len() * 4);
            for word in desc_words {
                desc_bytes.extend_from_slice(&word.to_le_bytes());
            }
            self.ws.batch_lanes[0].write_range(0, &desc_bytes)?;
        }

        let all_promoted = self.is_fully_promoted_resident();
        let encoder = if all_promoted {
            self.device.encode()?
        } else {
            self.device.encode_plain()?
        };
        let mut guard = StreamForwardGuard::new(
            (!all_promoted)
                .then_some(self.moe_stream.as_ref())
                .flatten(),
            &self.device,
        );

        let encode_result: Result<usize, MiniCpm5ModelError> = (|| {
            // 1. Embedding gather -> ws.hidden [t_len, h].
            encode_embed_gather(
                &encoder,
                t_len,
                self.config.vocab_size,
                h,
                self.weights.embed_tokens.as_embed_weight(),
                &self.ws.token_ids[0],
                &self.ws.hidden,
            )?;

            // 2. Transformer layers.
            let num_layers = self.weights.layers.len();
            let mut input_norm_ready = false;
            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                let fuse_qgate_rope = use_fused_qkv_rope && self.config.use_gated_attention;
                let (q_for_rope, k_for_rope, v_for_rope) = self.encode_layer_qkv_and_split(
                    &encoder,
                    layer,
                    t_len,
                    fuse_qgate_rope,
                    input_norm_ready,
                )?;

                // Full-head non-traditional RoPE on Q and K directly into paged KV cache,
                // plus V write into paged KV cache.
                let q_rotated = if fuse_qgate_rope {
                    encode_rope_qgate_kv_paged_batch(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: self.ws.page_table_stride,
                            num_lanes: 1,
                            max_rows: t_len,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_buf,
                        &self.ws.gate_buf,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.batch_lanes[0],
                    )?;
                    &self.ws.q_buf
                } else if use_fused_qkv_rope {
                    encode_rope_qkv_paged_batch_tree(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: self.ws.page_table_stride,
                            num_lanes: 1,
                            max_rows: t_len,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_proj_out,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.batch_lanes[0],
                    )?;
                    &self.ws.q_proj_out
                } else {
                    encode_rope_q(
                        &encoder,
                        &q_for_rope,
                        &self.ws.q_proj_out,
                        num_q,
                        hd,
                        t_len,
                        hd,
                        offset,
                        self.config.rope_theta,
                    )?;
                    encode_rope_k_paged(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        &k_for_rope,
                        0,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        t_len,
                        offset,
                        hd,
                        offset,
                        self.config.rope_theta,
                    )?;
                    encode_cache_write_v_paged(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        &v_for_rope,
                        0,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        t_len,
                        offset,
                    )?;
                    &self.ws.q_proj_out
                };

                // Causal paged GQA attention (`q_rotated` holds rotated Q).
                let gate_already_applied = if t_len == 1 && (offset + 1) <= 512 {
                    let gate_opt = self.config.use_gated_attention.then_some(&self.ws.gate_buf);
                    encode_attention_paged_batch_decode(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchDecodeConfig {
                            page_table_stride: self.ws.page_table_stride,
                            num_lanes: 1,
                            qheads: num_q,
                            scale: attn_shape.scale,
                        },
                        q_rotated,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.attn_out,
                        &self.ws.batch_lanes[0],
                        gate_opt,
                    )?;
                    gate_opt.is_some()
                } else {
                    self.encode_paged_attention(
                        &encoder,
                        layer_idx,
                        attn_shape,
                        q_rotated,
                        &self.ws.page_table[0],
                        &self.ws.attn_out,
                    )?;
                    false
                };

                // Gated output + o_proj + residual add.
                self.encode_layer_o_proj_add(&encoder, layer, t_len, gate_already_applied)?;

                // Post-attention RMSNorm + MLP (Dense Layer 0 or Sparse MoE Layers 1..N-1).
                let next_norm = if t_len == 1 {
                    if layer_idx + 1 < num_layers {
                        Some(&self.weights.layers[layer_idx + 1].input_layernorm)
                    } else if logit_mode.is_some() {
                        Some(&self.weights.final_norm)
                    } else {
                        None
                    }
                } else {
                    None
                };
                input_norm_ready =
                    self.encode_layer_mlp(&encoder, layer_idx, layer, t_len, next_norm, phase)?;
            }

            // 3. Final RMSNorm + lm_head (only for requested rows).
            let read_rows = match logit_mode {
                None => 0usize,
                Some(MiniCpm5LogitMode::LastRow) => {
                    if !(t_len == 1 && input_norm_ready) {
                        let last_row_offset = (t_len - 1) * h * 4;
                        let last_hidden =
                            self.device
                                .buffer_view(&self.ws.hidden, last_row_offset, h * 4)?;
                        encode_rmsnorm(
                            &encoder,
                            &last_hidden,
                            &self.weights.final_norm,
                            &self.ws.norm_buf,
                            h,
                            1,
                            self.config.rms_norm_eps,
                        )?;
                    }
                    self.encode_linear_proj(
                        &encoder,
                        &self.weights.lm_head,
                        1,
                        &self.ws.norm_buf,
                        &self.ws.logits_out,
                    )?;
                    1
                }
                Some(MiniCpm5LogitMode::AllRows) => {
                    if !(t_len == 1 && input_norm_ready) {
                        encode_rmsnorm(
                            &encoder,
                            &self.ws.hidden,
                            &self.weights.final_norm,
                            &self.ws.norm_buf,
                            h,
                            t_len,
                            self.config.rms_norm_eps,
                        )?;
                    }
                    self.encode_linear_proj(
                        &encoder,
                        &self.weights.lm_head,
                        t_len,
                        &self.ws.norm_buf,
                        &self.ws.logits_out,
                    )?;
                    t_len
                }
            };
            Ok(read_rows)
        })();

        let read_rows = match encode_result {
            Ok(rows) => {
                if let Some(ref stream_ref) = self.moe_stream {
                    if let Err(err) = stream_ref.borrow_mut().drain_pending_prefetch(&self.device) {
                        if all_promoted {
                            let _ = encoder.finish();
                        } else {
                            drop(encoder);
                        }
                        drop(guard);
                        return Err(err);
                    }
                }
                encoder.finish()?;
                guard.disarm();
                rows
            }
            Err(err) => {
                if all_promoted {
                    let _ = encoder.finish();
                } else {
                    drop(encoder);
                }
                drop(guard);
                return Err(err);
            }
        };
        session.seq_len += t_len;

        if read_rows == 0 {
            return Ok(Vec::new());
        }
        let logit_count = read_rows * self.config.vocab_size;
        let raw = self.ws.logits_out.read_range(0, logit_count * 4)?;
        let mut out = Vec::with_capacity(logit_count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn forward_lanes_inner(
        &mut self,
        lanes: &mut [(&mut MiniCpm5Session, &[u32], bool)],
    ) -> Result<Vec<Option<Vec<f32>>>, MiniCpm5ModelError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 || num_lanes > self.ws.max_lanes {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "invalid lane count {num_lanes} (max {})",
                self.ws.max_lanes
            )));
        }

        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let attn_dim = num_q * hd;
        let kv_dim = self.config.kv_proj_out_features();
        let pt_stride = self.ws.page_table_stride;

        let mut total_rows = 0usize;
        let mut max_lane_rows = 0usize;
        let mut row_offsets = Vec::with_capacity(num_lanes);
        let mut lane_offsets = Vec::with_capacity(num_lanes);
        let mut lane_shapes = Vec::with_capacity(num_lanes);

        for (sess, toks, _) in lanes.iter() {
            if toks.is_empty() {
                return Err(MiniCpm5ModelError::InvalidInput(
                    "every lane in a batched forward must supply at least 1 token".into(),
                ));
            }
            for &tok in *toks {
                if (tok as usize) >= self.config.vocab_size {
                    return Err(MiniCpm5ModelError::InvalidInput(format!(
                        "token ID {tok} out of range for vocab_size {}",
                        self.config.vocab_size
                    )));
                }
            }
            let end_tokens = sess.seq_len.checked_add(toks.len()).ok_or_else(|| {
                MiniCpm5ModelError::InvalidInput("sequence length overflow".into())
            })?;
            if end_tokens > sess.max_context_tokens {
                return Err(MiniCpm5ModelError::ContextExceeded {
                    requested: end_tokens,
                    limit: sess.max_context_tokens,
                });
            }
            row_offsets.push(total_rows);
            lane_offsets.push(sess.seq_len);
            lane_shapes.push(AttentionShape {
                tokens: toks.len(),
                qheads: num_q,
                kv_heads: num_kv,
                head_dim: hd,
                offset: sess.seq_len,
                capacity: self.max_context_tokens,
                scale: 1.0 / (hd as f32).sqrt(),
            });
            total_rows += toks.len();
            max_lane_rows = max_lane_rows.max(toks.len());
        }
        if total_rows > self.ws.max_tokens {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "batched forward total rows {total_rows} exceeds max_batch_tokens {}",
                self.ws.max_tokens
            )));
        }

        self.ensure_attention_scratch_for_shapes(&lane_shapes)?;

        // Allocate writable KV pages for every lane and upload contiguous token IDs
        // plus strided per-lane page tables (slot 0).
        let mut tok_bytes = Vec::with_capacity(total_rows * 4);
        for (lane_idx, (sess, toks, _)) in lanes.iter_mut().enumerate() {
            for &tok in *toks {
                tok_bytes.extend_from_slice(&tok.to_le_bytes());
            }
            let page_ids = sess.ensure_writable_pages(&self.kv_pool, toks.len())?;
            let mut pt_bytes = Vec::with_capacity(page_ids.len() * 4);
            for &pid in &page_ids {
                pt_bytes.extend_from_slice(&pid.to_le_bytes());
            }
            self.ws.page_table[0].write_range(lane_idx * pt_stride * 4, &pt_bytes)?;
        }
        self.ws.token_ids[0].write_range(0, &tok_bytes)?;

        let use_fused_batch_qkv = max_lane_rows <= MULTIROW_MAX_Q_LEN;
        if use_fused_batch_qkv {
            let mut desc_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
            for lane_idx in 0..num_lanes {
                let w = lanes[lane_idx].1.len();
                let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
                let mut ancestor_masks = [0u32; MULTIROW_MAX_Q_LEN];
                for r in 0..w {
                    depths[r] = r as u32;
                    ancestor_masks[r] = ((1u64 << (r + 1)) - 1) as u32;
                }
                PagedBatchLaneDesc {
                    row_offset: row_offsets[lane_idx] as u32,
                    rows: w as u32,
                    token_base: lane_offsets[lane_idx] as u32,
                    rotary_angle: lane_offsets[lane_idx] as u32,
                    splits: 1,
                    chunk: 0,
                    partial_offset: 0,
                    meta_offset: 0,
                    depths,
                    ancestor_masks,
                }
                .push_words(&mut desc_words);
            }
            let mut desc_bytes = Vec::with_capacity(desc_words.len() * 4);
            for word in desc_words {
                desc_bytes.extend_from_slice(&word.to_le_bytes());
            }
            self.ws.batch_lanes[0].write_range(0, &desc_bytes)?;
        }

        let logit_lane_indices: Vec<usize> = lanes
            .iter()
            .enumerate()
            .filter_map(|(idx, (_, _, need_logits))| need_logits.then_some(idx))
            .collect();
        let all_single_row_logits =
            max_lane_rows == 1 && logit_lane_indices.len() == num_lanes && total_rows == num_lanes;

        if let Some(ref stream_ref) = self.moe_stream {
            if stream_ref.borrow().poisoned {
                return Err(MiniCpm5ModelError::Io(
                    "MoE stream state poisoned after failed GPU drain".into(),
                ));
            }
        }
        let all_promoted = self.is_fully_promoted_resident();
        let encoder = if all_promoted {
            self.device.encode()?
        } else {
            self.device.encode_plain()?
        };
        let mut guard = StreamForwardGuard::new(
            (!all_promoted)
                .then_some(self.moe_stream.as_ref())
                .flatten(),
            &self.device,
        );
        let phase = if max_lane_rows == 1 {
            StepPhase::DecodeOrVerify
        } else {
            StepPhase::FinalPrefillChunk
        };

        let encode_result: Result<(), MiniCpm5ModelError> = (|| {
            // 1. Batched embedding gather -> ws.hidden [total_rows, h].
            encode_embed_gather(
                &encoder,
                total_rows,
                self.config.vocab_size,
                h,
                self.weights.embed_tokens.as_embed_weight(),
                &self.ws.token_ids[0],
                &self.ws.hidden,
            )?;

            // 2. Transformer layers.
            let num_layers = self.weights.layers.len();
            let mut input_norm_ready = false;
            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                let fuse_qgate_rope = use_fused_batch_qkv && self.config.use_gated_attention;
                let (q_for_rope, k_for_rope, v_for_rope) = self.encode_layer_qkv_and_split(
                    &encoder,
                    layer,
                    total_rows,
                    fuse_qgate_rope,
                    input_norm_ready,
                )?;

                // [Q/gate split +] Q RoPE + paged K RoPE/write + paged V write across all lanes.
                let q_rotated = if fuse_qgate_rope {
                    encode_rope_qgate_kv_paged_batch(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: max_lane_rows,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_buf,
                        &self.ws.gate_buf,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.batch_lanes[0],
                    )?;
                    &self.ws.q_buf
                } else if use_fused_batch_qkv {
                    encode_rope_qkv_paged_batch_tree(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: max_lane_rows,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_proj_out,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.batch_lanes[0],
                    )?;
                    &self.ws.q_proj_out
                } else {
                    for lane_idx in 0..num_lanes {
                        let w = lanes[lane_idx].1.len();
                        let row_off = row_offsets[lane_idx];
                        let seq_off = lane_offsets[lane_idx];
                        let q_byte_off = row_off * attn_dim * 4;
                        let q_byte_len = w * attn_dim * 4;
                        let kv_byte_off = row_off * kv_dim * 4;
                        let q_in_view =
                            self.device
                                .buffer_view(&q_for_rope, q_byte_off, q_byte_len)?;
                        let q_out_view =
                            self.device
                                .buffer_view(&self.ws.q_proj_out, q_byte_off, q_byte_len)?;
                        let pt_view = self.device.buffer_view(
                            &self.ws.page_table[0],
                            lane_idx * pt_stride * 4,
                            pt_stride * 4,
                        )?;
                        encode_rope_q(
                            &encoder,
                            &q_in_view,
                            &q_out_view,
                            num_q,
                            hd,
                            w,
                            hd,
                            seq_off,
                            self.config.rope_theta,
                        )?;
                        encode_rope_k_paged(
                            &encoder,
                            self.kv_layout,
                            layer_idx,
                            &k_for_rope,
                            kv_byte_off,
                            self.kv_pool.buffer(),
                            &pt_view,
                            w,
                            seq_off,
                            hd,
                            seq_off,
                            self.config.rope_theta,
                        )?;
                        encode_cache_write_v_paged(
                            &encoder,
                            self.kv_layout,
                            layer_idx,
                            &v_for_rope,
                            kv_byte_off,
                            self.kv_pool.buffer(),
                            &pt_view,
                            w,
                            seq_off,
                        )?;
                    }
                    &self.ws.q_proj_out
                };

                // Causal paged GQA attention into contiguous `ws.attn_out`.
                let max_visible = lane_offsets.iter().copied().max().unwrap_or(0) + 1;
                let gate_already_applied = if max_lane_rows == 1 && max_visible <= 512 {
                    let gate_opt = self.config.use_gated_attention.then_some(&self.ws.gate_buf);
                    encode_attention_paged_batch_decode(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchDecodeConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            qheads: num_q,
                            scale: 1.0 / (hd as f32).sqrt(),
                        },
                        q_rotated,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.attn_out,
                        &self.ws.batch_lanes[0],
                        gate_opt,
                    )?;
                    gate_opt.is_some()
                } else if max_lane_rows == 1
                    && num_lanes >= 2
                    && self.activation_format != ActivationFormat::Fp32
                    && encoder.supports_w4a8_mxu()
                    && lane_shapes.iter().all(|&s| {
                        s.tokens == 1 && uses_attention_decode_tensor_paged_split(self.kv_layout, s)
                    })
                {
                    self.encode_batched_decode_tensor_paged_split(
                        &encoder,
                        layer_idx,
                        &lane_shapes,
                        q_rotated,
                        &self.ws.page_table[0],
                        pt_stride,
                    )?;
                    false
                } else {
                    for (lane_idx, &shape) in lane_shapes.iter().enumerate() {
                        let row_off = row_offsets[lane_idx];
                        let q_byte_off = row_off * attn_dim * 4;
                        let q_byte_len = shape.tokens * attn_dim * 4;
                        let q_view = self.device.buffer_view(q_rotated, q_byte_off, q_byte_len)?;
                        let out_view =
                            self.device
                                .buffer_view(&self.ws.attn_out, q_byte_off, q_byte_len)?;
                        let pt_view = self.device.buffer_view(
                            &self.ws.page_table[0],
                            lane_idx * pt_stride * 4,
                            pt_stride * 4,
                        )?;
                        self.encode_paged_attention(
                            &encoder, layer_idx, shape, &q_view, &pt_view, &out_view,
                        )?;
                    }
                    false
                };

                // Batched gated attention output + o_proj + residual add.
                self.encode_layer_o_proj_add(&encoder, layer, total_rows, gate_already_applied)?;

                // Batched Post-attention RMSNorm + Dense/MoE MLP + residual add.
                let next_norm = if total_rows == 1 {
                    if layer_idx + 1 < num_layers {
                        Some(&self.weights.layers[layer_idx + 1].input_layernorm)
                    } else if all_single_row_logits {
                        Some(&self.weights.final_norm)
                    } else {
                        None
                    }
                } else if all_single_row_logits && layer_idx + 1 == num_layers {
                    Some(&self.weights.final_norm)
                } else {
                    None
                };
                input_norm_ready = self
                    .encode_layer_mlp(&encoder, layer_idx, layer, total_rows, next_norm, phase)?;
            }

            // 3. Final RMSNorm + batched lm_head across logit-requesting lanes.
            if all_single_row_logits {
                if !input_norm_ready {
                    encode_rmsnorm(
                        &encoder,
                        &self.ws.hidden,
                        &self.weights.final_norm,
                        &self.ws.norm_buf,
                        h,
                        num_lanes,
                        self.config.rms_norm_eps,
                    )?;
                }
                self.encode_linear_proj(
                    &encoder,
                    &self.weights.lm_head,
                    num_lanes,
                    &self.ws.norm_buf,
                    &self.ws.logits_out,
                )?;
            } else if !logit_lane_indices.is_empty() {
                for (out_row, &lane_idx) in logit_lane_indices.iter().enumerate() {
                    let last_row = row_offsets[lane_idx] + lanes[lane_idx].1.len() - 1;
                    let src_view =
                        self.device
                            .buffer_view(&self.ws.hidden, last_row * h * 4, h * 4)?;
                    let dst_view =
                        self.device
                            .buffer_view(&self.ws.norm_buf, out_row * h * 4, h * 4)?;
                    encode_rmsnorm(
                        &encoder,
                        &src_view,
                        &self.weights.final_norm,
                        &dst_view,
                        h,
                        1,
                        self.config.rms_norm_eps,
                    )?;
                }
                self.encode_linear_proj(
                    &encoder,
                    &self.weights.lm_head,
                    logit_lane_indices.len(),
                    &self.ws.norm_buf,
                    &self.ws.logits_out,
                )?;
            }
            Ok(())
        })();

        match encode_result {
            Ok(()) => {
                if let Some(ref stream_ref) = self.moe_stream {
                    if let Err(err) = stream_ref.borrow_mut().drain_pending_prefetch(&self.device) {
                        if all_promoted {
                            let _ = encoder.finish();
                        } else {
                            drop(encoder);
                        }
                        drop(guard);
                        return Err(err);
                    }
                }
                encoder.finish()?;
                guard.disarm();
            }
            Err(err) => {
                if all_promoted {
                    let _ = encoder.finish();
                } else {
                    drop(encoder);
                }
                drop(guard);
                return Err(err);
            }
        }

        for (sess, toks, _) in lanes.iter_mut() {
            sess.seq_len += toks.len();
        }

        let mut results = vec![None; num_lanes];
        if !logit_lane_indices.is_empty() {
            let vocab = self.config.vocab_size;
            let raw = self
                .ws
                .logits_out
                .read_range(0, logit_lane_indices.len() * vocab * 4)?;
            let chunks = raw.as_chunks::<4>().0;
            for (out_row, &lane_idx) in logit_lane_indices.iter().enumerate() {
                let start = out_row * vocab;
                let mut row = Vec::with_capacity(vocab);
                for &c in &chunks[start..start + vocab] {
                    row.push(f32::from_le_bytes(c));
                }
                results[lane_idx] = Some(row);
            }
        }
        Ok(results)
    }

    /// Execute a multi-lane speculative verification forward where each lane `i`
    /// feeds `tokens_i.len() >= 1` tokens (supporting mixed `W = 1` and
    /// `W = 2..=4` lanes in the same continuous-batching step), project ALL
    /// `total_rows` through `lm_head` into `ws.logits_out`, and invoke
    /// `after_logits(encoder, logits_buf, row_offsets)` inside the same command
    /// buffer before finishing.
    ///
    /// Advances each session's `seq_len` by `tokens_i.len()`; callers roll back
    /// rejected trailing tokens via [`MiniCpm5Session::truncate`].
    pub fn forward_verify_lanes_with<F>(
        &mut self,
        lanes: &mut [(&mut MiniCpm5Session, &[u32])],
        after_logits: F,
    ) -> Result<(), MiniCpm5ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer, &[usize]) -> Result<(), GpuError>,
    {
        let num_lanes = lanes.len();
        if num_lanes == 0 || num_lanes > self.ws.max_lanes {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "invalid verify lane count {num_lanes} (max {})",
                self.ws.max_lanes
            )));
        }

        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let attn_dim = num_q * hd;
        let kv_dim = self.config.kv_proj_out_features();
        let pt_stride = self.ws.page_table_stride;

        let mut total_rows = 0usize;
        let mut max_lane_rows = 0usize;
        let mut row_offsets = Vec::with_capacity(num_lanes);
        let mut lane_offsets = Vec::with_capacity(num_lanes);
        let mut lane_shapes = Vec::with_capacity(num_lanes);

        for (sess, toks) in lanes.iter() {
            if toks.is_empty() {
                return Err(MiniCpm5ModelError::InvalidInput(
                    "every lane in forward_verify_lanes_with must supply at least 1 token".into(),
                ));
            }
            for &tok in *toks {
                if (tok as usize) >= self.config.vocab_size {
                    return Err(MiniCpm5ModelError::InvalidInput(format!(
                        "token ID {tok} out of range for vocab_size {}",
                        self.config.vocab_size
                    )));
                }
            }
            let end_tokens = sess.seq_len.checked_add(toks.len()).ok_or_else(|| {
                MiniCpm5ModelError::InvalidInput("sequence length overflow".into())
            })?;
            if end_tokens > sess.max_context_tokens {
                return Err(MiniCpm5ModelError::ContextExceeded {
                    requested: end_tokens,
                    limit: sess.max_context_tokens,
                });
            }
            row_offsets.push(total_rows);
            lane_offsets.push(sess.seq_len);
            lane_shapes.push(AttentionShape {
                tokens: toks.len(),
                qheads: num_q,
                kv_heads: num_kv,
                head_dim: hd,
                offset: sess.seq_len,
                capacity: self.max_context_tokens,
                scale: 1.0 / (hd as f32).sqrt(),
            });
            total_rows += toks.len();
            max_lane_rows = max_lane_rows.max(toks.len());
        }
        if total_rows > self.ws.max_tokens {
            return Err(MiniCpm5ModelError::InvalidInput(format!(
                "verify forward total rows {total_rows} exceeds max_batch_tokens {}",
                self.ws.max_tokens
            )));
        }

        self.ensure_attention_scratch_for_shapes(&lane_shapes)?;

        let mut tok_bytes = Vec::with_capacity(total_rows * 4);
        for (lane_idx, (sess, toks)) in lanes.iter_mut().enumerate() {
            for &tok in *toks {
                tok_bytes.extend_from_slice(&tok.to_le_bytes());
            }
            let page_ids = sess.ensure_writable_pages(&self.kv_pool, toks.len())?;
            let mut pt_bytes = Vec::with_capacity(page_ids.len() * 4);
            for &pid in &page_ids {
                pt_bytes.extend_from_slice(&pid.to_le_bytes());
            }
            self.ws.page_table[0].write_range(lane_idx * pt_stride * 4, &pt_bytes)?;
        }
        self.ws.token_ids[0].write_range(0, &tok_bytes)?;

        let use_fused_batch_qkv = max_lane_rows <= MULTIROW_MAX_Q_LEN;
        if use_fused_batch_qkv {
            let mut desc_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
            for lane_idx in 0..num_lanes {
                let w = lanes[lane_idx].1.len();
                let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
                let mut ancestor_masks = [0u32; MULTIROW_MAX_Q_LEN];
                for r in 0..w {
                    depths[r] = r as u32;
                    ancestor_masks[r] = ((1u64 << (r + 1)) - 1) as u32;
                }
                PagedBatchLaneDesc {
                    row_offset: row_offsets[lane_idx] as u32,
                    rows: w as u32,
                    token_base: lane_offsets[lane_idx] as u32,
                    rotary_angle: lane_offsets[lane_idx] as u32,
                    splits: 1,
                    chunk: 0,
                    partial_offset: 0,
                    meta_offset: 0,
                    depths,
                    ancestor_masks,
                }
                .push_words(&mut desc_words);
            }
            let mut desc_bytes = Vec::with_capacity(desc_words.len() * 4);
            for word in desc_words {
                desc_bytes.extend_from_slice(&word.to_le_bytes());
            }
            self.ws.batch_lanes[0].write_range(0, &desc_bytes)?;
        }

        if let Some(ref stream_ref) = self.moe_stream {
            if stream_ref.borrow().poisoned {
                return Err(MiniCpm5ModelError::Io(
                    "MoE stream state poisoned after failed GPU drain".into(),
                ));
            }
        }
        let all_promoted = self.is_fully_promoted_resident();
        let encoder = if all_promoted {
            self.device.encode()?
        } else {
            self.device.encode_plain()?
        };
        let mut guard = StreamForwardGuard::new(
            (!all_promoted)
                .then_some(self.moe_stream.as_ref())
                .flatten(),
            &self.device,
        );

        let encode_result: Result<(), MiniCpm5ModelError> = (|| {
            // 1. Batched embedding gather -> ws.hidden [total_rows, h].
            encode_embed_gather(
                &encoder,
                total_rows,
                self.config.vocab_size,
                h,
                self.weights.embed_tokens.as_embed_weight(),
                &self.ws.token_ids[0],
                &self.ws.hidden,
            )?;

            // 2. Transformer layers.
            let num_layers = self.weights.layers.len();
            let mut input_norm_ready = false;
            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                let fuse_qgate_rope = use_fused_batch_qkv && self.config.use_gated_attention;
                let (q_for_rope, k_for_rope, v_for_rope) = self.encode_layer_qkv_and_split(
                    &encoder,
                    layer,
                    total_rows,
                    fuse_qgate_rope,
                    input_norm_ready,
                )?;

                let q_rotated = if fuse_qgate_rope {
                    encode_rope_qgate_kv_paged_batch(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: max_lane_rows,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_buf,
                        &self.ws.gate_buf,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.batch_lanes[0],
                    )?;
                    &self.ws.q_buf
                } else if use_fused_batch_qkv {
                    encode_rope_qkv_paged_batch_tree(
                        &encoder,
                        self.kv_layout,
                        layer_idx,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: max_lane_rows,
                            num_q_heads: num_q,
                            rotary_dim: hd,
                            theta_base: self.config.rope_theta,
                        },
                        &q_for_rope,
                        &self.ws.q_proj_out,
                        &k_for_rope,
                        &v_for_rope,
                        self.kv_pool.buffer(),
                        &self.ws.page_table[0],
                        &self.ws.batch_lanes[0],
                    )?;
                    &self.ws.q_proj_out
                } else {
                    for lane_idx in 0..num_lanes {
                        let w = lanes[lane_idx].1.len();
                        let row_off = row_offsets[lane_idx];
                        let seq_off = lane_offsets[lane_idx];
                        let q_byte_off = row_off * attn_dim * 4;
                        let q_byte_len = w * attn_dim * 4;
                        let kv_byte_off = row_off * kv_dim * 4;
                        let q_in_view =
                            self.device
                                .buffer_view(&q_for_rope, q_byte_off, q_byte_len)?;
                        let q_out_view =
                            self.device
                                .buffer_view(&self.ws.q_proj_out, q_byte_off, q_byte_len)?;
                        let pt_view = self.device.buffer_view(
                            &self.ws.page_table[0],
                            lane_idx * pt_stride * 4,
                            pt_stride * 4,
                        )?;
                        encode_rope_q(
                            &encoder,
                            &q_in_view,
                            &q_out_view,
                            num_q,
                            hd,
                            w,
                            hd,
                            seq_off,
                            self.config.rope_theta,
                        )?;
                        encode_rope_k_paged(
                            &encoder,
                            self.kv_layout,
                            layer_idx,
                            &k_for_rope,
                            kv_byte_off,
                            self.kv_pool.buffer(),
                            &pt_view,
                            w,
                            seq_off,
                            hd,
                            seq_off,
                            self.config.rope_theta,
                        )?;
                        encode_cache_write_v_paged(
                            &encoder,
                            self.kv_layout,
                            layer_idx,
                            &v_for_rope,
                            kv_byte_off,
                            self.kv_pool.buffer(),
                            &pt_view,
                            w,
                            seq_off,
                        )?;
                    }
                    &self.ws.q_proj_out
                };

                // Causal paged GQA attention into contiguous `ws.attn_out`.
                for (lane_idx, &shape) in lane_shapes.iter().enumerate() {
                    let row_off = row_offsets[lane_idx];
                    let q_byte_off = row_off * attn_dim * 4;
                    let q_byte_len = shape.tokens * attn_dim * 4;
                    let q_view = self.device.buffer_view(q_rotated, q_byte_off, q_byte_len)?;
                    let out_view =
                        self.device
                            .buffer_view(&self.ws.attn_out, q_byte_off, q_byte_len)?;
                    let pt_view = self.device.buffer_view(
                        &self.ws.page_table[0],
                        lane_idx * pt_stride * 4,
                        pt_stride * 4,
                    )?;
                    self.encode_paged_attention(
                        &encoder, layer_idx, shape, &q_view, &pt_view, &out_view,
                    )?;
                }

                // Batched gated attention output + o_proj + residual add.
                self.encode_layer_o_proj_add(&encoder, layer, total_rows, false)?;

                // Batched Post-attention RMSNorm + Dense/MoE MLP + residual add.
                let next_norm = if layer_idx + 1 == num_layers {
                    Some(&self.weights.final_norm)
                } else {
                    None
                };
                input_norm_ready = self.encode_layer_mlp(
                    &encoder,
                    layer_idx,
                    layer,
                    total_rows,
                    next_norm,
                    StepPhase::DecodeOrVerify,
                )?;
            }

            // 3. Final RMSNorm + batched lm_head across ALL verify rows.
            if !input_norm_ready {
                encode_rmsnorm(
                    &encoder,
                    &self.ws.hidden,
                    &self.weights.final_norm,
                    &self.ws.norm_buf,
                    h,
                    total_rows,
                    self.config.rms_norm_eps,
                )?;
            }
            self.encode_linear_proj(
                &encoder,
                &self.weights.lm_head,
                total_rows,
                &self.ws.norm_buf,
                &self.ws.logits_out,
            )?;

            // 4. Caller tail (fused GPU greedy argmax or lossless Leviathan rejection sampling).
            after_logits(&encoder, &self.ws.logits_out, &row_offsets)?;
            Ok(())
        })();

        match encode_result {
            Ok(()) => {
                if let Some(ref stream_ref) = self.moe_stream {
                    if let Err(err) = stream_ref.borrow_mut().drain_pending_prefetch(&self.device) {
                        if all_promoted {
                            let _ = encoder.finish();
                        } else {
                            drop(encoder);
                        }
                        drop(guard);
                        return Err(err);
                    }
                }
                encoder.finish()?;
                guard.disarm();
            }
            Err(err) => {
                if all_promoted {
                    let _ = encoder.finish();
                } else {
                    drop(encoder);
                }
                drop(guard);
                return Err(err);
            }
        }

        for (sess, toks) in lanes.iter_mut() {
            sess.seq_len += toks.len();
        }
        Ok(())
    }

    /// Encode input RMSNorm + Q/K/V projections + optional Q/gate split.
    /// When `defer_qgate_split` is true (and `use_gated_attention` is enabled),
    /// skips `split_qgate` and returns the interleaved `qg` buffer so a fused
    /// `rope_qgate_kv_paged_batch` kernel can split Q/gate and apply RoPE in one launch.
    fn encode_layer_qkv_and_split(
        &self,
        encoder: &Encoder<'_>,
        layer: &crate::weights::MappedLayerWeights,
        rows: usize,
        defer_qgate_split: bool,
        input_norm_ready: bool,
    ) -> Result<(Buffer, Buffer, Buffer), GpuError> {
        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let hd = self.config.head_dim;
        let q_out = self.config.q_proj_out_features();
        let kv_dim = self.config.kv_proj_out_features();
        let q_dst = if self.config.use_gated_attention {
            &self.ws.q_proj_out
        } else {
            &self.ws.q_buf
        };

        // Prefer Apple10 MXU-repacked fused QKV (`q4_gemv_mxu_g64`) on `rows == 1`
        // when present (512B contiguous tiles saturate DRAM BW better than row-major).
        if rows == 1
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_w4a8_mxu()
        {
            if let Some(ref qkv_mxu) = layer.self_attn.qkv_mxu {
                if !input_norm_ready {
                    encode_rmsnorm(
                        encoder,
                        &self.ws.hidden,
                        &layer.input_layernorm,
                        &self.ws.norm_buf,
                        h,
                        1,
                        self.config.rms_norm_eps,
                    )?;
                }
                encode_q4_gemv_mxu(
                    encoder,
                    1,
                    h,
                    &self.ws.norm_buf,
                    qkv_mxu,
                    &self.ws.qkv_out,
                    0,
                    None,
                    MxuEpilogue::F32,
                )?;
                let q_view = self.device.buffer_view(&self.ws.qkv_out, 0, q_out * 4)?;
                let k_view = self
                    .device
                    .buffer_view(&self.ws.qkv_out, q_out * 4, kv_dim * 4)?;
                let v_view =
                    self.device
                        .buffer_view(&self.ws.qkv_out, (q_out + kv_dim) * 4, kv_dim * 4)?;
                if self.config.use_gated_attention && !defer_qgate_split {
                    encode_split_qgate(
                        encoder,
                        &q_view,
                        &self.ws.q_buf,
                        &self.ws.gate_buf,
                        1,
                        num_q,
                        hd,
                    )?;
                    return Ok((self.ws.q_buf.clone(), k_view, v_view));
                }
                return Ok((q_view, k_view, v_view));
            }
        }

        // Fast contiguous factored single-token Q4G64 fused QKV decode (~95% DRAM BW).
        if rows == 1
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_q4_decode_g64()
        {
            if let (
                Some((qo, qi, qp, qs, qb)),
                Some((ko, ki, kp, ks, kb)),
                Some((vo, vi, vp, vs, vb)),
            ) = (
                as_aligned_q4g64(&layer.self_attn.q_proj),
                as_aligned_q4g64(&layer.self_attn.k_proj),
                as_aligned_q4g64(&layer.self_attn.v_proj),
            ) {
                if qi == h && ki == h && vi == h {
                    if !input_norm_ready {
                        encode_rmsnorm(
                            encoder,
                            &self.ws.hidden,
                            &layer.input_layernorm,
                            &self.ws.norm_buf,
                            h,
                            1,
                            self.config.rms_norm_eps,
                        )?;
                    }
                    encode_q4_decode_g64_fused3_f32(
                        encoder,
                        qo,
                        ko,
                        vo,
                        h,
                        &self.ws.norm_buf,
                        qp,
                        qs,
                        qb,
                        q_dst,
                        kp,
                        ks,
                        kb,
                        &self.ws.k_buf,
                        vp,
                        vs,
                        vb,
                        &self.ws.v_buf,
                    )?;
                    if self.config.use_gated_attention && !defer_qgate_split {
                        encode_split_qgate(
                            encoder,
                            &self.ws.q_proj_out,
                            &self.ws.q_buf,
                            &self.ws.gate_buf,
                            1,
                            num_q,
                            hd,
                        )?;
                        return Ok((
                            self.ws.q_buf.clone(),
                            self.ws.k_buf.clone(),
                            self.ws.v_buf.clone(),
                        ));
                    }
                    return Ok((q_dst.clone(), self.ws.k_buf.clone(), self.ws.v_buf.clone()));
                }
            }
        }

        if let Some(ref qkv_mxu) = layer.self_attn.qkv_mxu {
            if self.activation_format != ActivationFormat::Fp32 && encoder.supports_w4a8_mxu() {
                if rows == 1 {
                    if !input_norm_ready {
                        encode_rmsnorm(
                            encoder,
                            &self.ws.hidden,
                            &layer.input_layernorm,
                            &self.ws.norm_buf,
                            h,
                            1,
                            self.config.rms_norm_eps,
                        )?;
                    }
                    encode_q4_gemv_mxu(
                        encoder,
                        1,
                        h,
                        &self.ws.norm_buf,
                        qkv_mxu,
                        &self.ws.qkv_out,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    let q_view = self.device.buffer_view(&self.ws.qkv_out, 0, q_out * 4)?;
                    let k_view =
                        self.device
                            .buffer_view(&self.ws.qkv_out, q_out * 4, kv_dim * 4)?;
                    let v_view = self.device.buffer_view(
                        &self.ws.qkv_out,
                        (q_out + kv_dim) * 4,
                        kv_dim * 4,
                    )?;
                    if self.config.use_gated_attention && !defer_qgate_split {
                        encode_split_qgate(
                            encoder,
                            &q_view,
                            &self.ws.q_buf,
                            &self.ws.gate_buf,
                            1,
                            num_q,
                            hd,
                        )?;
                        return Ok((self.ws.q_buf.clone(), k_view, v_view));
                    }
                    return Ok((q_view, k_view, v_view));
                }

                if self.activation_format.uses_w4a8_prefill() && rows > 16 {
                    encode_rmsnorm_to_i8_g64(
                        encoder,
                        rows,
                        h,
                        self.config.rms_norm_eps,
                        &self.ws.hidden,
                        &layer.input_layernorm,
                        &self.ws.linear_w4a8_codes,
                        &self.ws.linear_w4a8_scales,
                        None,
                    )?;
                    encode_q4_matmul_w4a8_mxu(
                        encoder,
                        rows,
                        h,
                        &self.ws.linear_w4a8_codes,
                        &self.ws.linear_w4a8_scales,
                        qkv_mxu,
                        &self.ws.qkv_out,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                        MxuSchedule::Auto,
                    )?;
                } else if rows <= 4 {
                    if !input_norm_ready {
                        encode_rmsnorm(
                            encoder,
                            &self.ws.hidden,
                            &layer.input_layernorm,
                            &self.ws.norm_buf,
                            h,
                            rows,
                            self.config.rms_norm_eps,
                        )?;
                    }
                    encode_q4_gemv_mxu(
                        encoder,
                        rows,
                        h,
                        &self.ws.norm_buf,
                        qkv_mxu,
                        &self.ws.qkv_out,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                    )?;
                } else {
                    encode_rmsnorm_to_f16_g64(
                        encoder,
                        rows,
                        h,
                        self.config.rms_norm_eps,
                        &self.ws.hidden,
                        &layer.input_layernorm,
                        &self.ws.linear_act_scratch,
                        &self.ws.linear_w4a8_scales,
                        None,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        encoder,
                        rows,
                        h,
                        &self.ws.linear_act_scratch,
                        &self.ws.linear_w4a8_scales,
                        qkv_mxu,
                        &self.ws.qkv_out,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                    )?;
                }
                encode_split3_bf16_to_f32(
                    encoder,
                    rows,
                    [q_out, kv_dim, kv_dim],
                    &self.ws.qkv_out,
                    [q_dst, &self.ws.k_buf, &self.ws.v_buf],
                )?;
                if self.config.use_gated_attention && !defer_qgate_split {
                    encode_split_qgate(
                        encoder,
                        &self.ws.q_proj_out,
                        &self.ws.q_buf,
                        &self.ws.gate_buf,
                        rows,
                        num_q,
                        hd,
                    )?;
                    return Ok((
                        self.ws.q_buf.clone(),
                        self.ws.k_buf.clone(),
                        self.ws.v_buf.clone(),
                    ));
                }
                return Ok((q_dst.clone(), self.ws.k_buf.clone(), self.ws.v_buf.clone()));
            }
        }

        // Standard fallback (non-Q4, non-Apple10, or Fp32 reference mode).
        if !input_norm_ready {
            encode_rmsnorm(
                encoder,
                &self.ws.hidden,
                &layer.input_layernorm,
                &self.ws.norm_buf,
                h,
                rows,
                self.config.rms_norm_eps,
            )?;
        }
        self.encode_linear_proj(
            encoder,
            &layer.self_attn.q_proj,
            rows,
            &self.ws.norm_buf,
            q_dst,
        )?;
        self.encode_linear_proj(
            encoder,
            &layer.self_attn.k_proj,
            rows,
            &self.ws.norm_buf,
            &self.ws.k_buf,
        )?;
        self.encode_linear_proj(
            encoder,
            &layer.self_attn.v_proj,
            rows,
            &self.ws.norm_buf,
            &self.ws.v_buf,
        )?;
        if self.config.use_gated_attention && !defer_qgate_split {
            encode_split_qgate(
                encoder,
                &self.ws.q_proj_out,
                &self.ws.q_buf,
                &self.ws.gate_buf,
                rows,
                num_q,
                hd,
            )?;
            return Ok((
                self.ws.q_buf.clone(),
                self.ws.k_buf.clone(),
                self.ws.v_buf.clone(),
            ));
        }
        Ok((q_dst.clone(), self.ws.k_buf.clone(), self.ws.v_buf.clone()))
    }

    /// Encode optional gated attention output (`attn_out * sigmoid(gate)`), `o_proj`,
    /// and residual add into `ws.hidden`.
    fn encode_layer_o_proj_add(
        &self,
        encoder: &Encoder<'_>,
        layer: &crate::weights::MappedLayerWeights,
        rows: usize,
        gate_already_applied: bool,
    ) -> Result<(), GpuError> {
        let h = self.config.hidden_size;
        let attn_dim = self.config.num_attention_heads * self.config.head_dim;
        let apply_gate = self.config.use_gated_attention && !gate_already_applied;

        // Prefer Apple10 MXU-repacked `o_proj + residual add` (`q4_gemv_mxu_g64_add`)
        // on `rows == 1` when present (~10% faster than row-major on narrow `O=2048`).
        if rows == 1
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_w4a8_mxu()
        {
            if let Some(ref o_mxu) = layer.self_attn.o_proj_mxu {
                let o_in = if apply_gate {
                    encode_mul_sigmoid(
                        encoder,
                        &self.ws.attn_out,
                        &self.ws.gate_buf,
                        &self.ws.q_buf,
                        attn_dim,
                    )?;
                    &self.ws.q_buf
                } else {
                    &self.ws.attn_out
                };
                return encode_q4_gemv_mxu(
                    encoder,
                    1,
                    attn_dim,
                    o_in,
                    o_mxu,
                    &self.ws.hidden,
                    0,
                    None,
                    MxuEpilogue::AddF32,
                );
            }
        }

        // Fast contiguous factored single-token Q4G64 `o_proj + residual add`.
        if rows == 1
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_q4_decode_g64()
        {
            if let Some((oo, oi, op, os, ob)) = as_aligned_q4g64(&layer.self_attn.o_proj) {
                if oo == h && oi == attn_dim {
                    let o_in = if apply_gate {
                        encode_mul_sigmoid(
                            encoder,
                            &self.ws.attn_out,
                            &self.ws.gate_buf,
                            &self.ws.q_buf,
                            attn_dim,
                        )?;
                        &self.ws.q_buf
                    } else {
                        &self.ws.attn_out
                    };
                    return encode_q4_decode_g64_add_f32(
                        encoder,
                        oo,
                        oi,
                        o_in,
                        op,
                        os,
                        ob,
                        &self.ws.hidden,
                    );
                }
            }
        }

        if let Some(ref o_mxu) = layer.self_attn.o_proj_mxu {
            if self.activation_format != ActivationFormat::Fp32 && encoder.supports_w4a8_mxu() {
                if rows <= 4 {
                    let o_in = if apply_gate {
                        encode_mul_sigmoid(
                            encoder,
                            &self.ws.attn_out,
                            &self.ws.gate_buf,
                            &self.ws.q_buf,
                            rows * attn_dim,
                        )?;
                        &self.ws.q_buf
                    } else {
                        &self.ws.attn_out
                    };
                    return encode_q4_gemv_mxu(
                        encoder,
                        rows,
                        attn_dim,
                        o_in,
                        o_mxu,
                        &self.ws.hidden,
                        0,
                        None,
                        MxuEpilogue::AddF32,
                    );
                }

                if self.activation_format.uses_w4a8_prefill() && rows > 16 {
                    if apply_gate {
                        encode_mul_sigmoid_to_i8_g64(
                            encoder,
                            rows,
                            attn_dim,
                            &self.ws.attn_out,
                            &self.ws.gate_buf,
                            &self.ws.linear_w4a8_codes,
                            &self.ws.linear_w4a8_scales,
                        )?;
                        return encode_q4_matmul_w4a8_mxu(
                            encoder,
                            rows,
                            attn_dim,
                            &self.ws.linear_w4a8_codes,
                            &self.ws.linear_w4a8_scales,
                            o_mxu,
                            &self.ws.hidden,
                            0,
                            None,
                            MxuEpilogue::AddF32,
                            MxuSchedule::Auto,
                        );
                    }
                    let i8_act = encode_f32_to_i8_g64_into(
                        encoder,
                        rows,
                        attn_dim,
                        &self.ws.attn_out,
                        &self.ws.linear_w4a8_codes,
                        &self.ws.linear_w4a8_scales,
                    )?;
                    return encode_q4_matmul_w4a8_mxu(
                        encoder,
                        rows,
                        attn_dim,
                        i8_act.codes(),
                        i8_act.scales(),
                        o_mxu,
                        &self.ws.hidden,
                        0,
                        None,
                        MxuEpilogue::AddF32,
                        MxuSchedule::Auto,
                    );
                }

                if apply_gate {
                    encode_mul_sigmoid_to_f16_g64(
                        encoder,
                        rows,
                        attn_dim,
                        &self.ws.attn_out,
                        &self.ws.gate_buf,
                        &self.ws.linear_act_scratch,
                        &self.ws.linear_w4a8_scales,
                    )?;
                    return encode_q4_matmul_w4a16_mxu(
                        encoder,
                        rows,
                        attn_dim,
                        &self.ws.linear_act_scratch,
                        &self.ws.linear_w4a8_scales,
                        o_mxu,
                        &self.ws.hidden,
                        0,
                        None,
                        MxuEpilogue::AddF32,
                    );
                }
                let mxu_act = encode_f32_to_f16_g64_into(
                    encoder,
                    rows,
                    attn_dim,
                    &self.ws.attn_out,
                    &self.ws.linear_act_scratch,
                    &self.ws.linear_w4a8_scales,
                )?;
                return encode_q4_matmul_w4a16_mxu(
                    encoder,
                    rows,
                    attn_dim,
                    mxu_act.half(),
                    mxu_act.scales(),
                    o_mxu,
                    &self.ws.hidden,
                    0,
                    None,
                    MxuEpilogue::AddF32,
                );
            }
        }

        let o_in = if apply_gate {
            encode_mul_sigmoid(
                encoder,
                &self.ws.attn_out,
                &self.ws.gate_buf,
                &self.ws.q_buf,
                rows * attn_dim,
            )?;
            &self.ws.q_buf
        } else {
            &self.ws.attn_out
        };
        self.encode_linear_proj(encoder, &layer.self_attn.o_proj, rows, o_in, &self.ws.o_out)?;
        encode_add(
            encoder,
            &self.ws.hidden,
            &self.ws.o_out,
            &self.ws.hidden,
            rows * h,
        )
    }

    /// Encode MXU-repacked `gate_up + SwiGLU + down` adding directly into `ws.hidden`.
    /// Assumes `ws.norm_buf` (for `rows == 1`), `(linear_act_scratch, linear_w4a8_scales)`
    /// (for W4A16), or `(linear_w4a8_codes, linear_w4a8_scales)` (for W4A8) is already populated.
    #[allow(clippy::too_many_arguments)]
    fn encode_mxu_dense_swiglu_add(
        &self,
        encoder: &Encoder<'_>,
        gu_mxu: &MxuQ4Weight,
        dn_mxu: &MxuQ4Weight,
        inter: usize,
        rows: usize,
        use_w4a8: bool,
    ) -> Result<(), GpuError> {
        let h = self.config.hidden_size;
        if rows == 1 {
            encode_q4_gemv_mxu(
                encoder,
                1,
                h,
                &self.ws.norm_buf,
                gu_mxu,
                &self.ws.mlp_gate_up,
                0,
                None,
                MxuEpilogue::F32,
            )?;
            let gate_view = self
                .device
                .buffer_view(&self.ws.mlp_gate_up, 0, inter * 4)?;
            let up_view = self
                .device
                .buffer_view(&self.ws.mlp_gate_up, inter * 4, inter * 4)?;
            encode_swiglu_mul(encoder, &gate_view, &up_view, &self.ws.mlp_act, inter)?;
            return encode_q4_gemv_mxu(
                encoder,
                1,
                inter,
                &self.ws.mlp_act,
                dn_mxu,
                &self.ws.hidden,
                0,
                None,
                MxuEpilogue::AddF32,
            );
        }
        if rows <= 16 {
            // For narrow intermediates (`inter <= 1024`, e.g. shared experts),
            // `gate_up_swiglu_f16_m16_sk4` launches only `inter/64 <= 16` TGs
            // (under-filling wide GPUs). Use high-occupancy `q4_gemv_mxu_g64_bf16`
            // (`(2*inter/32) * rows` TGs, weights resident in L2/SLC) + fused
            // `swiglu_concat_bf16_to_f16_g64` instead.
            if rows <= 4 && inter <= 1024 {
                encode_q4_gemv_mxu(
                    encoder,
                    rows,
                    h,
                    &self.ws.norm_buf,
                    gu_mxu,
                    &self.ws.mlp_gate_up,
                    0,
                    None,
                    MxuEpilogue::Bf16,
                )?;
                encode_swiglu_concat_bf16_to_f16_g64(
                    encoder,
                    rows,
                    inter,
                    &self.ws.mlp_gate_up,
                    &self.ws.mlp_act_half,
                    &self.ws.mlp_act_scales,
                )?;
            } else {
                encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                    encoder,
                    rows,
                    inter,
                    h,
                    &self.ws.linear_act_scratch,
                    &self.ws.linear_w4a8_scales,
                    gu_mxu,
                    &self.ws.mlp_act_half,
                    &self.ws.mlp_act_scales,
                    inter >= 8192,
                )?;
            }
            return encode_q4_matmul_w4a16_mxu(
                encoder,
                rows,
                inter,
                &self.ws.mlp_act_half,
                &self.ws.mlp_act_scales,
                dn_mxu,
                &self.ws.hidden,
                0,
                None,
                MxuEpilogue::AddF32,
            );
        }
        if use_w4a8 {
            encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                h,
                &self.ws.linear_w4a8_codes,
                &self.ws.linear_w4a8_scales,
                gu_mxu,
                &self.ws.mlp_gate_up,
                0,
                None,
                MxuEpilogue::Bf16,
                MxuSchedule::Auto,
            )?;
            encode_swiglu_concat_bf16_to_i8_g64(
                encoder,
                rows,
                inter,
                &self.ws.mlp_gate_up,
                &self.ws.linear_w4a8_codes,
                &self.ws.linear_w4a8_scales,
            )?;
            return encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                inter,
                &self.ws.linear_w4a8_codes,
                &self.ws.linear_w4a8_scales,
                dn_mxu,
                &self.ws.hidden,
                0,
                None,
                MxuEpilogue::AddF32,
                MxuSchedule::Auto,
            );
        }
        encode_q4_matmul_w4a16_mxu(
            encoder,
            rows,
            h,
            &self.ws.linear_act_scratch,
            &self.ws.linear_w4a8_scales,
            gu_mxu,
            &self.ws.mlp_gate_up,
            0,
            None,
            MxuEpilogue::Bf16,
        )?;
        encode_swiglu_concat_bf16_to_f16_g64(
            encoder,
            rows,
            inter,
            &self.ws.mlp_gate_up,
            &self.ws.mlp_act_half,
            &self.ws.mlp_act_scales,
        )?;
        encode_q4_matmul_w4a16_mxu(
            encoder,
            rows,
            inter,
            &self.ws.mlp_act_half,
            &self.ws.mlp_act_scales,
            dn_mxu,
            &self.ws.hidden,
            0,
            None,
            MxuEpilogue::AddF32,
        )
    }

    fn encode_q4_decode_g64_dense_swiglu_add(
        &self,
        encoder: &Encoder<'_>,
        dense: &MappedDenseMlpWeights,
    ) -> Result<bool, GpuError> {
        let h = self.config.hidden_size;
        if self.activation_format == ActivationFormat::Fp32 || !encoder.supports_q4_decode_g64() {
            return Ok(false);
        }
        if let (
            Some((go, gi, gp, gs, gb)),
            Some((uo, ui, up, us, ub)),
            Some((do_f, di, dp, ds, db)),
        ) = (
            as_aligned_q4g64(&dense.gate_proj),
            as_aligned_q4g64(&dense.up_proj),
            as_aligned_q4g64(&dense.down_proj),
        ) {
            if gi == h && ui == h && go == uo && di == go && do_f == h {
                encode_q4_decode_g64_gate_up_swiglu_f32(
                    encoder,
                    go,
                    h,
                    &self.ws.norm_buf,
                    gp,
                    gs,
                    gb,
                    up,
                    us,
                    ub,
                    &self.ws.mlp_act,
                )?;
                if encoder.supports_w4a8_mxu() {
                    if let Some(ref dn_mxu) = dense.down_mxu {
                        encode_q4_gemv_mxu(
                            encoder,
                            1,
                            di,
                            &self.ws.mlp_act,
                            dn_mxu,
                            &self.ws.hidden,
                            0,
                            None,
                            MxuEpilogue::AddF32,
                        )?;
                        return Ok(true);
                    }
                }
                encode_q4_decode_g64_add_f32(
                    encoder,
                    h,
                    di,
                    &self.ws.mlp_act,
                    dp,
                    ds,
                    db,
                    &self.ws.hidden,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn encode_layer_mlp(
        &self,
        encoder: &Encoder<'_>,
        model_layer: usize,
        layer: &crate::weights::MappedLayerWeights,
        rows: usize,
        next_norm_weight: Option<&Buffer>,
        phase: StepPhase,
    ) -> Result<bool, MiniCpm5ModelError> {
        let h = self.config.hidden_size;
        let can_mxu =
            self.activation_format != ActivationFormat::Fp32 && encoder.supports_w4a8_mxu();

        // MLP (Dense Layer 0 or Sparse MoE Layers 1..N-1).
        match &layer.mlp {
            MappedMlpWeights::Dense(dense) => {
                let (inter, _) = dense.gate_proj.shape();
                if rows == 1
                    && self.activation_format != ActivationFormat::Fp32
                    && encoder.supports_q4_decode_g64()
                {
                    encode_rmsnorm(
                        encoder,
                        &self.ws.hidden,
                        &layer.post_attention_layernorm,
                        &self.ws.norm_buf,
                        h,
                        1,
                        self.config.rms_norm_eps,
                    )?;
                    if self.encode_q4_decode_g64_dense_swiglu_add(encoder, dense)? {
                        return Ok(false);
                    }
                    self.encode_dense_swiglu(
                        encoder,
                        dense,
                        1,
                        &self.ws.norm_buf,
                        &self.ws.mlp_out,
                    )?;
                    encode_add(
                        encoder,
                        &self.ws.hidden,
                        &self.ws.mlp_out,
                        &self.ws.hidden,
                        h,
                    )?;
                    return Ok(false);
                }
                if can_mxu && inter.is_multiple_of(64) {
                    if let (Some(ref gu_mxu), Some(ref dn_mxu)) =
                        (&dense.gate_up_mxu, &dense.down_mxu)
                    {
                        let use_w4a8 = self.activation_format.uses_w4a8_prefill() && rows > 16;
                        if rows == 1 || (rows <= 4 && inter <= 1024) {
                            encode_rmsnorm(
                                encoder,
                                &self.ws.hidden,
                                &layer.post_attention_layernorm,
                                &self.ws.norm_buf,
                                h,
                                rows,
                                self.config.rms_norm_eps,
                            )?;
                        } else if use_w4a8 {
                            encode_rmsnorm_to_i8_g64(
                                encoder,
                                rows,
                                h,
                                self.config.rms_norm_eps,
                                &self.ws.hidden,
                                &layer.post_attention_layernorm,
                                &self.ws.linear_w4a8_codes,
                                &self.ws.linear_w4a8_scales,
                                None,
                            )?;
                        } else {
                            encode_rmsnorm_to_f16_g64(
                                encoder,
                                rows,
                                h,
                                self.config.rms_norm_eps,
                                &self.ws.hidden,
                                &layer.post_attention_layernorm,
                                &self.ws.linear_act_scratch,
                                &self.ws.linear_w4a8_scales,
                                None,
                            )?;
                        }
                        self.encode_mxu_dense_swiglu_add(
                            encoder, gu_mxu, dn_mxu, inter, rows, use_w4a8,
                        )?;
                        return Ok(false);
                    }
                }
                encode_rmsnorm(
                    encoder,
                    &self.ws.hidden,
                    &layer.post_attention_layernorm,
                    &self.ws.norm_buf,
                    h,
                    rows,
                    self.config.rms_norm_eps,
                )?;
                self.encode_dense_swiglu(
                    encoder,
                    dense,
                    rows,
                    &self.ws.norm_buf,
                    &self.ws.mlp_out,
                )?;
                encode_add(
                    encoder,
                    &self.ws.hidden,
                    &self.ws.mlp_out,
                    &self.ws.hidden,
                    rows * h,
                )?;
                Ok(false)
            }
            MappedMlpWeights::Moe(moe) => {
                if let Some(ref stream_ref) = self.moe_stream {
                    let pool_index = stream_ref
                        .borrow()
                        .model_layer_to_pool
                        .get(model_layer)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            MiniCpm5ModelError::InvalidInput(format!(
                                "missing MoE pool mapping for layer {model_layer}"
                            ))
                        })?;
                    let is_promoted = {
                        let mut st = stream_ref.borrow_mut();
                        if let Some(pf) = st.pending_prefetch.take() {
                            let pf_idx = pf.pool_index;
                            let pf_loads = pf.loads;
                            if let Err(err) = pf.submission.wait_until_completed() {
                                st.caches[pf_idx].rollback_unverified_pairs(&pf_loads);
                                #[cfg(test)]
                                {
                                    st.lookahead_rollbacks += 1;
                                }
                                return Err(MiniCpm5ModelError::Io(err.to_string()));
                            }
                            if let Err(err) = normalize_affine_meta_for_loads(
                                &st.disk_index[pf_idx],
                                st.pool.layer(pf_idx).expect("valid pool_index"),
                                &st.meta_files,
                                &pf_loads,
                            ) {
                                st.caches[pf_idx].rollback_unverified_pairs(&pf_loads);
                                #[cfg(test)]
                                {
                                    st.lookahead_rollbacks += 1;
                                }
                                return Err(err);
                            }
                            st.verify_and_promote_layer(&self.device, pf_idx);
                        }
                        st.promoted_resident[pool_index]
                    };
                    if is_promoted {
                        let st = stream_ref.borrow();
                        let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                        let w13 = layer_pool.w13_split_view()?;
                        let w2 = layer_pool.w2_view();
                        let slot_count = layer_pool.slot_count();
                        return self.encode_moe_resident_inner(
                            encoder,
                            layer,
                            moe,
                            rows,
                            next_norm_weight,
                            w13,
                            w2,
                            slot_count,
                        );
                    }
                    return self.encode_moe_streamed_layer(
                        encoder,
                        model_layer,
                        pool_index,
                        layer,
                        moe,
                        rows,
                        next_norm_weight,
                        phase,
                    );
                }

                if moe.routed_experts_placeholder {
                    return Err(MiniCpm5ModelError::InvalidInput(
                        "cannot dispatch resident MoE kernels against placeholder routed-expert buffers".into(),
                    ));
                }
                let w13 = moe.split_w13()?;
                let w2 = moe.down_proj.as_moe_w2();
                self.encode_moe_resident_inner(
                    encoder,
                    layer,
                    moe,
                    rows,
                    next_norm_weight,
                    w13,
                    w2,
                    self.config.n_routed_experts,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_resident_inner(
        &self,
        encoder: &Encoder<'_>,
        layer: &crate::weights::MappedLayerWeights,
        moe: &crate::weights::MappedMoeWeights,
        rows: usize,
        next_norm_weight: Option<&Buffer>,
        w13: MoeW13Weights<'_>,
        w2: MoeExpertWeights<'_>,
        expert_count: usize,
    ) -> Result<bool, MiniCpm5ModelError> {
        let h = self.config.hidden_size;
        let can_mxu =
            self.activation_format != ActivationFormat::Fp32 && encoder.supports_w4a8_mxu();
        let moe_ws_ref = self
            .ws
            .moe_ws
            .as_ref()
            .ok_or_else(|| MiniCpm5ModelError::InvalidInput("missing MoE workspace".into()))?;
        let moe_ws = moe_ws_ref.borrow();

        // Single-token decode piggyback: when the shared expert is Q4G64
        // with the same intermediate width as routed experts, fold it as
        // slice `group.y == top_k` of routed `w13`/`w2`/`combine` directly
        // (eliminating 2 standalone shared-expert dispatches per MoE layer).
        let piggyback_shared = if rows == 1 && self.activation_format != ActivationFormat::Fp32 {
            moe.shared_experts
                .as_ref()
                .and_then(|s| as_shared_q4_p4(s, h, self.config.moe_intermediate_size))
                .filter(|&shared_w| {
                    can_piggyback_moe_shared_q4_r1(
                        encoder,
                        w13,
                        w2,
                        shared_w,
                        &moe_ws,
                        expert_count,
                        self.config.num_experts_per_tok,
                        h,
                        self.config.moe_intermediate_size,
                    )
                })
        } else {
            None
        };

        // Compute post-attention RMSNorm (+ optional F16/I8 prep) and run
        // standalone shared experts when not piggybacked into routed MoE,
        // keeping `ws.norm_buf` intact for Router + Routed MoE.
        let mut shared_done = piggyback_shared.is_some();
        if piggyback_shared.is_some() {
            encode_rmsnorm(
                encoder,
                &self.ws.hidden,
                &layer.post_attention_layernorm,
                &self.ws.norm_buf,
                h,
                1,
                self.config.rms_norm_eps,
            )?;
        } else {
            shared_done = self.encode_shared_expert_fast(
                encoder,
                layer,
                moe.shared_experts.as_ref(),
                rows,
                can_mxu,
            )?;
        }
        if !shared_done {
            encode_rmsnorm(
                encoder,
                &self.ws.hidden,
                &layer.post_attention_layernorm,
                &self.ws.norm_buf,
                h,
                rows,
                self.config.rms_norm_eps,
            )?;
        }

        // Router logits: `[rows, n_routed_experts]`.
        self.encode_linear_proj(
            encoder,
            &moe.router_weight,
            rows,
            &self.ws.norm_buf,
            &self.ws.router_logits,
        )?;

        // Fuse routed MoE top-k combine directly into `ws.hidden`
        // (`hidden += sum(expert_y)`), and when `next_norm_weight` is provided
        // (and no trailing fallback shared-expert pass remains) also fuse the
        // subsequent layer/final RMSNorm into `ws.norm_buf`!
        let can_fuse_next_norm = shared_done || moe.shared_experts.is_none();
        let (epilogue, fused_next_norm) = match next_norm_weight.filter(|_| can_fuse_next_norm) {
            Some(w) => (
                MoeCombineEpilogue::ResidualAddRmsNorm {
                    residual: &self.ws.hidden,
                    weight: w,
                    norm_out: &self.ws.norm_buf,
                    eps: self.config.rms_norm_eps,
                },
                true,
            ),
            None => (MoeCombineEpilogue::ResidualAdd(&self.ws.hidden), false),
        };
        let both_q4 = w13_is_q4(w13) && matches!(w2, MoeExpertWeights::Affine { bits: 4, .. });
        let min_w4a8_moe_batch = if h >= 512 { 128 } else { 16 };
        let can_tensor_shape = both_q4
            && encoder.supports_split_moe()
            && self.config.moe_intermediate_size.is_multiple_of(64)
            && h.is_multiple_of(64);
        let use_w4a8_moe = self.activation_format.uses_w4a8_prefill()
            && rows >= min_w4a8_moe_batch
            && can_tensor_shape
            && encoder.supports_w4a8_tensor_matmul()
            && self.ws.moe_tensor_scratch.is_some();
        let use_fp16_tensor_moe = self.activation_format != ActivationFormat::Fp32
            && can_tensor_shape
            && self.ws.moe_tensor_scratch.is_some();

        let max_indirect_gemv_rows = if use_fp16_tensor_moe {
            8
        } else {
            MAX_MOE_INDIRECT_GEMV_TOKENS
        };
        if let Some(shared_w) = piggyback_shared {
            encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue(
                encoder,
                &self.ws.router_logits,
                Some(&moe.e_score_correction_bias),
                MoeScoringKind::Sigmoid,
                self.config.routed_scaling_factor,
                self.config.norm_topk_prob,
                &self.ws.norm_buf,
                w13,
                w2,
                shared_w,
                &moe_ws,
                expert_count,
                self.config.num_experts_per_tok,
                h,
                self.config.moe_intermediate_size,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        } else if rows <= max_indirect_gemv_rows {
            encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                encoder,
                &self.ws.router_logits,
                Some(&moe.e_score_correction_bias),
                MoeScoringKind::Sigmoid,
                self.config.routed_scaling_factor,
                self.config.norm_topk_prob,
                &self.ws.norm_buf,
                w13,
                w2,
                &moe_ws,
                rows,
                expert_count,
                self.config.num_experts_per_tok,
                h,
                self.config.moe_intermediate_size,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        } else if use_w4a8_moe {
            let tensor_scratch = self
                .ws
                .moe_tensor_scratch
                .as_ref()
                .expect("checked moe_tensor_scratch");
            encode_moe_route_topk(
                encoder,
                &self.ws.router_logits,
                Some(&moe.e_score_correction_bias),
                &moe_ws.topk_ids,
                &moe_ws.topk_weights,
                rows,
                expert_count,
                self.config.num_experts_per_tok,
                MoeScoringKind::Sigmoid,
                self.config.routed_scaling_factor,
                self.config.norm_topk_prob,
            )?;
            encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                encoder,
                &self.ws.norm_buf,
                w13,
                w2,
                &moe_ws,
                tensor_scratch,
                rows,
                expert_count,
                self.config.num_experts_per_tok,
                h,
                self.config.moe_intermediate_size,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        } else if use_fp16_tensor_moe {
            let tensor_scratch = self
                .ws
                .moe_tensor_scratch
                .as_ref()
                .expect("checked moe_tensor_scratch");
            encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                encoder,
                &self.ws.router_logits,
                Some(&moe.e_score_correction_bias),
                MoeScoringKind::Sigmoid,
                self.config.routed_scaling_factor,
                self.config.norm_topk_prob,
                &self.ws.norm_buf,
                None,
                w13,
                w2,
                &moe_ws,
                tensor_scratch,
                rows,
                expert_count,
                self.config.num_experts_per_tok,
                h,
                self.config.moe_intermediate_size,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        } else {
            encode_moe_route_topk(
                encoder,
                &self.ws.router_logits,
                Some(&moe.e_score_correction_bias),
                &moe_ws.topk_ids,
                &moe_ws.topk_weights,
                rows,
                expert_count,
                self.config.num_experts_per_tok,
                MoeScoringKind::Sigmoid,
                self.config.routed_scaling_factor,
                self.config.norm_topk_prob,
            )?;
            encode_moe_bucketed_gemm_w13_with_epilogue(
                encoder,
                &self.ws.norm_buf,
                w13,
                w2,
                &moe_ws,
                rows,
                expert_count,
                self.config.num_experts_per_tok,
                h,
                self.config.moe_intermediate_size,
                MoeActivationKind::SwiGlu,
                epilogue,
            )?;
        }

        // Fallback shared expert when fast Q4G64/MXU path was ineligible.
        if !shared_done {
            if let Some(ref shared) = moe.shared_experts {
                self.encode_dense_swiglu(
                    encoder,
                    shared,
                    rows,
                    &self.ws.norm_buf,
                    &self.ws.shared_out,
                )?;
                encode_add(
                    encoder,
                    &self.ws.hidden,
                    &self.ws.shared_out,
                    &self.ws.hidden,
                    rows * h,
                )?;
            }
        }
        Ok(fused_next_norm)
    }

    fn encode_shared_expert_fast(
        &self,
        encoder: &Encoder<'_>,
        layer: &crate::weights::MappedLayerWeights,
        shared_opt: Option<&MappedDenseMlpWeights>,
        rows: usize,
        can_mxu: bool,
    ) -> Result<bool, GpuError> {
        let h = self.config.hidden_size;
        let Some(shared) = shared_opt else {
            return Ok(false);
        };
        if rows == 1
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_q4_decode_g64()
        {
            encode_rmsnorm(
                encoder,
                &self.ws.hidden,
                &layer.post_attention_layernorm,
                &self.ws.norm_buf,
                h,
                1,
                self.config.rms_norm_eps,
            )?;
            if self.encode_q4_decode_g64_dense_swiglu_add(encoder, shared)? {
                return Ok(true);
            }
        }
        if can_mxu {
            let (si, _) = shared.gate_proj.shape();
            if si.is_multiple_of(64) {
                if let (Some(ref gu_mxu), Some(ref dn_mxu)) =
                    (&shared.gate_up_mxu, &shared.down_mxu)
                {
                    let use_w4a8 = self.activation_format.uses_w4a8_prefill() && rows > 16;
                    if rows == 1 || (rows <= 4 && si <= 1024) {
                        encode_rmsnorm(
                            encoder,
                            &self.ws.hidden,
                            &layer.post_attention_layernorm,
                            &self.ws.norm_buf,
                            h,
                            rows,
                            self.config.rms_norm_eps,
                        )?;
                    } else if use_w4a8 {
                        encode_rmsnorm_to_i8_g64(
                            encoder,
                            rows,
                            h,
                            self.config.rms_norm_eps,
                            &self.ws.hidden,
                            &layer.post_attention_layernorm,
                            &self.ws.linear_w4a8_codes,
                            &self.ws.linear_w4a8_scales,
                            Some(&self.ws.norm_buf),
                        )?;
                    } else {
                        encode_rmsnorm_to_f16_g64(
                            encoder,
                            rows,
                            h,
                            self.config.rms_norm_eps,
                            &self.ws.hidden,
                            &layer.post_attention_layernorm,
                            &self.ws.linear_act_scratch,
                            &self.ws.linear_w4a8_scales,
                            Some(&self.ws.norm_buf),
                        )?;
                    }
                    self.encode_mxu_dense_swiglu_add(encoder, gu_mxu, dn_mxu, si, rows, use_w4a8)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_wave_dispatch(
        &self,
        encoder: &Encoder<'_>,
        wave_topk_buf: &Buffer,
        w13: MoeW13Weights<'_>,
        w2: MoeExpertWeights<'_>,
        moe_ws: &MoeGroupedWorkspace,
        rows: usize,
        slot_count: usize,
        wave_assign: usize,
        use_w4a8_moe: bool,
        use_fp16_tensor_moe: bool,
        max_indirect_gemv_rows: usize,
    ) -> Result<bool, GpuError> {
        let h = self.config.hidden_size;
        let top_k = self.config.num_experts_per_tok;
        let moe_inter = self.config.moe_intermediate_size;
        if rows <= max_indirect_gemv_rows {
            encode_moe_indirect_gemv_w13_wave(
                encoder,
                wave_topk_buf,
                &self.ws.norm_buf,
                w13,
                w2,
                moe_ws,
                rows,
                slot_count,
                top_k,
                wave_assign,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
            )
        } else if use_w4a8_moe {
            let tensor_scratch = self
                .ws
                .moe_tensor_scratch
                .as_ref()
                .expect("checked moe_tensor_scratch");
            encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
                encoder,
                wave_topk_buf,
                &self.ws.norm_buf,
                w13,
                w2,
                moe_ws,
                tensor_scratch,
                rows,
                slot_count,
                top_k,
                wave_assign,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
            )
        } else if use_fp16_tensor_moe {
            let tensor_scratch = self
                .ws
                .moe_tensor_scratch
                .as_ref()
                .expect("checked moe_tensor_scratch");
            encode_moe_bucketed_gemm_tensor_w13_wave_with_options(
                encoder,
                wave_topk_buf,
                &self.ws.norm_buf,
                None,
                w13,
                w2,
                moe_ws,
                tensor_scratch,
                rows,
                slot_count,
                top_k,
                wave_assign,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
                MoeTensorDispatchOptions {
                    logical_num_experts: Some(self.config.n_routed_experts),
                    allow_only_m16_up_to_63: false,
                    chained_counters: None,
                },
            )
        } else {
            encode_moe_bucketed_gemm_w13_wave(
                encoder,
                wave_topk_buf,
                &self.ws.norm_buf,
                w13,
                w2,
                moe_ws,
                rows,
                slot_count,
                top_k,
                wave_assign,
                h,
                moe_inter,
                MoeActivationKind::SwiGlu,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_streamed_layer(
        &self,
        encoder: &Encoder<'_>,
        model_layer: usize,
        pool_index: usize,
        layer: &crate::weights::MappedLayerWeights,
        moe: &crate::weights::MappedMoeWeights,
        rows: usize,
        next_norm_weight: Option<&Buffer>,
        phase: StepPhase,
    ) -> Result<bool, MiniCpm5ModelError> {
        let h = self.config.hidden_size;
        let top_k = self.config.num_experts_per_tok;
        let num_experts = self.config.n_routed_experts;
        let moe_inter = self.config.moe_intermediate_size;
        let total_assign = rows * top_k;
        let can_mxu =
            self.activation_format != ActivationFormat::Fp32 && encoder.supports_w4a8_mxu();
        let stream_ref = self.moe_stream.as_ref().expect("streamed state present");
        let moe_ws_ref = self
            .ws
            .moe_ws
            .as_ref()
            .ok_or_else(|| MiniCpm5ModelError::InvalidInput("missing MoE workspace".into()))?;

        // 1. Compute post-attention RMSNorm + Layer l router logits & top-k.
        encode_rmsnorm(
            encoder,
            &self.ws.hidden,
            &layer.post_attention_layernorm,
            &self.ws.norm_buf,
            h,
            rows,
            self.config.rms_norm_eps,
        )?;
        self.encode_linear_proj(
            encoder,
            &moe.router_weight,
            rows,
            &self.ws.norm_buf,
            &self.ws.router_logits,
        )?;
        {
            let moe_ws = moe_ws_ref.borrow();
            encode_moe_route_topk(
                encoder,
                &self.ws.router_logits,
                Some(&moe.e_score_correction_bias),
                &moe_ws.topk_ids,
                &moe_ws.topk_weights,
                rows,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                self.config.routed_scaling_factor,
                self.config.norm_topk_prob,
            )?;
        }

        // 2. Opportunistic L -> L+1 prefill router lookahead inside Layer l's router flush.
        let mut lookahead_target: Option<usize> = None;
        {
            let mut st = stream_ref.borrow_mut();
            let next_pool_opt = st
                .model_layer_to_pool
                .get(model_layer + 1)
                .copied()
                .flatten();
            let eligible = rows > MAX_MOE_INDIRECT_GEMV_TOKENS
                && !st.is_pread
                && st.lookahead_enabled()
                && st.pending_prefetch.is_none()
                && matches!(
                    phase,
                    StepPhase::IntermediatePrefillScan | StepPhase::FinalPrefillChunk
                )
                && next_pool_opt
                    .is_some_and(|n| n != pool_index && !st.caches[n].is_fully_resident());
            if eligible {
                let next_pool_idx = next_pool_opt.expect("checked Some");
                if let MappedMlpWeights::Moe(ref next_moe) =
                    self.weights.layers[model_layer + 1].mlp
                {
                    let (la_logits, la_ids, la_weights) = st
                        .stream_ws
                        .ensure_lookahead_scratch(&self.device, num_experts)?;
                    self.encode_linear_proj(
                        encoder,
                        &next_moe.router_weight,
                        rows,
                        &self.ws.norm_buf,
                        la_logits,
                    )?;
                    encode_moe_route_topk(
                        encoder,
                        la_logits,
                        Some(&next_moe.e_score_correction_bias),
                        la_ids,
                        la_weights,
                        rows,
                        num_experts,
                        top_k,
                        MoeScoringKind::Sigmoid,
                        self.config.routed_scaling_factor,
                        self.config.norm_topk_prob,
                    )?;
                    lookahead_target = Some(next_pool_idx);
                }
            }
        }

        // 3. Flush router (+ optional lookahead router) once and advance completed epochs.
        {
            let mut st = stream_ref.borrow_mut();
            let ep = st.pool.fence_mut().next_epoch();
            st.pool.fence().signal_gpu_epoch(encoder, ep)?;
        }
        let flush_start = Instant::now();
        encoder.flush_and_wait()?;
        let router_flush_elapsed = flush_start.elapsed().as_secs_f64();

        let mut st = stream_ref.borrow_mut();
        if rows > MAX_MOE_INDIRECT_GEMV_TOKENS {
            st.record_gpu_wave_time(router_flush_elapsed);
        }
        st.advance_all_completed_epochs();

        // Read Layer l routed expert IDs.
        let raw_topk = moe_ws_ref
            .borrow()
            .topk_ids
            .read_range(0, total_assign * 4)?;
        st.topk_scratch.clear();
        for &c in raw_topk.as_chunks::<4>().0 {
            st.topk_scratch.push(u32::from_le_bytes(c));
        }

        // Plan execution waves for Layer l.
        let wave_base_epoch = st.pool.fence_mut().next_epoch();
        let waves = {
            let st_ref = &mut *st;
            st_ref.caches[pool_index].plan_step_waves_with_phase(
                &st_ref.topk_scratch[..total_assign],
                rows,
                top_k,
                wave_base_epoch,
                phase,
            )?
        };
        for _ in 1..waves.len() {
            let _ = st.pool.fence_mut().next_epoch();
        }
        #[cfg(test)]
        {
            st.last_wave_count = waves.len();
        }
        if waves.is_empty() {
            return Ok(false);
        }

        let slot_count = st
            .pool
            .layer(pool_index)
            .expect("valid pool_index")
            .slot_count();
        let (both_q4, min_w4a8_moe_batch) = {
            let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
            let w13_q4 = w13_is_q4(layer_pool.w13_split_view()?);
            let w2_q4 = matches!(
                layer_pool.w2_view(),
                MoeExpertWeights::Affine { bits: 4, .. }
            );
            (w13_q4 && w2_q4, if h >= 512 { 128 } else { 16 })
        };
        let can_tensor_shape = both_q4
            && encoder.supports_split_moe()
            && moe_inter.is_multiple_of(64)
            && h.is_multiple_of(64);
        let use_w4a8_moe = self.activation_format.uses_w4a8_prefill()
            && rows >= min_w4a8_moe_batch
            && can_tensor_shape
            && encoder.supports_w4a8_tensor_matmul()
            && self.ws.moe_tensor_scratch.is_some();
        let use_fp16_tensor_moe = self.activation_format != ActivationFormat::Fp32
            && can_tensor_shape
            && self.ws.moe_tensor_scratch.is_some();
        let max_indirect_gemv_rows = if use_fp16_tensor_moe {
            8
        } else {
            MAX_MOE_INDIRECT_GEMV_TOKENS
        };

        // Helper closure: launch speculative L -> L+1 lookahead DMA into unpinned
        // Probation slots while Layer l executes (skipped when tail loads compete for NVMe).
        let launch_lookahead = |st: &mut MiniCpm5MoeStreamState| -> Result<(), MiniCpm5ModelError> {
            let Some(next_pool_idx) = lookahead_target else {
                return Ok(());
            };
            if st.pending_prefetch.is_some() || st.caches[next_pool_idx].is_fully_resident() {
                return Ok(());
            }
            let Some((_, la_ids, _)) = st.stream_ws.lookahead_buffers() else {
                return Ok(());
            };
            let raw_la = la_ids.read_range(0, total_assign * 4)?;
            st.lookahead_topk_scratch.clear();
            let mut counts = vec![0usize; num_experts];
            for &c in raw_la.as_chunks::<4>().0 {
                let eid = u32::from_le_bytes(c);
                st.lookahead_topk_scratch.push(eid);
                if (eid as usize) < num_experts {
                    counts[eid as usize] += 1;
                }
            }
            let mut ranked: Vec<(usize, u32)> = counts
                .into_iter()
                .enumerate()
                .filter_map(|(eid, cnt)| (cnt > 0).then_some((cnt, eid as u32)))
                .collect();
            ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let candidates: Vec<u32> = ranked.into_iter().map(|(_, eid)| eid).collect();

            let next_slot_count = st.caches[next_pool_idx].slot_count();
            let next_pinned = st.caches[next_pool_idx].pinned_slot_count();
            let unpinned_prob = next_slot_count.saturating_sub(next_pinned);
            let next_b = st.disk_index[next_pool_idx].bytes_per_expert.max(1);
            let k_prefetch = if st.gpu_wave_ewma_secs > 0.0 {
                let shadow = ((st.gpu_wave_ewma_secs * ASSUMED_NVME_BANDWIDTH_BYTES_PER_SEC)
                    / (next_b as f64))
                    .floor() as usize;
                shadow.min(unpinned_prob)
            } else {
                unpinned_prob.min(top_k)
            };
            let claim = st.caches[next_pool_idx].claim_lookahead_probation(&candidates, k_prefetch);
            if claim.loads.is_empty() {
                return Ok(());
            }
            #[cfg(test)]
            let inject_la_fault = if st.fault_next_lookahead_io {
                st.fault_next_lookahead_io = false;
                true
            } else {
                false
            };
            #[cfg(not(test))]
            let inject_la_fault = false;

            if inject_la_fault {
                st.caches[next_pool_idx].rollback_unverified_pairs(&claim.loads);
                #[cfg(test)]
                {
                    st.lookahead_rollbacks += 1;
                }
                return Ok(());
            }
            let next_pool = st.pool.layer(next_pool_idx).expect("valid pool_index");
            if let Ok(ops) =
                build_loads_dma_ops(&st.disk_index[next_pool_idx], next_pool, &claim.loads)
            {
                match st.transport.submit_batch(&ops, None, None) {
                    Ok(sub) => {
                        #[cfg(test)]
                        {
                            st.lookahead_submissions += 1;
                        }
                        st.pending_prefetch = Some(PendingPrefetch {
                            pool_index: next_pool_idx,
                            loads: claim.loads,
                            submission: sub,
                        });
                    }
                    Err(_) => {
                        st.caches[next_pool_idx].rollback_unverified_pairs(&claim.loads);
                        #[cfg(test)]
                        {
                            st.lookahead_rollbacks += 1;
                        }
                    }
                }
            } else {
                st.caches[next_pool_idx].rollback_unverified_pairs(&claim.loads);
            }
            Ok(())
        };

        // 4. 100%-hit single-wave fast path (including disjoint Identity-Slot tail completion):
        //    every expert in `waves[0].active_pairs` is already resident; any entries in
        //    `waves[0].loads` are strictly unused piggybacked tail experts overlapping Wave 0.
        let is_100pct_hit = waves.len() == 1
            && waves[0].loads.iter().all(|&(load_eid, _)| {
                !waves[0]
                    .active_pairs
                    .iter()
                    .any(|&(act_eid, _)| act_eid == load_eid)
            });
        if is_100pct_hit {
            let tail_loads = &waves[0].loads;
            let tail_io_sub = if !tail_loads.is_empty() && !st.is_pread {
                let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                let ops =
                    match build_loads_dma_ops(&st.disk_index[pool_index], layer_pool, tail_loads) {
                        Ok(ops) => ops,
                        Err(err) => {
                            st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                            return Err(err);
                        }
                    };
                let wait_fence = if waves[0].requires_fence_before_load {
                    st.pool.fence().io_wait_fence(waves[0].wait_epoch)
                } else {
                    None
                };
                match st.transport.submit_batch(&ops, wait_fence, None) {
                    Ok(sub) => Some(InFlightIoGuard::new(sub)),
                    Err(err) => {
                        st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                        return Err(err.into());
                    }
                }
            } else {
                None
            };

            if tail_loads.is_empty() {
                if let Err(err) = launch_lookahead(&mut st) {
                    drop(tail_io_sub);
                    return Err(err);
                }
            }

            let wave0_res: Result<bool, MiniCpm5ModelError> = (|| {
                let (slot_ids, wave_assign) =
                    waves[0].remap_topk_ids(&st.topk_scratch[..total_assign], num_experts);
                if slot_ids.len() != total_assign
                    || wave_assign != total_assign
                    || slot_ids.contains(&SLOT_ABSENT)
                {
                    return Err(MiniCpm5ModelError::InvalidInput(
                        "100%-hit wave remap produced absent slot".into(),
                    ));
                }

                // 4a. M == 1 Q4G64 shared-expert piggyback (CPU-preplanned metadata).
                if rows == 1 && self.activation_format != ActivationFormat::Fp32 {
                    let maybe_shared = moe
                        .shared_experts
                        .as_ref()
                        .and_then(|s| as_shared_q4_p4(s, h, moe_inter));
                    if let Some(shared_w) = maybe_shared {
                        let can_piggy = {
                            let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                            let w13 = layer_pool.w13_split_view()?;
                            let w2 = layer_pool.w2_view();
                            let moe_ws = moe_ws_ref.borrow();
                            can_piggyback_moe_shared_q4_r1(
                                encoder, w13, w2, shared_w, &moe_ws, slot_count, top_k, h,
                                moe_inter,
                            )
                        };
                        if can_piggy && slot_ids.len() == top_k && !slot_ids.contains(&SLOT_ABSENT)
                        {
                            let raw_w =
                                moe_ws_ref.borrow().topk_weights.read_range(0, top_k * 4)?;
                            st.topk_weights_scratch.clear();
                            for &c in raw_w.as_chunks::<4>().0 {
                                st.topk_weights_scratch.push(f32::from_le_bytes(c));
                            }
                            let (epilogue, fused_next_norm) = match next_norm_weight {
                                Some(w) => (
                                    MoeCombineEpilogue::ResidualAddRmsNorm {
                                        residual: &self.ws.hidden,
                                        weight: w,
                                        norm_out: &self.ws.norm_buf,
                                        eps: self.config.rms_norm_eps,
                                    },
                                    true,
                                ),
                                None => (MoeCombineEpilogue::ResidualAdd(&self.ws.hidden), false),
                            };
                            let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                            let w13 = layer_pool.w13_split_view()?;
                            let w2 = layer_pool.w2_view();
                            let mut moe_ws_mut = moe_ws_ref.borrow_mut();
                            encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                                encoder,
                                &self.ws.norm_buf,
                                w13,
                                w2,
                                shared_w,
                                &mut moe_ws_mut,
                                &slot_ids,
                                &st.topk_weights_scratch[..top_k],
                                None,
                                slot_count,
                                top_k,
                                h,
                                moe_inter,
                                MoeActivationKind::SwiGlu,
                                Some(epilogue),
                            )?;
                            st.pool
                                .fence()
                                .signal_gpu_epoch(encoder, waves[0].wave_epoch)?;
                            #[cfg(test)]
                            {
                                st.preplanned_shared_r1_hits += 1;
                            }
                            return Ok(fused_next_norm);
                        }
                    }
                }

                // 4b. General 100%-hit single wave (zero scatter, zero separate combine).
                let shared_done = self.encode_shared_expert_fast(
                    encoder,
                    layer,
                    moe.shared_experts.as_ref(),
                    rows,
                    can_mxu,
                )?;
                let can_fuse_next_norm = shared_done || moe.shared_experts.is_none();
                let (epilogue, fused_next_norm) =
                    match next_norm_weight.filter(|_| can_fuse_next_norm) {
                        Some(w) => (
                            MoeCombineEpilogue::ResidualAddRmsNorm {
                                residual: &self.ws.hidden,
                                weight: w,
                                norm_out: &self.ws.norm_buf,
                                eps: self.config.rms_norm_eps,
                            },
                            true,
                        ),
                        None => (MoeCombineEpilogue::ResidualAdd(&self.ws.hidden), false),
                    };
                {
                    let mut topk_buf = moe_ws_ref.borrow().topk_ids.clone();
                    let mut slot_bytes = Vec::with_capacity(slot_ids.len() * 4);
                    for &sid in &slot_ids {
                        slot_bytes.extend_from_slice(&sid.to_le_bytes());
                    }
                    topk_buf.write_range(0, &slot_bytes)?;
                    let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                    let w13 = layer_pool.w13_split_view()?;
                    let w2 = layer_pool.w2_view();
                    let moe_ws = moe_ws_ref.borrow();
                    if rows <= max_indirect_gemv_rows {
                        encode_moe_indirect_gemv_w13_with_epilogue(
                            encoder,
                            &self.ws.norm_buf,
                            w13,
                            w2,
                            &moe_ws,
                            rows,
                            slot_count,
                            top_k,
                            h,
                            moe_inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    } else if use_w4a8_moe {
                        let tensor_scratch = self
                            .ws
                            .moe_tensor_scratch
                            .as_ref()
                            .expect("checked moe_tensor_scratch");
                        encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                            encoder,
                            &self.ws.norm_buf,
                            w13,
                            w2,
                            &moe_ws,
                            tensor_scratch,
                            rows,
                            slot_count,
                            top_k,
                            h,
                            moe_inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    } else if use_fp16_tensor_moe {
                        let tensor_scratch = self
                            .ws
                            .moe_tensor_scratch
                            .as_ref()
                            .expect("checked moe_tensor_scratch");
                        encode_moe_bucketed_gemm_tensor_w13_with_options(
                            encoder,
                            &self.ws.norm_buf,
                            None,
                            w13,
                            w2,
                            &moe_ws,
                            tensor_scratch,
                            rows,
                            slot_count,
                            top_k,
                            h,
                            moe_inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                            MoeTensorDispatchOptions {
                                logical_num_experts: Some(num_experts),
                                allow_only_m16_up_to_63: false,
                                chained_counters: None,
                            },
                        )?;
                    } else {
                        encode_moe_bucketed_gemm_w13_with_epilogue(
                            encoder,
                            &self.ws.norm_buf,
                            w13,
                            w2,
                            &moe_ws,
                            rows,
                            slot_count,
                            top_k,
                            h,
                            moe_inter,
                            MoeActivationKind::SwiGlu,
                            epilogue,
                        )?;
                    }
                    st.pool
                        .fence()
                        .signal_gpu_epoch(encoder, waves[0].wave_epoch)?;
                }
                if !shared_done {
                    if let Some(ref shared) = moe.shared_experts {
                        self.encode_dense_swiglu(
                            encoder,
                            shared,
                            rows,
                            &self.ws.norm_buf,
                            &self.ws.shared_out,
                        )?;
                        encode_add(
                            encoder,
                            &self.ws.hidden,
                            &self.ws.shared_out,
                            &self.ws.hidden,
                            rows * h,
                        )?;
                    }
                }
                Ok(fused_next_norm)
            })();

            // Always await any async tail DMA before returning an error or promoting.
            if let Some(sub) = tail_io_sub {
                let wait_res = sub.wait();
                if let Err(err) = wave0_res {
                    st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                    return Err(err);
                }
                if let Err(err) = wait_res {
                    st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                    return Err(err.into());
                }
                if let Err(err) = normalize_affine_meta_for_loads(
                    &st.disk_index[pool_index],
                    st.pool.layer(pool_index).expect("valid pool_index"),
                    &st.meta_files,
                    tail_loads,
                ) {
                    st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                    return Err(err);
                }
            }
            let fused_next_norm = match wave0_res {
                Ok(f) => f,
                Err(err) => {
                    if !tail_loads.is_empty() {
                        st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                    }
                    return Err(err);
                }
            };
            if !tail_loads.is_empty() && st.is_pread {
                // `PreadTransport`: commit & complete GPU Wave 0 before synchronous tail pread.
                let flush_t0 = Instant::now();
                if let Err(err) = encoder.flush_and_wait() {
                    st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                    return Err(err.into());
                }
                if rows > MAX_MOE_INDIRECT_GEMV_TOKENS {
                    st.record_gpu_wave_time(flush_t0.elapsed().as_secs_f64());
                }
                st.advance_all_completed_epochs();
                if let Err(err) = load_and_normalize_wave_sync(
                    &mut st,
                    pool_index,
                    tail_loads,
                    waves[0].requires_fence_before_load,
                    waves[0].wait_epoch,
                ) {
                    st.caches[pool_index].rollback_unverified_pairs(tail_loads);
                    return Err(err);
                }
            }
            st.verify_and_promote_layer(&self.device, pool_index);
            return Ok(fused_next_norm);
        }

        // 5. General multi-wave (or cold-start single-wave) execution with Wave-0 (+ shared) || Wave-1 overlap.
        launch_lookahead(&mut st)?;

        let shared_done: bool;
        let mut expert_y_bf16 = false;
        let mut last_wave_epoch = waves[0].wave_epoch;

        if waves.len() >= 2 && waves[0].loads.is_empty() {
            // Wave 0 (hits) || Wave 1 (misses) overlap with exact `is_pread` commit ordering.
            let (w0_slot_ids, w0_assign) =
                waves[0].remap_topk_ids(&st.topk_scratch[..total_assign], num_experts);

            #[cfg(test)]
            let inject_wave1_fault = if st.fault_next_io {
                st.fault_next_io = false;
                true
            } else {
                false
            };
            #[cfg(not(test))]
            let inject_wave1_fault = false;

            let wave1_metal_sub = if !st.is_pread && !waves[1].loads.is_empty() {
                if inject_wave1_fault {
                    for w in &waves[1..] {
                        st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                    }
                    return Err(MiniCpm5ModelError::Io(
                        "injected mid-forward IoError".into(),
                    ));
                }
                let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                let ops = match build_loads_dma_ops(
                    &st.disk_index[pool_index],
                    layer_pool,
                    &waves[1].loads,
                ) {
                    Ok(ops) => ops,
                    Err(err) => {
                        for w in &waves[1..] {
                            st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                        }
                        return Err(err);
                    }
                };
                let wait_fence = if waves[1].requires_fence_before_load {
                    st.pool.fence().io_wait_fence(waves[1].wait_epoch)
                } else {
                    None
                };
                match st.transport.submit_batch(&ops, wait_fence, None) {
                    Ok(sub) => Some(InFlightIoGuard::new(sub)),
                    Err(err) => {
                        for w in &waves[1..] {
                            st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                        }
                        return Err(err.into());
                    }
                }
            } else {
                None
            };

            // Encode Wave 0 + fast shared expert + flush inside a closure so no early `?`
            // can drop `wave1_metal_sub` without waiting and rolling back `&waves[1..]`.
            let wave0_res: Result<(bool, bool, f64), MiniCpm5ModelError> = (|| {
                let mut y_bf16 = false;
                if w0_assign > 0 {
                    st.stream_ws.write_wave_topk_ids(0, &w0_slot_ids)?;
                    let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                    let moe_ws = moe_ws_ref.borrow();
                    y_bf16 = self.encode_moe_wave_dispatch(
                        encoder,
                        st.stream_ws.wave_topk_buffer(0),
                        layer_pool.w13_split_view()?,
                        layer_pool.w2_view(),
                        &moe_ws,
                        rows,
                        slot_count,
                        w0_assign,
                        use_w4a8_moe,
                        use_fp16_tensor_moe,
                        max_indirect_gemv_rows,
                    )?;
                    st.stream_ws.encode_scatter_wave_y(
                        encoder,
                        st.stream_ws.wave_topk_buffer(0),
                        &moe_ws.assign_to_grouped,
                        &moe_ws.expert_y,
                        total_assign,
                        h,
                        y_bf16,
                    )?;
                }
                let s_done = self.encode_shared_expert_fast(
                    encoder,
                    layer,
                    moe.shared_experts.as_ref(),
                    rows,
                    can_mxu,
                )?;
                st.pool
                    .fence()
                    .signal_gpu_epoch(encoder, waves[0].wave_epoch)?;
                let flush_t0 = Instant::now();
                encoder.flush_and_wait()?;
                let elapsed_secs = flush_t0.elapsed().as_secs_f64();
                Ok((s_done, y_bf16, elapsed_secs))
            })();

            let wave1_wait_res = wave1_metal_sub.map(InFlightIoGuard::wait);
            let (s_done, y_bf16, w0_elapsed_secs) = match wave0_res {
                Ok(v) => v,
                Err(err) => {
                    for w in &waves[1..] {
                        st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                    }
                    return Err(err);
                }
            };
            shared_done = s_done;
            expert_y_bf16 = y_bf16;
            if rows > MAX_MOE_INDIRECT_GEMV_TOKENS {
                st.record_gpu_wave_time(w0_elapsed_secs);
            }
            st.advance_all_completed_epochs();

            if let Some(wait_res) = wave1_wait_res {
                if let Err(err) = wait_res {
                    for w in &waves[1..] {
                        st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                    }
                    return Err(err.into());
                }
                if let Err(err) = normalize_affine_meta_for_loads(
                    &st.disk_index[pool_index],
                    st.pool.layer(pool_index).expect("valid pool_index"),
                    &st.meta_files,
                    &waves[1].loads,
                ) {
                    for w in &waves[1..] {
                        st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                    }
                    return Err(err);
                }
            } else if !waves[1].loads.is_empty() {
                // `PreadTransport`: GPU Wave 0 + shared expert committed & completed first.
                if inject_wave1_fault {
                    for w in &waves[1..] {
                        st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                    }
                    return Err(MiniCpm5ModelError::Io(
                        "injected mid-forward IoError".into(),
                    ));
                }
                if let Err(err) = load_and_normalize_wave_sync(
                    &mut st,
                    pool_index,
                    &waves[1].loads,
                    waves[1].requires_fence_before_load,
                    waves[1].wait_epoch,
                ) {
                    for w in &waves[1..] {
                        st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                    }
                    return Err(err);
                }
            }

            // Encode remaining waves (1..waves.len()).
            for w_idx in 1..waves.len() {
                if w_idx >= 2 {
                    st.pool.fence().signal_gpu_epoch(encoder, last_wave_epoch)?;
                    let flush_t0 = Instant::now();
                    encoder.flush_and_wait()?;
                    if rows > MAX_MOE_INDIRECT_GEMV_TOKENS {
                        st.record_gpu_wave_time(flush_t0.elapsed().as_secs_f64());
                    }
                    st.advance_all_completed_epochs();
                    if !waves[w_idx].loads.is_empty() {
                        if let Err(err) = load_and_normalize_wave_sync(
                            &mut st,
                            pool_index,
                            &waves[w_idx].loads,
                            waves[w_idx].requires_fence_before_load,
                            waves[w_idx].wait_epoch,
                        ) {
                            for w in &waves[w_idx..] {
                                st.caches[pool_index].rollback_unverified_pairs(&w.loads);
                            }
                            return Err(err);
                        }
                    }
                }
                let (w_slot_ids, w_assign) =
                    waves[w_idx].remap_topk_ids(&st.topk_scratch[..total_assign], num_experts);
                if w_assign > 0 {
                    st.stream_ws.write_wave_topk_ids(w_idx, &w_slot_ids)?;
                    let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                    let moe_ws = moe_ws_ref.borrow();
                    expert_y_bf16 = self.encode_moe_wave_dispatch(
                        encoder,
                        st.stream_ws.wave_topk_buffer(w_idx),
                        layer_pool.w13_split_view()?,
                        layer_pool.w2_view(),
                        &moe_ws,
                        rows,
                        slot_count,
                        w_assign,
                        use_w4a8_moe,
                        use_fp16_tensor_moe,
                        max_indirect_gemv_rows,
                    )?;
                    st.stream_ws.encode_scatter_wave_y(
                        encoder,
                        st.stream_ws.wave_topk_buffer(w_idx),
                        &moe_ws.assign_to_grouped,
                        &moe_ws.expert_y,
                        total_assign,
                        h,
                        expert_y_bf16,
                    )?;
                }
                last_wave_epoch = waves[w_idx].wave_epoch;
            }
        } else {
            // Cold-start single wave or all-miss multi-wave sequence.
            for (w_idx, wave) in waves.iter().enumerate() {
                if w_idx > 0 {
                    st.pool.fence().signal_gpu_epoch(encoder, last_wave_epoch)?;
                    let flush_t0 = Instant::now();
                    encoder.flush_and_wait()?;
                    if rows > MAX_MOE_INDIRECT_GEMV_TOKENS {
                        st.record_gpu_wave_time(flush_t0.elapsed().as_secs_f64());
                    }
                    st.advance_all_completed_epochs();
                }
                if !wave.loads.is_empty() {
                    #[cfg(test)]
                    let inject_fault = if st.fault_next_io {
                        st.fault_next_io = false;
                        true
                    } else {
                        false
                    };
                    #[cfg(not(test))]
                    let inject_fault = false;
                    if inject_fault {
                        for rem in &waves[w_idx..] {
                            st.caches[pool_index].rollback_unverified_pairs(&rem.loads);
                        }
                        return Err(MiniCpm5ModelError::Io(
                            "injected mid-forward IoError".into(),
                        ));
                    }
                    if let Err(err) = load_and_normalize_wave_sync(
                        &mut st,
                        pool_index,
                        &wave.loads,
                        wave.requires_fence_before_load,
                        wave.wait_epoch,
                    ) {
                        for rem in &waves[w_idx..] {
                            st.caches[pool_index].rollback_unverified_pairs(&rem.loads);
                        }
                        return Err(err);
                    }
                }
                let (w_slot_ids, w_assign) =
                    wave.remap_topk_ids(&st.topk_scratch[..total_assign], num_experts);
                if w_assign > 0 {
                    st.stream_ws.write_wave_topk_ids(w_idx, &w_slot_ids)?;
                    let layer_pool = st.pool.layer(pool_index).expect("valid pool_index");
                    let moe_ws = moe_ws_ref.borrow();
                    expert_y_bf16 = self.encode_moe_wave_dispatch(
                        encoder,
                        st.stream_ws.wave_topk_buffer(w_idx),
                        layer_pool.w13_split_view()?,
                        layer_pool.w2_view(),
                        &moe_ws,
                        rows,
                        slot_count,
                        w_assign,
                        use_w4a8_moe,
                        use_fp16_tensor_moe,
                        max_indirect_gemv_rows,
                    )?;
                    st.stream_ws.encode_scatter_wave_y(
                        encoder,
                        st.stream_ws.wave_topk_buffer(w_idx),
                        &moe_ws.assign_to_grouped,
                        &moe_ws.expert_y,
                        total_assign,
                        h,
                        expert_y_bf16,
                    )?;
                }
                last_wave_epoch = wave.wave_epoch;
            }
            shared_done = self.encode_shared_expert_fast(
                encoder,
                layer,
                moe.shared_experts.as_ref(),
                rows,
                can_mxu,
            )?;
        }

        // All wave DMA loads + CPU metadata normalization completed cleanly: promote if full.
        st.verify_and_promote_layer(&self.device, pool_index);

        // Combine canonical wave_expert_y once.
        let can_fuse_next_norm = shared_done || moe.shared_experts.is_none();
        let (epilogue, fused_next_norm) = match next_norm_weight.filter(|_| can_fuse_next_norm) {
            Some(w) => (
                MoeCombineEpilogue::ResidualAddRmsNorm {
                    residual: &self.ws.hidden,
                    weight: w,
                    norm_out: &self.ws.norm_buf,
                    eps: self.config.rms_norm_eps,
                },
                true,
            ),
            None => (MoeCombineEpilogue::ResidualAdd(&self.ws.hidden), false),
        };
        encode_moe_combine_canonical(
            encoder,
            &st.stream_ws.wave_expert_y,
            &st.stream_ws.identity_assign_to_grouped,
            rows,
            h,
            top_k,
            expert_y_bf16,
            epilogue,
        )?;
        st.pool.fence().signal_gpu_epoch(encoder, last_wave_epoch)?;

        // Fallback shared expert when fast Q4G64/MXU path was ineligible.
        if !shared_done {
            if let Some(ref shared) = moe.shared_experts {
                self.encode_dense_swiglu(
                    encoder,
                    shared,
                    rows,
                    &self.ws.norm_buf,
                    &self.ws.shared_out,
                )?;
                encode_add(
                    encoder,
                    &self.ws.hidden,
                    &self.ws.shared_out,
                    &self.ws.hidden,
                    rows * h,
                )?;
            }
        }
        Ok(fused_next_norm)
    }

    fn encode_linear_proj(
        &self,
        encoder: &Encoder<'_>,
        linear: &GpuLinear2d,
        rows: usize,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        if let GpuLinear2d::Bf16 {
            out_features,
            in_features,
            weight,
        } = linear
        {
            if self.activation_format != ActivationFormat::Fp32 {
                if rows == 1 || (rows <= 16 && *out_features < 256 && *in_features >= 256) {
                    return encode_bf16_matmul_row_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x,
                        weight,
                        out,
                    );
                }
                if rows <= 16
                    && in_features.is_multiple_of(32)
                    && encoder.device().supports_bf16_bfloat_mma()
                {
                    return encode_bf16_matmul_bfloat_mma(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x,
                        weight,
                        out,
                    );
                }
                if rows <= 8 {
                    return encode_bf16_matmul_row_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x,
                        weight,
                        out,
                    );
                }
            }
        }
        let (out_features, in_features) = linear.shape();
        let params = LinearParams::with_w4a8(
            rows,
            out_features,
            in_features,
            self.activation_format.uses_w4a8_prefill(),
        );
        let f32_act = F32Act::new(x.clone(), rows, in_features)?;
        encode_linear_typed(
            encoder,
            params,
            f32_act.into(),
            linear.as_linear_weight(),
            out,
            self.ws.linear_scratch(self.activation_format),
        )?;
        Ok(())
    }

    fn encode_dense_swiglu(
        &self,
        encoder: &Encoder<'_>,
        mlp: &MappedDenseMlpWeights,
        rows: usize,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        let (inter, _) = mlp.gate_proj.shape();
        self.encode_linear_proj(encoder, &mlp.gate_proj, rows, x, &self.ws.mlp_gate)?;
        self.encode_linear_proj(encoder, &mlp.up_proj, rows, x, &self.ws.mlp_up)?;
        encode_swiglu_mul(
            encoder,
            &self.ws.mlp_gate,
            &self.ws.mlp_up,
            &self.ws.mlp_act,
            rows * inter,
        )?;
        self.encode_linear_proj(encoder, &mlp.down_proj, rows, &self.ws.mlp_act, out)
    }

    /// Batch all `c >= 2` single-token decode lanes' Split-KV stages into
    /// disjoint 16-byte-aligned offsets of `ws.split_partial` / `ws.split_meta`
    /// before launching combines, eliminating per-lane serial attention barriers.
    fn encode_batched_decode_tensor_paged_split(
        &self,
        encoder: &Encoder<'_>,
        layer_idx: usize,
        lane_shapes: &[AttentionShape],
        q_rotated: &Buffer,
        page_table: &Buffer,
        pt_stride: usize,
    ) -> Result<(), GpuError> {
        let attn_dim = self.config.num_attention_heads * self.config.head_dim;
        let mut plans = Vec::with_capacity(lane_shapes.len());
        let mut partial_off = 0usize;
        let mut meta_off = 0usize;
        for (lane_idx, &shape) in lane_shapes.iter().enumerate() {
            let plan = encode_attention_decode_tensor_paged_split_stage_at(
                encoder,
                self.kv_layout,
                layer_idx,
                shape,
                q_rotated,
                lane_idx * attn_dim * 4,
                self.kv_pool.buffer(),
                page_table,
                lane_idx * pt_stride * 4,
                &self.ws.split_partial,
                partial_off,
                &self.ws.split_meta,
                meta_off,
            )?;
            plans.push((lane_idx, shape, plan, partial_off, meta_off));
            partial_off += (plan.partial_bytes + 15) & !15;
            meta_off += (plan.meta_bytes + 15) & !15;
        }
        for (lane_idx, shape, plan, p_off, m_off) in plans {
            encode_attention_tensor_split_combine_at(
                encoder,
                self.kv_layout,
                layer_idx,
                shape,
                plan,
                &self.ws.split_partial,
                p_off,
                &self.ws.split_meta,
                m_off,
                &self.ws.attn_out,
                lane_idx * attn_dim * 4,
            )?;
        }
        Ok(())
    }

    fn encode_paged_attention(
        &self,
        encoder: &Encoder<'_>,
        layer_idx: usize,
        shape: AttentionShape,
        q: &Buffer,
        page_table: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        // Apple10 Metal 4 Split-KV TensorOps prefill for long cached prefixes.
        if shape.tokens >= 2
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_w4a8_mxu()
            && uses_attention_prefill_tensor_paged_split(self.kv_layout, shape)
        {
            return encode_attention_prefill_tensor_paged_split(
                encoder,
                self.kv_layout,
                layer_idx,
                shape,
                q,
                self.kv_pool.buffer(),
                page_table,
                &self.ws.split_partial,
                &self.ws.split_meta,
                out,
            );
        }

        // Fast Apple10 Metal 4 TensorOps prefill when eligible.
        if shape.tokens >= 16
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_w4a8_mxu()
            && supports_attention_prefill_tensor_paged(self.kv_layout, shape)
        {
            return encode_attention_prefill_tensor_paged(
                encoder,
                self.kv_layout,
                layer_idx,
                shape,
                q,
                self.kv_pool.buffer(),
                page_table,
                out,
            );
        }

        // Universal simdgroup_half8x8 prefill when eligible.
        if shape.tokens >= 16
            && self.activation_format != ActivationFormat::Fp32
            && supports_attention_prefill_mma_paged(shape)
        {
            return encode_attention_prefill_mma_paged(
                encoder,
                self.kv_layout,
                layer_idx,
                shape,
                q,
                self.kv_pool.buffer(),
                page_table,
                out,
            );
        }

        // Apple10+ Metal 4 single-token GQA-shared BQ=16 Split-KV attention for long decode contexts.
        let total_kv = shape.offset + shape.tokens;
        if shape.tokens == 1
            && self.activation_format != ActivationFormat::Fp32
            && encoder.supports_w4a8_mxu()
            && uses_attention_decode_tensor_paged_split(self.kv_layout, shape)
        {
            return encode_attention_decode_tensor_paged_split(
                encoder,
                self.kv_layout,
                layer_idx,
                shape,
                q,
                self.kv_pool.buffer(),
                page_table,
                &self.ws.split_partial,
                &self.ws.split_meta,
                out,
            );
        }

        // Split-KV online softmax for long decode contexts (non-TensorOps / FP32 fallback).
        if shape.tokens == 1 {
            let splits = attention_split_count(total_kv);
            if splits > 1 {
                let chunk = total_kv.div_ceil(splits);
                let split_shape = AttentionSplitShape {
                    tokens: shape.tokens,
                    qheads: shape.qheads,
                    kv_heads: shape.kv_heads,
                    head_dim: shape.head_dim,
                    offset: shape.offset,
                    capacity: shape.capacity,
                    scale: shape.scale,
                    splits,
                    chunk,
                };
                encode_attention_split_online_paged(
                    encoder,
                    self.kv_layout,
                    layer_idx,
                    split_shape,
                    q,
                    self.kv_pool.buffer(),
                    page_table,
                    &self.ws.split_partial,
                    &self.ws.split_meta,
                )?;
                return encode_attention_combine(
                    encoder,
                    split_shape,
                    &self.ws.split_partial,
                    &self.ws.split_meta,
                    out,
                );
            }
        }

        // Default causal paged attention (handles arbitrary head_dim, tokens, GQA ratio).
        encode_attention_paged(
            encoder,
            self.kv_layout,
            layer_idx,
            shape,
            q,
            self.kv_pool.buffer(),
            page_table,
            out,
        )
    }
}

fn w13_is_q4(w13: MoeW13Weights<'_>) -> bool {
    matches!(
        w13,
        MoeW13Weights::SplitAffine { bits: 4, .. }
            | MoeW13Weights::Interleaved(MoeExpertWeights::Affine { bits: 4, .. })
    )
}

fn as_aligned_q4g64(linear: &GpuLinear2d) -> Option<(usize, usize, &Buffer, &Buffer, &Buffer)> {
    match linear {
        GpuLinear2d::Affine {
            bits: crate::weights::QuantBits::Q4,
            out_features,
            in_features,
            packed,
            scales,
            biases,
        } if in_features.is_multiple_of(64)
            && *out_features > 0
            && packed.gpu_address().is_multiple_of(16) =>
        {
            Some((*out_features, *in_features, packed, scales, biases))
        }
        _ => None,
    }
}

fn as_shared_q4_p4(
    dense: &MappedDenseMlpWeights,
    hidden_size: usize,
    intermediate_size: usize,
) -> Option<MoeSharedQ4Weights<'_>> {
    match (&dense.gate_proj, &dense.up_proj, &dense.down_proj) {
        (
            GpuLinear2d::Affine {
                bits: crate::weights::QuantBits::Q4,
                out_features: go,
                in_features: gi,
                packed: gate_packed,
                scales: gate_scales,
                biases: gate_biases,
            },
            GpuLinear2d::Affine {
                bits: crate::weights::QuantBits::Q4,
                out_features: uo,
                in_features: ui,
                packed: up_packed,
                scales: up_scales,
                biases: up_biases,
            },
            GpuLinear2d::Affine {
                bits: crate::weights::QuantBits::Q4,
                out_features: do_f,
                in_features: di,
                packed: down_packed,
                scales: down_scales,
                biases: down_biases,
            },
        ) if *go == intermediate_size
            && *gi == hidden_size
            && *uo == intermediate_size
            && *ui == hidden_size
            && *do_f == hidden_size
            && *di == intermediate_size =>
        {
            Some(MoeSharedQ4Weights {
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
                down_packed,
                down_scales,
                down_biases,
            })
        }
        _ => None,
    }
}

fn encode_split_qgate(
    encoder: &Encoder<'_>,
    qg: &Buffer,
    q: &Buffer,
    gate: &Buffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(), GpuError> {
    let total = tokens * heads * head_dim;
    // Metal `uint3` has sizeof(uint3) == 16 bytes (padded to 16-byte alignment).
    let mut cfg = Vec::with_capacity(std::mem::size_of::<[u32; 4]>());
    cfg.extend_from_slice(&(tokens as u32).to_le_bytes());
    cfg.extend_from_slice(&(heads as u32).to_le_bytes());
    cfg.extend_from_slice(&(head_dim as u32).to_le_bytes());
    cfg.extend_from_slice(&0u32.to_le_bytes());
    encoder.bind(0, qg);
    encoder.bind(1, q);
    encoder.bind(2, gate);
    encoder.set_bytes(3, &cfg);
    encoder.dispatch(SPLIT_QGATE_KERNEL, total, 1, 1)
}

#[allow(clippy::too_many_arguments)]
fn encode_rope_q(
    encoder: &Encoder<'_>,
    q_in: &Buffer,
    q_out: &Buffer,
    heads: usize,
    head_dim: usize,
    tokens: usize,
    rotary_dim: usize,
    offset: usize,
    theta_base: f32,
) -> Result<(), GpuError> {
    let total = tokens * heads * head_dim;
    // Metal `uint3` has sizeof(uint3) == 16 bytes (padded to 16-byte alignment).
    let mut cfg = Vec::with_capacity(std::mem::size_of::<[u32; 4]>());
    cfg.extend_from_slice(&(heads as u32).to_le_bytes());
    cfg.extend_from_slice(&(head_dim as u32).to_le_bytes());
    cfg.extend_from_slice(&(tokens as u32).to_le_bytes());
    cfg.extend_from_slice(&0u32.to_le_bytes());
    let mut cfg2 = Vec::with_capacity(std::mem::size_of::<[u32; 4]>());
    cfg2.extend_from_slice(&(rotary_dim as u32).to_le_bytes());
    cfg2.extend_from_slice(&(offset as u32).to_le_bytes());
    cfg2.extend_from_slice(&0u32.to_le_bytes());
    cfg2.extend_from_slice(&0u32.to_le_bytes());
    encoder.bind(0, q_in);
    encoder.bind(1, q_out);
    encoder.set_bytes(2, &cfg);
    encoder.set_bytes(3, &cfg2);
    encoder.set_bytes(4, &theta_base.to_le_bytes());
    encoder.dispatch(ROPE_Q_KERNEL, total, 1, 1)
}

fn encode_mul_sigmoid(
    encoder: &Encoder<'_>,
    plain: &Buffer,
    gate: &Buffer,
    out: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    encoder.bind(0, plain);
    encoder.bind(1, gate);
    encoder.bind(2, out);
    encoder.set_bytes(3, &(count as u32).to_le_bytes());
    encoder.dispatch(MUL_SIGMOID_KERNEL, count, 1, 1)
}

fn encode_swiglu_mul(
    encoder: &Encoder<'_>,
    gate: &Buffer,
    up: &Buffer,
    out: &Buffer,
    count: usize,
) -> Result<(), GpuError> {
    encoder.bind(0, gate);
    encoder.bind(1, up);
    encoder.bind(2, out);
    encoder.set_bytes(3, &(count as u32).to_le_bytes());
    encoder.dispatch(SWIGLU_MUL_KERNEL, count, 1, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::MiniCpm5Reference;
    use crate::weights::{
        f32_to_bf16, quantize_affine_matrix, quantize_affine_matrix_g128_f32, QuantBits,
    };
    use serde_json::{json, Value};

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn f32s_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn add_linear_tensors(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        base: &str,
        out_f: usize,
        in_f: usize,
        seed: u64,
        quant: Option<QuantBits>,
        g128_f32: bool,
    ) {
        let vals = det_vec(out_f * in_f, seed, 0.25);
        match quant {
            Some(bits) if g128_f32 => {
                let (p, s, b) = quantize_affine_matrix_g128_f32(bits, out_f, in_f, &vals);
                let g64_groups = in_f / 64;
                let g128_groups = in_f / 128;
                tensors.push((
                    format!("{base}.weight"),
                    "U32".into(),
                    vec![out_f, g64_groups * bits.packed_u32_per_group()],
                    p,
                ));
                tensors.push((
                    format!("{base}.scales"),
                    "F32".into(),
                    vec![out_f, g128_groups],
                    s,
                ));
                tensors.push((
                    format!("{base}.biases"),
                    "F32".into(),
                    vec![out_f, g128_groups],
                    b,
                ));
            }
            Some(bits) => {
                let (p, s, b) = quantize_affine_matrix(bits, out_f, in_f, &vals);
                let groups = in_f / 64;
                tensors.push((
                    format!("{base}.weight"),
                    "U32".into(),
                    vec![out_f, groups * bits.packed_u32_per_group()],
                    p,
                ));
                tensors.push((
                    format!("{base}.scales"),
                    "BF16".into(),
                    vec![out_f, groups],
                    s,
                ));
                tensors.push((
                    format!("{base}.biases"),
                    "BF16".into(),
                    vec![out_f, groups],
                    b,
                ));
            }
            None => {
                tensors.push((
                    format!("{base}.weight"),
                    "BF16".into(),
                    vec![out_f, in_f],
                    f32s_to_bf16_bytes(&vals),
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_synthetic_checkpoint_ex(
        dir: &Path,
        quant: Option<QuantBits>,
        unstacked_experts: bool,
        dense_f32_experts: bool,
        g128_f32: bool,
        num_layers: usize,
        first_k_dense_replace: usize,
        n_experts: usize,
        top_k: usize,
    ) -> MiniCpm5Config {
        let hidden = 128usize;
        let inter = 256usize;
        let moe_inter = 128usize;
        let num_q = 16usize; // 16:1 GQA ratio (matches MiniCPM5's 32:2 ratio!)
        let num_kv = 1usize;
        let head_dim = 128usize;
        let vocab = 64usize;

        let mut cfg_doc = json!({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "bos_token_id": 0,
            "eos_token_id": [1, 63],
            "pad_token_id": 1,
            "hidden_act": "silu",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q,
            "num_key_value_heads": num_kv,
            "head_dim": head_dim,
            "max_position_embeddings": 4096,
            "vocab_size": vocab,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": top_k,
            "first_k_dense_replace": first_k_dense_replace,
            "routed_scaling_factor": 3.66,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000.0,
            "use_gated_attention": true,
            "tie_word_embeddings": false,
            "norm_topk_prob": true
        });
        if let Some(bits) = quant {
            cfg_doc["quantization"] = json!({
                "bits": bits.bits(),
                "group_size": if g128_f32 { 128 } else { 64 },
                "mode": "affine",
                "model.embed_tokens": false,
                "lm_head": false
            });
        }
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_doc).unwrap(),
        )
        .unwrap();

        let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut seed = 100u64;
        let mut next_seed = || {
            seed += 17;
            seed
        };

        // Embed & final norm & lm_head (BF16).
        add_linear_tensors(
            &mut tensors,
            "model.embed_tokens",
            vocab,
            hidden,
            next_seed(),
            None,
            false,
        );
        let norm_ones: Vec<f32> = (0..hidden)
            .map(|i| 0.9 + 0.2 * ((i as f32) / hidden as f32))
            .collect();
        tensors.push((
            "model.norm.weight".into(),
            "BF16".into(),
            vec![hidden],
            f32s_to_bf16_bytes(&norm_ones),
        ));
        add_linear_tensors(
            &mut tensors,
            "lm_head",
            vocab,
            hidden,
            next_seed(),
            None,
            false,
        );

        for l in 0..num_layers {
            let lp = format!("model.layers.{l}");
            let in_norm: Vec<f32> = (0..hidden)
                .map(|i| 0.95 + 0.1 * ((i % 7) as f32 / 7.0))
                .collect();
            let post_norm: Vec<f32> = (0..hidden)
                .map(|i| 0.9 + 0.15 * ((i % 5) as f32 / 5.0))
                .collect();
            tensors.push((
                format!("{lp}.input_layernorm.weight"),
                "BF16".into(),
                vec![hidden],
                f32s_to_bf16_bytes(&in_norm),
            ));
            tensors.push((
                format!("{lp}.post_attention_layernorm.weight"),
                "BF16".into(),
                vec![hidden],
                f32s_to_bf16_bytes(&post_norm),
            ));

            add_linear_tensors(
                &mut tensors,
                &format!("{lp}.self_attn.q_proj"),
                num_q * head_dim * 2,
                hidden,
                next_seed(),
                quant,
                g128_f32,
            );
            add_linear_tensors(
                &mut tensors,
                &format!("{lp}.self_attn.k_proj"),
                num_kv * head_dim,
                hidden,
                next_seed(),
                quant,
                g128_f32,
            );
            add_linear_tensors(
                &mut tensors,
                &format!("{lp}.self_attn.v_proj"),
                num_kv * head_dim,
                hidden,
                next_seed(),
                quant,
                g128_f32,
            );
            add_linear_tensors(
                &mut tensors,
                &format!("{lp}.self_attn.o_proj"),
                hidden,
                num_q * head_dim,
                next_seed(),
                quant,
                g128_f32,
            );

            if l < first_k_dense_replace {
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.gate_proj"),
                    inter,
                    hidden,
                    next_seed(),
                    quant,
                    g128_f32,
                );
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.up_proj"),
                    inter,
                    hidden,
                    next_seed(),
                    quant,
                    g128_f32,
                );
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.down_proj"),
                    hidden,
                    inter,
                    next_seed(),
                    quant,
                    g128_f32,
                );
            } else {
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.gate"),
                    n_experts,
                    hidden,
                    next_seed(),
                    None,
                    false,
                );
                let bias: Vec<f32> = (0..n_experts)
                    .map(|eid| ((eid as f32) - (n_experts as f32) * 0.5) * 0.18)
                    .collect();
                tensors.push((
                    format!("{lp}.mlp.gate.e_score_correction_bias"),
                    "F32".into(),
                    vec![n_experts],
                    f32s_to_bytes(&bias),
                ));

                // Shared expert.
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.shared_experts.gate_proj"),
                    moe_inter,
                    hidden,
                    next_seed(),
                    quant,
                    g128_f32,
                );
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.shared_experts.up_proj"),
                    moe_inter,
                    hidden,
                    next_seed(),
                    quant,
                    g128_f32,
                );
                add_linear_tensors(
                    &mut tensors,
                    &format!("{lp}.mlp.shared_experts.down_proj"),
                    hidden,
                    moe_inter,
                    next_seed(),
                    quant,
                    g128_f32,
                );

                // Routed experts: stacked or unstacked BF16/F32 or stacked affine.
                for (proj, out_f, in_f) in [
                    ("gate_proj", moe_inter, hidden),
                    ("up_proj", moe_inter, hidden),
                    ("down_proj", hidden, moe_inter),
                ] {
                    if unstacked_experts {
                        for eid in 0..n_experts {
                            let vals = det_vec(out_f * in_f, next_seed(), 0.2);
                            let (dt, bytes) = if dense_f32_experts {
                                ("F32", f32s_to_bytes(&vals))
                            } else {
                                ("BF16", f32s_to_bf16_bytes(&vals))
                            };
                            tensors.push((
                                format!("{lp}.mlp.experts.{eid}.{proj}.weight"),
                                dt.into(),
                                vec![out_f, in_f],
                                bytes,
                            ));
                        }
                    } else {
                        let vals = det_vec(n_experts * out_f * in_f, next_seed(), 0.2);
                        let base = format!("{lp}.mlp.switch_mlp.{proj}");
                        match quant {
                            Some(bits) if g128_f32 => {
                                let (p, s, b) = quantize_affine_matrix_g128_f32(
                                    bits,
                                    n_experts * out_f,
                                    in_f,
                                    &vals,
                                );
                                let g64_groups = in_f / 64;
                                let g128_groups = in_f / 128;
                                tensors.push((
                                    format!("{base}.weight"),
                                    "U32".into(),
                                    vec![
                                        n_experts,
                                        out_f,
                                        g64_groups * bits.packed_u32_per_group(),
                                    ],
                                    p,
                                ));
                                tensors.push((
                                    format!("{base}.scales"),
                                    "F32".into(),
                                    vec![n_experts, out_f, g128_groups],
                                    s,
                                ));
                                tensors.push((
                                    format!("{base}.biases"),
                                    "F32".into(),
                                    vec![n_experts, out_f, g128_groups],
                                    b,
                                ));
                            }
                            Some(bits) => {
                                let (p, s, b) =
                                    quantize_affine_matrix(bits, n_experts * out_f, in_f, &vals);
                                let groups = in_f / 64;
                                tensors.push((
                                    format!("{base}.weight"),
                                    "U32".into(),
                                    vec![n_experts, out_f, groups * bits.packed_u32_per_group()],
                                    p,
                                ));
                                tensors.push((
                                    format!("{base}.scales"),
                                    "BF16".into(),
                                    vec![n_experts, out_f, groups],
                                    s,
                                ));
                                tensors.push((
                                    format!("{base}.biases"),
                                    "BF16".into(),
                                    vec![n_experts, out_f, groups],
                                    b,
                                ));
                            }
                            None => {
                                let (dt, bytes) = if dense_f32_experts {
                                    ("F32", f32s_to_bytes(&vals))
                                } else {
                                    ("BF16", f32s_to_bf16_bytes(&vals))
                                };
                                tensors.push((
                                    format!("{base}.weight"),
                                    dt.into(),
                                    vec![n_experts, out_f, in_f],
                                    bytes,
                                ));
                            }
                        }
                    }
                }
            }
        }

        // Write single safetensors file with 64-byte alignment.
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let pad = (64 - (body.len() % 64)) % 64;
            body.resize(body.len() + pad, 0);
            let start = body.len();
            body.extend_from_slice(&data);
            let end = body.len();
            header.insert(
                name,
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        while !(8 + header_bytes.len()).is_multiple_of(64) {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&body);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();

        MiniCpm5Config::from_json(&cfg_doc).unwrap()
    }

    fn build_synthetic_checkpoint(
        dir: &Path,
        quant: Option<QuantBits>,
        unstacked_bf16_experts: bool,
        g128_f32: bool,
    ) -> MiniCpm5Config {
        build_synthetic_checkpoint_ex(
            dir,
            quant,
            unstacked_bf16_experts,
            false,
            g128_f32,
            2,
            1,
            8,
            4,
        )
    }

    #[cfg(feature = "device-tests")]
    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    #[cfg(feature = "device-tests")]
    fn argmax(vals: &[f32]) -> u32 {
        vals.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap()
    }

    #[test]
    fn cpu_reference_loads_stacked_q4_and_unstacked_bf16_deterministically() {
        let dir_q4 = tempfile::tempdir().unwrap();
        let cfg_q4 = build_synthetic_checkpoint(dir_q4.path(), Some(QuantBits::Q4), false, false);
        let w_q4 = MiniCpm5Weights::open(dir_q4.path(), cfg_q4).unwrap();
        assert!(w_q4.non_expert_weight_bytes > 0);
        assert!(w_q4.routed_expert_weight_bytes > 0);
        let ref_q4 = MiniCpm5Reference::from_weights(&w_q4).unwrap();
        let mut sess = ref_q4.new_session();
        let logits_prefill = ref_q4.forward(&mut sess, &[0, 5, 11, 23]);
        assert_eq!(logits_prefill.len(), 4 * 64);
        assert!(logits_prefill.iter().all(|v| v.is_finite()));

        // Verify incremental step-by-step decode matches batched prefill on CPU reference.
        let mut sess_step = ref_q4.new_session();
        let mut step_last = Vec::new();
        for &tok in &[0u32, 5, 11, 23] {
            step_last = ref_q4.forward(&mut sess_step, &[tok]);
        }
        let max_diff = logits_prefill[3 * 64..]
            .iter()
            .zip(step_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-5, "CPU prefill vs step diff {max_diff}");

        // Verify unstacked BF16 experts load cleanly too.
        let dir_bf = tempfile::tempdir().unwrap();
        let cfg_bf = build_synthetic_checkpoint(dir_bf.path(), None, true, false);
        let w_bf = MiniCpm5Weights::open(dir_bf.path(), cfg_bf).unwrap();
        let ref_bf = MiniCpm5Reference::from_weights(&w_bf).unwrap();
        let mut sess_bf = ref_bf.new_session();
        let out_bf = ref_bf.forward(&mut sess_bf, &[0, 3, 7]);
        assert!(out_bf.iter().all(|v| v.is_finite()));

        // Verify Q4G128 + F32 scales/biases (official MLX checkpoint layout) loads cleanly.
        let dir_g128 = tempfile::tempdir().unwrap();
        let cfg_g128 =
            build_synthetic_checkpoint(dir_g128.path(), Some(QuantBits::Q4), false, true);
        let w_g128 = MiniCpm5Weights::open(dir_g128.path(), cfg_g128).unwrap();
        let ref_g128 = MiniCpm5Reference::from_weights(&w_g128).unwrap();
        let mut sess_g128 = ref_g128.new_session();
        let out_g128 = ref_g128.forward(&mut sess_g128, &[0, 3, 7]);
        assert!(out_g128.iter().all(|v| v.is_finite()));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_against_cpu_reference_q4_bf16_prefill_decode_and_prefix_cache() {
        for (label, quant, unstacked, g128_f32) in [
            ("Q4G64_stacked", Some(QuantBits::Q4), false, false),
            ("Q8G64_stacked", Some(QuantBits::Q8), false, false),
            ("BF16_unstacked", None, true, false),
            ("Q4G128_F32_expanded", Some(QuantBits::Q4), false, true),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = build_synthetic_checkpoint(dir.path(), quant, unstacked, g128_f32);
            let weights = MiniCpm5Weights::open(dir.path(), cfg).unwrap();
            let cpu_ref = MiniCpm5Reference::from_weights(&weights).unwrap();

            let opts_fp32 = MiniCpm5OpenOptions {
                max_context_tokens: 256,
                max_batch_tokens: 64,
                max_lanes: 2,
                kv: MiniCpm5KvConfig {
                    format: KvFormat::Fp32,
                    page_size: 32,
                    capacity_pages: Some(32),
                },
                activation_format: ActivationFormat::Fp32,
            };
            let mut gpu_fp32 = MiniCpm5Model::from_weights(&weights, opts_fp32).unwrap();
            let mut cpu_m1 = cpu_ref.new_session();
            let mut gpu_m1 = gpu_fp32.new_session();
            for step_tok in [3u32, 10, 17, 24] {
                let c = cpu_ref.forward(&mut cpu_m1, &[step_tok]);
                let g = gpu_fp32
                    .forward(&mut gpu_m1, &[step_tok], MiniCpm5LogitMode::LastRow)
                    .unwrap();
                let m1_cos = cosine_sim(&c, &g);
                let m1_mag = c.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let m1_abs = c
                    .iter()
                    .zip(g.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let (cos_floor, rel_ceil) = if g128_f32 {
                    // Exact native F32 scales/biases vs loader-side F32->BF16 cast (~0.39% BF16 ULP/layer).
                    (0.9995, 3e-2)
                } else {
                    (0.99999, 2e-3)
                };
                assert!(
                    m1_cos >= cos_floor && (m1_abs / m1_mag) <= rel_ceil,
                    "{label} M=1 FP32-KV exact parity failed on tok {step_tok}: cos={m1_cos:.8}, max_abs={m1_abs:.6}, max_mag={m1_mag:.4}"
                );
                assert_eq!(argmax(&c), argmax(&g), "{label} M=1 argmax mismatch");
            }

            // Verify batched prefill (M=36) on FP32 KV first (proves exact routing/MoE/RoPE/GQA math).
            let prompt: Vec<u32> = (0..36).map(|i| ((i * 7 + 3) % 60) as u32).collect();
            let mut cpu_sess = cpu_ref.new_session();
            let cpu_all = cpu_ref.forward(&mut cpu_sess, &prompt);
            let cpu_last = &cpu_all[(prompt.len() - 1) * 64..];

            let mut gpu_fp32_prefill_sess = gpu_fp32.new_session();
            let gpu_fp32_last = gpu_fp32
                .forward(
                    &mut gpu_fp32_prefill_sess,
                    &prompt,
                    MiniCpm5LogitMode::LastRow,
                )
                .unwrap();
            let fp32_prefill_cos = cosine_sim(cpu_last, &gpu_fp32_last);
            let fp32_prefill_abs = cpu_last
                .iter()
                .zip(gpu_fp32_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let prefill_fp32_floor = if g128_f32 { 0.999 } else { 0.9995 };
            assert!(
                fp32_prefill_cos >= prefill_fp32_floor,
                "{label} M=36 FP32-KV prefill mismatch: cos={fp32_prefill_cos:.6}, max_abs={fp32_prefill_abs:.6}"
            );
            assert_eq!(
                argmax(cpu_last),
                argmax(&gpu_fp32_last),
                "{label} M=36 FP32-KV prefill greedy argmax mismatch"
            );

            let opts = MiniCpm5OpenOptions {
                max_context_tokens: 256,
                max_batch_tokens: 64,
                max_lanes: 2,
                kv: MiniCpm5KvConfig {
                    format: KvFormat::Bf16,
                    page_size: 32,
                    capacity_pages: Some(32),
                },
                activation_format: ActivationFormat::Bf16,
            };
            let mut gpu_model = MiniCpm5Model::from_weights(&weights, opts).unwrap();

            // 1. Batched prefill (36 tokens > 32 page_size AND > 16 MoE GEMM cutoff!)
            //    exercises Layer 0 dense, Layer 1 MoE bucketed GEMM/TensorOps, GQA 16:1
            //    paged prefill attention (INT8 QK^T + BF16 V on Apple10), gated attention, and RoPE.
            let mut gpu_sess = gpu_model.new_session();
            let gpu_last = gpu_model
                .forward(&mut gpu_sess, &prompt, MiniCpm5LogitMode::LastRow)
                .unwrap();

            let cos = cosine_sim(cpu_last, &gpu_last);
            let max_mag = cpu_last.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let max_abs = cpu_last
                .iter()
                .zip(gpu_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_rel = max_abs / max_mag;
            let bf16_floor = if g128_f32 { 0.998 } else { 0.999 };
            assert!(
                cos >= bf16_floor && max_rel <= 0.08,
                "{label} prefill mismatch vs FP64 CPU reference: cos={cos:.6}, max_abs={max_abs:.6}, max_mag={max_mag:.4}, max_rel={max_rel:.6}"
            );

            // 2. Multi-step M=1 decode (4 tokens) exercising Indirect MoE GEMV + paged KV decode.
            let mut next_tok = argmax(&gpu_fp32_last);
            for step in 0..4 {
                let cpu_step = cpu_ref.forward(&mut cpu_sess, &[next_tok]);
                let gpu_step = gpu_model
                    .forward(&mut gpu_sess, &[next_tok], MiniCpm5LogitMode::LastRow)
                    .unwrap();
                let step_cos = cosine_sim(&cpu_step, &gpu_step);
                let step_mag = cpu_step.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let step_max = cpu_step
                    .iter()
                    .zip(gpu_step.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let fp32_step = gpu_fp32
                    .forward(
                        &mut gpu_fp32_prefill_sess,
                        &[next_tok],
                        MiniCpm5LogitMode::LastRow,
                    )
                    .unwrap();
                let fp32_step_cos = cosine_sim(&cpu_step, &fp32_step);
                let step_fp32_floor = if g128_f32 { 0.999 } else { 0.9999 };
                assert!(
                    fp32_step_cos >= step_fp32_floor,
                    "{label} FP32-KV decode step {step} mismatch: cos={fp32_step_cos:.6}"
                );
                assert_eq!(
                    argmax(&cpu_step),
                    argmax(&fp32_step),
                    "{label} FP32-KV decode step {step} greedy argmax mismatch"
                );
                assert!(
                    step_cos >= bf16_floor && (step_max / step_mag) <= 0.08,
                    "{label} BF16-KV decode step {step} mismatch: cos={step_cos:.6}, max_abs={step_max:.6}, rel={:.6} (fp32_cos={fp32_step_cos:.6})",
                    step_max / step_mag
                );
                next_tok = argmax(&fp32_step);
            }

            // 3. KV prefix-cache reuse parity: capture the first full 32-token page from
            //    `gpu_fp32_prefill_sess` (FP32-KV) and `gpu_sess` (BF16-KV), replay the
            //    remaining 4 prompt tokens in fresh sessions, and verify parity with cold prefill.
            let ckpt_fp32 = gpu_fp32_prefill_sess.capture_full_pages();
            assert_eq!(ckpt_fp32.token_count, 32);
            let mut cached_fp32 = gpu_fp32.new_session();
            cached_fp32.restore_from_checkpoint(&ckpt_fp32);
            let cached_fp32_last = gpu_fp32
                .forward(&mut cached_fp32, &prompt[32..], MiniCpm5LogitMode::LastRow)
                .unwrap();
            let fp32_cache_cos = cosine_sim(cpu_last, &cached_fp32_last);
            let cache_fp32_floor = if g128_f32 { 0.999 } else { 0.9999 };
            assert!(
                fp32_cache_cos >= cache_fp32_floor,
                "{label} FP32-KV prefix-cache replay drifted from CPU reference: cos={fp32_cache_cos:.6}"
            );
            assert_eq!(
                argmax(cpu_last),
                argmax(&cached_fp32_last),
                "{label} FP32-KV prefix-cache replay greedy argmax mismatch"
            );

            let ckpt = gpu_sess.capture_full_pages();
            assert_eq!(ckpt.token_count, 32);
            let mut cached_sess = gpu_model.new_session();
            cached_sess.restore_from_checkpoint(&ckpt);
            let cached_last = gpu_model
                .forward(&mut cached_sess, &prompt[32..], MiniCpm5LogitMode::LastRow)
                .unwrap();
            let cache_vs_cpu_cos = cosine_sim(cpu_last, &cached_last);
            let cache_vs_gpu_cos = cosine_sim(&gpu_last, &cached_last);
            assert!(
                cache_vs_cpu_cos >= bf16_floor && cache_vs_gpu_cos >= bf16_floor,
                "{label} BF16-KV prefix-cache replay drifted: cos_vs_cpu={cache_vs_cpu_cos:.6}, cos_vs_cold={cache_vs_gpu_cos:.6}"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_multilane_batched_decode_prefill_int8_kv_and_w4a8_parity() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = build_synthetic_checkpoint(dir.path(), Some(QuantBits::Q4), false, false);
        let weights = MiniCpm5Weights::open(dir.path(), cfg).unwrap();
        let cpu_ref = MiniCpm5Reference::from_weights(&weights).unwrap();
        let vocab = weights.config.vocab_size;

        // Distinct prompts with different lengths crossing page_size=32 boundaries so
        // lanes have heterogeneous KV offsets and page counts during batched decode.
        let all_prompts: [Vec<u32>; 4] = [
            (0..36).map(|i| ((i * 5 + 1) % 60) as u32).collect(),
            (0..19).map(|i| ((i * 7 + 3) % 60) as u32).collect(),
            (0..41).map(|i| ((i * 11 + 2) % 60) as u32).collect(),
            (0..11).map(|i| ((i * 13 + 4) % 60) as u32).collect(),
        ];

        for (kv_format, act_format, cos_floor, require_exact_argmax) in [
            (KvFormat::Fp32, ActivationFormat::Fp32, 0.9999, true),
            (KvFormat::Bf16, ActivationFormat::Bf16, 0.999, false),
            (KvFormat::Int8, ActivationFormat::Bf16, 0.995, false),
            (KvFormat::Bf16, ActivationFormat::Auto, 0.990, false),
            (KvFormat::Int8, ActivationFormat::Int8, 0.985, false),
        ] {
            let opts = MiniCpm5OpenOptions {
                max_context_tokens: 256,
                max_batch_tokens: 128,
                max_lanes: 4,
                kv: MiniCpm5KvConfig {
                    format: kv_format,
                    page_size: 32,
                    capacity_pages: Some(64),
                },
                activation_format: act_format,
            };
            let mut gpu = MiniCpm5Model::from_weights(&weights, opts).unwrap();
            assert_eq!(gpu.kv_format(), kv_format);
            assert_eq!(gpu.activation_format(), act_format);

            for concurrency in [2usize, 4usize] {
                let mut cpu_sessions: Vec<_> =
                    (0..concurrency).map(|_| cpu_ref.new_session()).collect();
                let mut gpu_sessions: Vec<_> =
                    (0..concurrency).map(|_| gpu.new_session()).collect();

                // 1. Batched variable-length prefill across `concurrency` lanes
                //    (total rows = 55 for c=2, 107 for c=4, exercising W4A8 linear + W4A8 MoE
                //    when act_format is Auto/Int8, and exact BF16/FP32 otherwise).
                let cpu_prefill_last: Vec<Vec<f32>> = (0..concurrency)
                    .map(|i| {
                        let p = &all_prompts[i];
                        let all = cpu_ref.forward(&mut cpu_sessions[i], p);
                        all[(p.len() - 1) * vocab..].to_vec()
                    })
                    .collect();

                let gpu_prefill_res = {
                    let mut lane_specs: Vec<(&mut MiniCpm5Session, &[u32], bool)> = gpu_sessions
                        .iter_mut()
                        .enumerate()
                        .map(|(i, s)| (s, all_prompts[i].as_slice(), true))
                        .collect();
                    gpu.forward_prefill_batch(&mut lane_specs).unwrap()
                };

                let mut next_tokens = Vec::with_capacity(concurrency);
                for i in 0..concurrency {
                    let g_logits = gpu_prefill_res[i].as_ref().expect("lane logits");
                    let cos = cosine_sim(&cpu_prefill_last[i], g_logits);
                    assert!(
                        cos >= cos_floor,
                        "c={concurrency} kv={kv_format:?} act={act_format:?} lane {i} prefill cos={cos:.6} < {cos_floor}"
                    );
                    if require_exact_argmax {
                        assert_eq!(
                            argmax(&cpu_prefill_last[i]),
                            argmax(g_logits),
                            "c={concurrency} kv={kv_format:?} act={act_format:?} lane {i} prefill argmax mismatch"
                        );
                    }
                    assert_eq!(gpu_sessions[i].seq_len(), all_prompts[i].len());
                    next_tokens.push(argmax(&cpu_prefill_last[i]));
                }

                // 2. 4 rounds of batched decode (`forward_decode_batch`) across all `concurrency`
                //    lanes simultaneously, verifying each lane matches single-sequence CPU reference.
                for step in 0..4 {
                    let cpu_step_logits: Vec<Vec<f32>> = (0..concurrency)
                        .map(|i| cpu_ref.forward(&mut cpu_sessions[i], &[next_tokens[i]]))
                        .collect();
                    let gpu_step_flat = {
                        let mut lane_inputs: Vec<(&mut MiniCpm5Session, u32)> = gpu_sessions
                            .iter_mut()
                            .enumerate()
                            .map(|(i, s)| (s, next_tokens[i]))
                            .collect();
                        gpu.forward_decode_batch(&mut lane_inputs).unwrap()
                    };
                    assert_eq!(gpu_step_flat.len(), concurrency * vocab);

                    for i in 0..concurrency {
                        let g_row = &gpu_step_flat[i * vocab..(i + 1) * vocab];
                        let cos = cosine_sim(&cpu_step_logits[i], g_row);
                        assert!(
                            cos >= cos_floor,
                            "c={concurrency} kv={kv_format:?} act={act_format:?} step {step} lane {i} decode cos={cos:.6} < {cos_floor}"
                        );
                        if require_exact_argmax {
                            assert_eq!(
                                argmax(&cpu_step_logits[i]),
                                argmax(g_row),
                                "c={concurrency} kv={kv_format:?} act={act_format:?} step {step} lane {i} decode argmax mismatch"
                            );
                        }
                        next_tokens[i] = argmax(&cpu_step_logits[i]);
                    }
                }
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn open_auto_zero_cold_bytes_promotion_hotset_v2_and_prewarm() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = build_synthetic_checkpoint_ex(
            dir.path(),
            Some(QuantBits::Q4),
            false,
            false,
            false,
            4, // 2 dense + 2 MoE layers
            2, // first_k_dense_replace = 2
            16,
            4,
        );
        let weights = MiniCpm5Weights::open(dir.path(), cfg).unwrap();
        let opts = MiniCpm5OpenOptions {
            max_context_tokens: 256,
            max_batch_tokens: 64,
            max_lanes: 2,
            kv: MiniCpm5KvConfig {
                format: KvFormat::Bf16,
                page_size: 32,
                capacity_pages: Some(32),
            },
            activation_format: ActivationFormat::Bf16,
        };

        let mut full_model = MiniCpm5Model::from_weights_with_residency(
            &weights,
            opts,
            MiniCpm5ResidencyOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
            &[],
        )
        .unwrap();
        assert!(full_model.is_fully_promoted_resident());
        assert!(full_model.supports_lookahead_decode());
        assert!(!full_model.residency_plan().unwrap().is_streamed());

        let mut auto_model = MiniCpm5Model::from_weights_with_residency(
            &weights,
            opts,
            MiniCpm5ResidencyOptions::default().with_expert_residency(ExpertResidencyPolicy::Auto),
            &[],
        )
        .unwrap();
        let plan = auto_model.residency_plan().unwrap();
        assert!(plan.is_streamed());
        assert!(plan.is_identity_full_capacity());
        assert!(!auto_model.is_fully_promoted_resident());
        assert!(!auto_model.supports_lookahead_decode());
        {
            let st = auto_model.moe_stream.as_ref().unwrap().borrow();
            assert_eq!(st.transport.total_bytes_read(), 0);
            assert!(st.caches.iter().all(|c| c.resident_count() == 0));
            assert_eq!(st.pool.staging_bytes(), 0);
            assert_eq!(
                auto_model.resident_weight_bytes(),
                weights.non_expert_weight_bytes
                    + st.pool.resident_bytes() as u64
                    + st.stream_ws.resident_bytes() as u64
            );
        }

        // Verify 100.0% greedy parity across lazy loading and exact promotion transition.
        // Because `build_synthetic_checkpoint_ex` uses a monotonic router bias favoring
        // high-ID experts, also feed diverse prompt chunks to cover all reachable experts
        // and verify 100%-hit disjoint tail completion promotes cleanly.
        let mut full_sess = full_model.new_session();
        let mut auto_sess = auto_model.new_session();
        let mut next_tok = 3u32;
        for step in 0..16 {
            let full_logits = full_model
                .forward(&mut full_sess, &[next_tok], MiniCpm5LogitMode::LastRow)
                .unwrap();
            let auto_logits = auto_model
                .forward(&mut auto_sess, &[next_tok], MiniCpm5LogitMode::LastRow)
                .unwrap();
            assert_eq!(
                argmax(&full_logits),
                argmax(&auto_logits),
                "auto greedy mismatch on step {step} (promoted={})",
                auto_model.is_fully_promoted_resident()
            );
            next_tok = argmax(&full_logits);
        }

        // Export v2 hotset profile with sorted_mass from live decode statistics.
        assert!(auto_model
            .export_expert_hotset("digest-test", u64::MAX)
            .is_none());
        let profile = auto_model
            .export_expert_hotset("digest-test", 1)
            .expect("hotset profile");
        assert_eq!(profile.version, EXPERT_HOTSET_VERSION);
        assert_eq!(profile.num_layers, 2);
        assert!(profile.layers.iter().all(|l| !l.sorted_mass.is_empty()));

        // Invalid schema versions must be ignored cleanly (fail-open Ok(0)).
        let mut bad_ver = profile.clone();
        bad_ver.version = 0;
        assert_eq!(auto_model.prewarm_expert_hotset(&bad_ver).unwrap(), 0);
        bad_ver.version = EXPERT_HOTSET_VERSION + 1;
        assert_eq!(auto_model.prewarm_expert_hotset(&bad_ver).unwrap(), 0);

        // Prewarm a partially populated fresh model: verifies `free_slots` cap,
        // duplicate filtering, v2 profile acceptance, and greedy parity.
        let mut warm_model = MiniCpm5Model::from_weights_with_residency(
            &weights,
            opts,
            MiniCpm5ResidencyOptions::default().with_expert_residency(ExpertResidencyPolicy::Auto),
            &[],
        )
        .unwrap();
        let mut warm_sess = warm_model.new_session();
        let mut ref_sess = full_model.new_session();
        let _ = warm_model
            .forward(&mut warm_sess, &[3], MiniCpm5LogitMode::LastRow)
            .unwrap();
        let _ = full_model
            .forward(&mut ref_sess, &[3], MiniCpm5LogitMode::LastRow)
            .unwrap();
        let pre_resident: Vec<usize> = warm_model
            .moe_stream
            .as_ref()
            .unwrap()
            .borrow()
            .caches
            .iter()
            .map(MoeLayerCache::resident_count)
            .collect();
        let mut dup_profile = profile.clone();
        for layer_hs in &mut dup_profile.layers {
            if let Some(&first) = layer_hs.hot_experts.first() {
                layer_hs.hot_experts.insert(0, first);
            }
        }
        let prewarmed = warm_model.prewarm_expert_hotset(&dup_profile).unwrap();
        assert!(prewarmed > 0);
        let post_resident: Vec<usize> = warm_model
            .moe_stream
            .as_ref()
            .unwrap()
            .borrow()
            .caches
            .iter()
            .map(MoeLayerCache::resident_count)
            .collect();
        assert!(
            post_resident
                .iter()
                .zip(pre_resident.iter())
                .all(|(post, pre)| *post >= *pre),
            "prewarm must never evict existing residents: pre={pre_resident:?}, post={post_resident:?}"
        );
        let ref_l = full_model
            .forward(&mut ref_sess, &[7, 11], MiniCpm5LogitMode::LastRow)
            .unwrap();
        let warm_l = warm_model
            .forward(&mut warm_sess, &[7, 11], MiniCpm5LogitMode::LastRow)
            .unwrap();
        assert_eq!(argmax(&ref_l), argmax(&warm_l));

        // Seed 12 high-ID experts (leaving exactly `top_k = 4` cold tail experts per layer)
        // on a fresh Identity-Slot Auto model so the next decode step exercises 100%-hit
        // disjoint tail completion + async DMA overlap + in-place FullResident promotion.
        let mut tail_model = MiniCpm5Model::from_weights_with_residency(
            &weights,
            opts,
            MiniCpm5ResidencyOptions::default().with_expert_residency(ExpertResidencyPolicy::Auto),
            &[],
        )
        .unwrap();
        assert!(!tail_model.is_fully_promoted_resident());
        let mut tail_profile = profile.clone();
        for layer_hs in &mut tail_profile.layers {
            layer_hs.hot_experts = (4u32..16).collect();
        }
        let seeded = tail_model.prewarm_expert_hotset(&tail_profile).unwrap();
        assert_eq!(seeded, 24); // 2 layers * 12 experts
        assert!(!tail_model.is_fully_promoted_resident());

        let mut tail_sess = tail_model.new_session();
        let mut tail_ref_sess = full_model.new_session();
        let ref_transition = full_model
            .forward(&mut tail_ref_sess, &[3], MiniCpm5LogitMode::LastRow)
            .unwrap();
        let tail_transition = tail_model
            .forward(&mut tail_sess, &[3], MiniCpm5LogitMode::LastRow)
            .unwrap();
        assert_eq!(argmax(&ref_transition), argmax(&tail_transition));
        assert!(
            tail_model.is_fully_promoted_resident(),
            "expected 100%-hit disjoint tail completion to promote to FullResident"
        );
        assert!(tail_model.supports_lookahead_decode());
        // Verify subsequent decode step runs on the promoted zero-indirection path with exact parity.
        let tok_after = argmax(&ref_transition);
        let ref_post = full_model
            .forward(&mut tail_ref_sess, &[tok_after], MiniCpm5LogitMode::LastRow)
            .unwrap();
        let tail_post = tail_model
            .forward(&mut tail_sess, &[tok_after], MiniCpm5LogitMode::LastRow)
            .unwrap();
        assert_eq!(argmax(&ref_post), argmax(&tail_post));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn streamed_parity_across_caps_all_five_layouts_and_pread() {
        let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 3) % 60) as u32).collect();
        let cases: &[(&str, Option<QuantBits>, bool, bool, bool)] = &[
            ("Q4G64_stacked", Some(QuantBits::Q4), false, false, false),
            (
                "Q4G128_F32_stacked",
                Some(QuantBits::Q4),
                false,
                false,
                true,
            ),
            ("BF16_stacked", None, false, false, false),
            ("F32_stacked", None, false, true, false),
            ("BF16_unstacked", None, true, false, false),
            ("F32_unstacked", None, true, true, false),
        ];

        for &(label, quant, unstacked, dense_f32, g128_f32) in cases {
            let dir = tempfile::tempdir().unwrap();
            let cfg = build_synthetic_checkpoint_ex(
                dir.path(),
                quant,
                unstacked,
                dense_f32,
                g128_f32,
                2,
                1,
                16,
                4,
            );
            let weights = MiniCpm5Weights::open(dir.path(), cfg).unwrap();
            let index = weights.build_expert_disk_index().unwrap();
            let b_expert = index[0].bytes_per_expert;
            assert_eq!(
                weights.routed_expert_weight_bytes,
                (16 * b_expert) as u64,
                "{label} post-norm bytes mismatch"
            );

            let opts = MiniCpm5OpenOptions {
                max_context_tokens: 128,
                max_batch_tokens: 32,
                max_lanes: 2,
                kv: MiniCpm5KvConfig {
                    format: KvFormat::Bf16,
                    page_size: 32,
                    capacity_pages: Some(16),
                },
                activation_format: if dense_f32 {
                    ActivationFormat::Fp32
                } else {
                    ActivationFormat::Bf16
                },
            };

            let mut full = MiniCpm5Model::from_weights_with_residency(
                &weights,
                opts,
                MiniCpm5ResidencyOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::ForceResident),
                &[],
            )
            .unwrap();
            let mut full_sess = full.new_session();
            let full_prefill = full
                .forward(&mut full_sess, &prompt, MiniCpm5LogitMode::LastRow)
                .unwrap();
            let mut full_tokens = vec![argmax(&full_prefill)];
            for _ in 0..5 {
                let l = full
                    .forward(
                        &mut full_sess,
                        &[*full_tokens.last().unwrap()],
                        MiniCpm5LogitMode::LastRow,
                    )
                    .unwrap();
                full_tokens.push(argmax(&l));
            }

            // Test 100%, 50%, 25% (== top_k=4 for E=16) caps.
            for (cap_label, slot_cap) in [("100pct", 16usize), ("50pct", 8), ("topk_25pct", 4)] {
                let cap_bytes = slot_cap * b_expert;
                let mut stream = MiniCpm5Model::from_weights_with_residency(
                    &weights,
                    opts,
                    MiniCpm5ResidencyOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_bytes)),
                    &[],
                )
                .unwrap();
                let plan = stream.residency_plan().unwrap();
                assert!(plan.is_streamed());
                assert_eq!(plan.layer_slots, vec![slot_cap]);
                assert!(plan.total_streamed_bytes() <= cap_bytes);
                assert_eq!(
                    stream
                        .moe_stream
                        .as_ref()
                        .unwrap()
                        .borrow()
                        .pool
                        .staging_bytes(),
                    0
                );

                let mut s_sess = stream.new_session();
                let s_prefill = stream
                    .forward(&mut s_sess, &prompt, MiniCpm5LogitMode::LastRow)
                    .unwrap();
                assert_eq!(
                    argmax(&full_prefill),
                    argmax(&s_prefill),
                    "{label} {cap_label} prefill greedy mismatch"
                );
                for (step, &expected_tok) in full_tokens[..5].iter().enumerate() {
                    let s_l = stream
                        .forward(&mut s_sess, &[expected_tok], MiniCpm5LogitMode::LastRow)
                        .unwrap();
                    assert_eq!(
                        argmax(&s_l),
                        full_tokens[step + 1],
                        "{label} {cap_label} decode step {step} greedy mismatch"
                    );
                }
            }

            // Exercise explicit PreadTransport at 50% cap and slots == top_k for Q4G64 and Q4G128.
            if matches!(label, "Q4G64_stacked" | "Q4G128_F32_stacked") {
                for slot_cap in [8usize, 4usize] {
                    let cap_bytes = slot_cap * b_expert;
                    let mut pread_model = MiniCpm5Model::from_weights_with_residency_pread(
                        &weights,
                        opts,
                        MiniCpm5ResidencyOptions::default()
                            .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_bytes)),
                    )
                    .unwrap();
                    assert!(pread_model.moe_stream.as_ref().unwrap().borrow().is_pread);
                    let mut p_sess = pread_model.new_session();
                    let p_prefill = pread_model
                        .forward(&mut p_sess, &prompt, MiniCpm5LogitMode::LastRow)
                        .unwrap();
                    assert_eq!(
                        argmax(&full_prefill),
                        argmax(&p_prefill),
                        "{label} pread slot_cap={slot_cap} prefill greedy mismatch"
                    );
                    for (step, &expected_tok) in full_tokens[..4].iter().enumerate() {
                        let p_l = pread_model
                            .forward(&mut p_sess, &[expected_tok], MiniCpm5LogitMode::LastRow)
                            .unwrap();
                        assert_eq!(
                            argmax(&p_l),
                            full_tokens[step + 1],
                            "{label} pread slot_cap={slot_cap} decode step {step} greedy mismatch"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn lookahead_parity_and_mid_forward_io_error_releases_all_pins() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = build_synthetic_checkpoint_ex(
            dir.path(),
            Some(QuantBits::Q4),
            false,
            false,
            false,
            4, // 2 dense + 2 MoE layers -> exercises first_k_dense_replace = 2 lookahead
            2,
            16,
            4,
        );
        let weights = MiniCpm5Weights::open(dir.path(), cfg).unwrap();
        let index = weights.build_expert_disk_index().unwrap();
        let cap_bytes = index.iter().map(|i| 8 * i.bytes_per_expert).sum();
        let opts = MiniCpm5OpenOptions {
            max_context_tokens: 128,
            max_batch_tokens: 32,
            max_lanes: 1,
            kv: MiniCpm5KvConfig {
                format: KvFormat::Bf16,
                page_size: 32,
                capacity_pages: Some(16),
            },
            activation_format: ActivationFormat::Bf16,
        };
        let prompt: Vec<u32> = (0..20).map(|i| ((i * 3 + 7) % 60) as u32).collect();

        let mut full = MiniCpm5Model::from_weights_with_residency(
            &weights,
            opts,
            MiniCpm5ResidencyOptions::default()
                .with_expert_residency(ExpertResidencyPolicy::ForceResident),
            &[],
        )
        .unwrap();
        let mut f_sess = full.new_session();
        let f_logits = full
            .forward(&mut f_sess, &prompt, MiniCpm5LogitMode::LastRow)
            .unwrap();
        let expected_tok = argmax(&f_logits);

        // Lookahead enabled vs disabled must match ForceResident identically.
        for la_enabled in [false, true] {
            let mut m = MiniCpm5Model::from_weights_with_residency(
                &weights,
                opts,
                MiniCpm5ResidencyOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_bytes)),
                &[],
            )
            .unwrap();
            m.moe_stream
                .as_ref()
                .unwrap()
                .borrow_mut()
                .lookahead_enabled_override = Some(la_enabled);

            let mut s = m.new_session();
            let l = m
                .forward(&mut s, &prompt, MiniCpm5LogitMode::LastRow)
                .unwrap();
            assert_eq!(
                argmax(&l),
                expected_tok,
                "lookahead={la_enabled} greedy mismatch"
            );
            let st = m.moe_stream.as_ref().unwrap().borrow();
            if la_enabled {
                assert!(
                    st.lookahead_submissions > 0,
                    "expected L->L+1 lookahead submissions when enabled"
                );
            } else {
                assert_eq!(st.lookahead_submissions, 0);
            }
        }

        // Fault injection on lookahead DMA: Layer l succeeds and rolls back metadata cleanly.
        {
            let mut m = MiniCpm5Model::from_weights_with_residency(
                &weights,
                opts,
                MiniCpm5ResidencyOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_bytes)),
                &[],
            )
            .unwrap();
            {
                let mut st = m.moe_stream.as_ref().unwrap().borrow_mut();
                st.lookahead_enabled_override = Some(true);
                st.fault_next_lookahead_io = true;
            }
            let mut s = m.new_session();
            let l = m
                .forward(&mut s, &prompt, MiniCpm5LogitMode::LastRow)
                .unwrap();
            assert_eq!(argmax(&l), expected_tok);
            assert!(
                m.moe_stream.as_ref().unwrap().borrow().lookahead_rollbacks > 0,
                "expected lookahead rollback on injected lookahead IoError"
            );
        }

        // Fault injection on main wave DMA: returns Err(Io), releases ALL pins, recovers cleanly.
        for use_pread in [false, true] {
            let mut m = if use_pread {
                MiniCpm5Model::from_weights_with_residency_pread(
                    &weights,
                    opts,
                    MiniCpm5ResidencyOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_bytes)),
                )
                .unwrap()
            } else {
                MiniCpm5Model::from_weights_with_residency(
                    &weights,
                    opts,
                    MiniCpm5ResidencyOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::CappedBytes(cap_bytes)),
                    &[],
                )
                .unwrap()
            };
            m.moe_stream.as_ref().unwrap().borrow_mut().fault_next_io = true;
            let mut s = m.new_session();
            let err = m
                .forward(&mut s, &prompt, MiniCpm5LogitMode::LastRow)
                .unwrap_err();
            assert!(
                matches!(err, MiniCpm5ModelError::Io(_)),
                "use_pread={use_pread} expected IoError, got {err:?}"
            );
            {
                let st = m.moe_stream.as_ref().unwrap().borrow();
                assert!(!st.poisoned);
                assert!(st.pending_prefetch.is_none());
                for (l, c) in st.caches.iter().enumerate() {
                    assert_eq!(
                        c.pinned_slot_count(),
                        0,
                        "use_pread={use_pread} layer {l} leaked pinned slots after IoError"
                    );
                }
            }
            // Subsequent clean forward must succeed with 100.0% parity.
            let mut s2 = m.new_session();
            let ok_l = m
                .forward(&mut s2, &prompt, MiniCpm5LogitMode::LastRow)
                .unwrap();
            assert_eq!(
                argmax(&ok_l),
                expected_tok,
                "use_pread={use_pread} post-recovery greedy mismatch"
            );
        }
    }
}
