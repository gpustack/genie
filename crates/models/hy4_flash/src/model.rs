#![forbid(unsafe_code)]

//! Metal GPU inference runtime for `Hy4-flash` (`hy_v4_flash`):
//! - FP32 4-stream Hyper-Connections (`iHC`, `[T, 4, hidden_size]`).
//! - NVMe-streamed N-gram `Engram` lookup (`EngramHasher` + `EngramStore` +
//!   async `EngramPrefetcher`) and GPU 4-stream sqrt-sign gated residual injection.
//! - Hybrid Absorbed Multi-Head Latent Attention (`MLA`):
//!   - 30 sliding-window layers (`SWA`, 64 heads, `theta = 10_000`, O(1) ring).
//!   - 12 sparse layers (`DSA`, 32 heads, `theta = 10_000_000`, Compressed
//!     IndexPool with `kpool = 4`, `top_pools = 511`, `max_keys = 2048`).
//! - Layer 0 dense SwiGLU MLP + `post_fc2_norm` and Layers 1..41 512-expert
//!   `LatentMoE` (`routed_expert_down_proj` -> top-16 sigmoid/bias router with
//!   `ClampedSwiGlu(10.0)` -> `routed_expert_up_proj` + unclamped `shared_experts`
//!   -> `combine_output_norm`), supporting both `FullResident` and `MoeSlotPool`
//!   + `AnyIoTransport` wave-streamed expert execution.
//! - Multi-lane continuous batching decode and host-RAM `Hy4Checkpoint`
//!   snapshot/restore for prefix caching.

use std::fmt;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use blocks::engram::{
    mask_engram_valid, EngramError as BlocksEngramError, EngramHasher, EngramModuleSpec,
};
use blocks::gguf::{GgmlType, GgufTensorInfo};
use blocks::{
    plan_moe_residency_context_first, ContextFirstResidencyInputs, ExpertResidencyPolicy,
    LayerExpertSpec, MoeCacheError, MoeLayerCache, StepPhase, UmaResidencyPlan,
};
pub use blocks::{
    ExpertHotsetProfile, ExpertHotsetTracker, LayerHotset, EXPERT_HOTSET_FILENAME,
    EXPERT_HOTSET_SAVE_INTERVAL, EXPERT_HOTSET_VERSION, MIN_EXPERT_HOTSET_TOKENS,
};
use metal::dflash::{TOP_K_CHUNK_STAGE1_KERNEL, TOP_K_CHUNK_STAGE2_KERNEL, TOP_K_POOL_KERNEL};
#[cfg(all(test, feature = "device-tests"))]
use metal::io::PreadTransport;
use metal::io::{
    AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, IoSubmission, ShardReadSpan,
};
use metal::nn::dsa::{
    encode_dsa_idx_compact_kv_ivg, encode_dsa_idx_pool, encode_dsa_idx_pool_mrope,
    encode_dsa_idx_pool_tree, encode_dsa_idx_q_mrope, encode_dsa_idx_q_rope,
    encode_dsa_idx_q_rope_tree, encode_dsa_idx_score, encode_dsa_idx_score_tree,
    encode_dsa_idx_select, encode_dsa_idx_select_tree, encode_dsa_idx_store, required_dsa_kernels,
    DsaPoolShape, DsaQRopeShape, DsaScoreShape, DsaSelectShape, DsaStoreShape, DSA_IDX_DIM,
    DSA_IVG_ROW_DIM, DSA_POOL_RATIO,
};
use metal::nn::ggml_linear::{
    encode_ggml_embed_gather, encode_ggml_linear, GgmlLinearScratch, GgmlLinearShape, GgmlWeight,
    GgmlWeightFormat,
};
use metal::nn::ihc_engram::{
    encode_ihc_expand_4stream, encode_ihc_head_reduce, encode_ihc_post_scatter,
    encode_ihc_pre_reduce, encode_ngram_gate_apply_4stream, encode_ngram_per_head_norm,
    required_ihc_engram_kernels, IhcShape, NgramGateShape, NgramNormShape, NgramRowDtype,
    ENGRAM_EPS, IHC_NUM_STREAMS,
};
use metal::nn::loop_ops::{
    encode_add_f32, encode_bf16_matmul_f32_mma, encode_bf16_matmul_row_f32, encode_copy_f32,
    encode_moe_route_topk, required_loop_ops_kernels, MoeActivationKind, MoeExpertWeights,
    MoeGroupedWorkspace, MoeScoringKind, MAX_MOE_INDIRECT_GEMV_TOKENS,
};
use metal::nn::mla::{
    encode_mla_attend, encode_mla_attend_tree, encode_mla_compact_kv_tree, encode_mla_prep_q,
    encode_mla_prep_q_mrope, encode_mla_prep_q_tree, encode_mla_vup_gate, encode_mla_write_kv,
    encode_mla_write_kv_mrope, encode_mla_write_kv_tree, mla_splitk_workspace_bytes,
    required_mla_kernels, MlaAttendMode, MlaAttendShape, MlaPrepQShape, MlaQuantWeight,
    MlaTreeSpec, MlaVupGateShape, MlaWriteKvShape, MAX_MLA_TREE_NODES,
};
use metal::nn::moe::{
    encode_ggml_moe, encode_ggml_moe_wave, encode_moe_bucketed_gemm_tensor_wave_with_options,
    encode_moe_bucketed_gemm_tensor_with_epilogue, encode_moe_bucketed_gemm_tensor_with_options,
    encode_moe_bucketed_gemm_wave, encode_moe_bucketed_gemm_with_epilogue,
    encode_moe_combine_canonical, encode_moe_indirect_gemv_wave,
    encode_moe_indirect_gemv_with_epilogue, encode_moe_route_and_indirect_gemv_with_epilogue,
    GgmlMoeFormat, GgmlMoeWeightSlice, MoeCombineEpilogue, MoeTensorDispatchOptions,
};
use metal::nn::moe_pool::{
    MoeLayerSlotPool, MoeSlotPool, MoeSlotPrecision, MoeSlotWriteTarget, MoeSplitExpertOffsets,
    MoeSplitStagingBuffer, MoeStreamWorkspace, MoeW13Layout,
};
use metal::nn::relpos_prefill::MoeTensorPrefillScratch;
use metal::nn::{
    encode_embed_gather, encode_gdn_copy_f32_offsets, encode_linear_typed, encode_q5_matmul_row,
    encode_q6_matmul_row, encode_q8_matmul_row, encode_q8_matmul_skinny_f16,
    encode_q8_matmul_skinny_f16_fused2, encode_q8_matmul_skinny_f16_fused3, encode_rmsnorm,
    encode_skinny_f32_to_f16_rowsums, encode_swiglu_f32_to_f16_rowsums, ActivationFormat, Buffer,
    Device, EmbedWeight, Encoder, F32Act, GpuError, LinearParams, LinearScratch, LinearWeight,
    CONCAT2_F32_KERNEL, GDN_COPY_F32_KERNEL, Q4_DECODE_PAIR_KERNELS, Q4_DECODE_R2_KERNELS,
    Q4_ROW_GROUP_KERNEL, Q4_ROW_KERNEL, Q4_SKINNY_KERNELS, Q8_SKINNY_F16_KERNELS,
    VISION_SCALED_RESIDUAL_ADD_KERNEL,
};

use crate::config::{Hy4Config, Hy4ConfigError, Hy4LayerAttentionKind, Hy4MlpKind, QUANT_GROUP};
use crate::engram::{
    EngramCacheStats, EngramError, EngramPrefetchTicket, EngramPrefetcher, EngramStore,
    DEFAULT_GGUF_ENGRAM_CACHE_BYTES,
};
use crate::vision::{
    apply_hy4_engram_vision_mask, build_hy4_mrope_selector, Hy4MropePositions, Hy4VisionEncoder,
    Hy4VisionSpecialTokens, PreparedHy4Image, VisionError, HY4_VISION_KERNELS,
};
use crate::weights::{
    dequantize_affine_block, dequantize_ggml_q8_0_to_f32, ggml_type_to_weight_format,
    map_gguf_shard_zero_copy, read_gguf_tensor_f32_from_path, read_gguf_tensor_raw_from_path,
    DiskByteSpan, Dtype, ExpertLinear3d, ExpertW13Spans, ExpertWeightSpans,
    GgufLayerExpertDiskIndex, Hy4GgufWeights, Hy4Weights, LayerExpertDiskIndex, Linear2d,
    MappedCompressedIndexerWeights, MappedDenseMlpWeights, MappedHy4AttentionWeights,
    MappedHy4EngramLayerWeights, MappedHy4LayerWeights, MappedHy4MlpWeights, MappedIhcHead,
    MappedIhcLayer, MappedLatentMoeWeights, MappedMlaKvB, NocacheShardReaders, QuantBits,
    Quantized3d, TensorMeta, WeightsError,
};

/// Default maximum prefill chunk length (`512` tokens, divisible by DSA `kpool = 4`).
pub const DEFAULT_HY4_MAX_BATCH_TOKENS: usize = 512;

/// Default maximum context length (`8192` tokens) when not overridden by caller.
pub const DEFAULT_HY4_MAX_CONTEXT_TOKENS: usize = 8192;

/// Default maximum concurrent decode lanes (`8`).
pub const DEFAULT_HY4_MAX_LANES: usize = 8;

/// Default host-RAM Engram LRU row capacity (`65_536` rows = `12 MiB` BF16) when
/// `engram-store.json` specifies `cache_rows: 0`.
pub const DEFAULT_ENGRAM_CACHE_ROWS: usize = 65_536;

/// Maximum Split-K MLA partitions allocated in scratch workspace.
const MAX_MLA_SPLITS: usize = 16;

/// Kernel name for standard elementwise `silu(gate) * up` (`nn_core.metal`).
pub(crate) const SWIGLU_MUL_KERNEL: &str = "swiglu_mul";

/// Errors produced during [`Hy4FlashModel`] initialization, forward execution, or checkpointing.
#[derive(Debug)]
pub enum Hy4ModelError {
    /// Invalid `config.json` or `engram-store.json`.
    Config(Hy4ConfigError),
    /// Safetensors header, shape, or shard read failure.
    Weights(WeightsError),
    /// SigLIP2 + Perceive vision tower or multimodal MRoPE failure.
    Vision(VisionError),
    /// NVMe Engram table store failure.
    EngramStore(EngramError),
    /// Pure-Rust Engram hasher or norm failure.
    EngramHash(BlocksEngramError),
    /// UMA MoE residency planning or slot cache failure.
    MoeCache(MoeCacheError),
    /// Streamed MoE shard I/O transport failure.
    Io(IoError),
    /// Metal device, buffer, or kernel dispatch failure.
    Gpu(GpuError),
    /// Empty token batch or empty multi-lane decode slice.
    EmptyInput,
    /// Input token ID exceeds `0..vocab_size`.
    TokenOutOfVocabulary { token: u32, vocab_size: usize },
    /// Sequence position `pos + tokens` exceeds `session.max_context_tokens()`.
    ContextExceeded { requested: usize, limit: usize },
    /// Multi-lane decode batch exceeds `max_lanes` or `MAX_MOE_INDIRECT_GEMV_TOKENS`.
    TooManyLanes { requested: usize, limit: usize },
    /// Checkpoint or rollback state disagreed with model geometry.
    InvalidState(String),
}

impl fmt::Display for Hy4ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(formatter, "{e}"),
            Self::Weights(e) => write!(formatter, "{e}"),
            Self::Vision(e) => write!(formatter, "{e}"),
            Self::EngramStore(e) => write!(formatter, "{e}"),
            Self::EngramHash(e) => write!(formatter, "{e}"),
            Self::MoeCache(e) => write!(formatter, "{e}"),
            Self::Io(e) => write!(formatter, "{e}"),
            Self::Gpu(e) => write!(formatter, "{e}"),
            Self::EmptyInput => formatter.write_str("token input batch must be non-empty"),
            Self::TokenOutOfVocabulary { token, vocab_size } => write!(
                formatter,
                "token ID {token} is out of vocabulary bounds 0..{vocab_size}"
            ),
            Self::ContextExceeded { requested, limit } => write!(
                formatter,
                "context length {requested} exceeds session max_context_tokens {limit}"
            ),
            Self::TooManyLanes { requested, limit } => write!(
                formatter,
                "decode lane count {requested} exceeds max_lanes {limit}"
            ),
            Self::InvalidState(reason) => write!(formatter, "invalid Hy4 state: {reason}"),
        }
    }
}

impl std::error::Error for Hy4ModelError {}

impl From<Hy4ConfigError> for Hy4ModelError {
    fn from(value: Hy4ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<WeightsError> for Hy4ModelError {
    fn from(value: WeightsError) -> Self {
        Self::Weights(value)
    }
}

impl From<VisionError> for Hy4ModelError {
    fn from(value: VisionError) -> Self {
        Self::Vision(value)
    }
}

impl From<EngramError> for Hy4ModelError {
    fn from(value: EngramError) -> Self {
        Self::EngramStore(value)
    }
}

impl From<BlocksEngramError> for Hy4ModelError {
    fn from(value: BlocksEngramError) -> Self {
        Self::EngramHash(value)
    }
}

impl From<MoeCacheError> for Hy4ModelError {
    fn from(value: MoeCacheError) -> Self {
        Self::MoeCache(value)
    }
}

impl From<IoError> for Hy4ModelError {
    fn from(value: IoError) -> Self {
        Self::Io(value)
    }
}

impl From<GpuError> for Hy4ModelError {
    fn from(value: GpuError) -> Self {
        Self::Gpu(value)
    }
}

/// Output logit readout mode for [`Hy4FlashModel::forward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hy4LogitMode {
    /// Compute `hc_head -> norm -> lm_head` only for the final token row (`[vocab_size]`).
    LastToken,
    /// Compute `hc_head -> norm -> lm_head` for all `T` input tokens (`[T * vocab_size]`).
    AllTokens,
}

/// Alias matching the T6/T10 GGUF loader option naming convention.
pub type Hy4LoadOptions<'a> = Hy4OpenOptions<'a>;

/// Options controlling [`Hy4FlashModel`] GPU loading, KV sizing, and MoE UMA residency.
#[derive(Clone)]
pub struct Hy4OpenOptions<'a> {
    /// Default maximum context capacity per [`Hy4Session`] (`>= 64`).
    pub max_context_tokens: usize,
    /// Maximum tokens processed per GPU prefill chunk (`>= 4`, rounded to a multiple of `4`).
    pub max_batch_tokens: usize,
    /// Maximum concurrent decode lanes (`1..=16`).
    pub max_lanes: usize,
    /// MoE routed-expert UMA residency policy (`Auto`, `FullResident`, `Streamed`, `FixedSlotsPerLayer`).
    pub residency_policy: ExpertResidencyPolicy,
    /// Extra UMA bytes reserved for KV caches, speculative drafters, or runtime headroom.
    pub extra_reserve_bytes: usize,
    /// Optional [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap.
    pub auto_expert_pool_cap_bytes: Option<usize>,
    /// Optional [`ExpertHotsetProfile`] (v2 `sorted_mass`) for concave marginal-miss-bytes
    /// slot allocation across MoE layers.
    pub hotset_profile: Option<&'a ExpertHotsetProfile>,
    /// Optional host-RAM Engram LRU row cache capacity override.
    pub engram_cache_rows: Option<usize>,
    /// Linear prefill activation format (`Auto` by default).
    pub activation_format: ActivationFormat,
    /// Extra Metal kernel names to compile on device open.
    pub extra_kernels: &'a [&'static str],
    /// Whether to compute the deterministic SHA-256 `weight_identity`.
    pub compute_identity: bool,
    /// Disable asynchronous CPU/GPU/Engram overlap (`--no-async-schedule` /
    /// `GENIE_NO_ASYNC_SCHEDULE=1`): fetch Engram rows synchronously on demand
    /// and skip non-blocking mid-forward command-buffer splits.
    pub disable_async_schedule: bool,
    #[cfg(all(test, feature = "device-tests"))]
    pub(crate) force_pread_transport: bool,
}

impl Default for Hy4OpenOptions<'_> {
    fn default() -> Self {
        Self {
            max_context_tokens: DEFAULT_HY4_MAX_CONTEXT_TOKENS,
            max_batch_tokens: DEFAULT_HY4_MAX_BATCH_TOKENS,
            max_lanes: DEFAULT_HY4_MAX_LANES,
            residency_policy: ExpertResidencyPolicy::Auto,
            extra_reserve_bytes: 0,
            auto_expert_pool_cap_bytes: None,
            hotset_profile: None,
            engram_cache_rows: None,
            activation_format: ActivationFormat::Auto,
            extra_kernels: &[],
            compute_identity: false,
            disable_async_schedule: false,
            #[cfg(all(test, feature = "device-tests"))]
            force_pread_transport: false,
        }
    }
}

impl<'a> Hy4OpenOptions<'a> {
    /// Construct default [`Hy4OpenOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the default per-session maximum context length in tokens.
    pub const fn with_max_context_tokens(mut self, max_context_tokens: usize) -> Self {
        self.max_context_tokens = max_context_tokens;
        self
    }

    /// Set the maximum prefill chunk size in tokens.
    pub const fn with_max_batch_tokens(mut self, max_batch_tokens: usize) -> Self {
        self.max_batch_tokens = max_batch_tokens;
        self
    }

    /// Set the maximum concurrent decode lane count.
    pub const fn with_max_lanes(mut self, max_lanes: usize) -> Self {
        self.max_lanes = max_lanes;
        self
    }

    /// Set the MoE routed-expert UMA residency policy.
    pub const fn with_residency_policy(mut self, residency_policy: ExpertResidencyPolicy) -> Self {
        self.residency_policy = residency_policy;
        self
    }

    /// Reserve additional UMA bytes when planning `Auto` / `Streamed` MoE slot counts.
    pub const fn with_extra_reserve_bytes(mut self, extra_reserve_bytes: usize) -> Self {
        self.extra_reserve_bytes = extra_reserve_bytes;
        self
    }

    /// Set an optional [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap.
    pub const fn with_auto_expert_pool_cap_bytes(mut self, cap_bytes: Option<usize>) -> Self {
        self.auto_expert_pool_cap_bytes = cap_bytes;
        self
    }

    /// Attach an optional [`ExpertHotsetProfile`] (v2 `sorted_mass`) for concave
    /// marginal-miss-bytes slot allocation across MoE layers.
    pub const fn with_hotset_profile(
        mut self,
        hotset_profile: Option<&'a ExpertHotsetProfile>,
    ) -> Self {
        self.hotset_profile = hotset_profile;
        self
    }

    /// Override the host-RAM Engram LRU row capacity.
    pub const fn with_engram_cache_rows(mut self, cache_rows: usize) -> Self {
        self.engram_cache_rows = Some(cache_rows);
        self
    }

    /// Enable or disable SHA-256 `weight_identity` calculation on open.
    pub const fn with_compute_identity(mut self, compute_identity: bool) -> Self {
        self.compute_identity = compute_identity;
        self
    }

    /// Supply extra Metal kernel names to compile onto the device at open time.
    pub const fn with_extra_kernels(mut self, extra_kernels: &'a [&'static str]) -> Self {
        self.extra_kernels = extra_kernels;
        self
    }

    /// Disable asynchronous CPU/GPU/Engram overlap (`--no-async-schedule`).
    pub const fn with_disable_async_schedule(mut self, disable_async_schedule: bool) -> Self {
        self.disable_async_schedule = disable_async_schedule;
        self
    }
}

/// Exact GPU KV + DSA Indexer bytes per token across all non-SWA layers of `config`.
///
/// Each DSA/Full MLA layer stores:
/// - `kv_cache`: `(kv_lora_rank + qk_rope_head_dim) * 2` bytes/token (`1152` B), and
/// - when `use_dsa && use_compressed_indexer`:
///   - `ivg_cache`: `256 * 2 = 512` B/token, plus
///   - `pooled_cache`: `128 * 2 / 4 = 64` B/token.
///
/// Total on canonical `Hy4-flash` (12 DSA layers): `12 * 1728 = 20,736` bytes/token.
pub fn hy4_kv_bytes_per_token(config: &Hy4Config) -> usize {
    let tc = &config.text;
    let kv_row_bytes = (tc.kv_lora_rank + tc.qk_rope_head_dim) * size_of::<u16>();
    let dsa_extra_per_tok = if tc.use_dsa && tc.use_compressed_indexer {
        DSA_IVG_ROW_DIM * size_of::<u16>()
            + (DSA_IDX_DIM * size_of::<u16>()).div_ceil(DSA_POOL_RATIO)
    } else {
        0
    };
    let mut total = 0usize;
    for l in 0..tc.num_hidden_layers {
        if !tc.is_swa_layer(l) {
            total = total.saturating_add(kv_row_bytes + dsa_extra_per_tok);
        }
    }
    total
}

/// Fixed per-session SWA ring buffer bytes across all sliding-window layers of `config`.
pub fn hy4_swa_fixed_bytes_per_lane(config: &Hy4Config, max_batch_tokens: usize) -> usize {
    let tc = &config.text;
    let ring_capacity = tc.sliding_window.saturating_add(max_batch_tokens.max(16));
    let kv_row_bytes = (tc.kv_lora_rank + tc.qk_rope_head_dim) * size_of::<u16>();
    let swa_layers = (0..tc.num_hidden_layers)
        .filter(|&l| tc.is_swa_layer(l))
        .count();
    swa_layers
        .saturating_mul(ring_capacity)
        .saturating_mul(kv_row_bytes)
}

/// Collect all Metal kernels dispatched by [`Hy4FlashModel`], [`Hy4VisionEncoder`], and `DFly2`.
pub fn required_hy4_kernels() -> Vec<&'static str> {
    let mut out = required_loop_ops_kernels();
    out.push(Q4_ROW_KERNEL);
    out.push(Q4_ROW_GROUP_KERNEL);
    out.extend_from_slice(Q4_DECODE_PAIR_KERNELS);
    out.extend_from_slice(Q4_SKINNY_KERNELS);
    out.extend_from_slice(Q8_SKINNY_F16_KERNELS);
    out.extend_from_slice(Q4_DECODE_R2_KERNELS);
    out.push(SWIGLU_MUL_KERNEL);
    out.push("add");
    out.push(CONCAT2_F32_KERNEL);
    out.push(GDN_COPY_F32_KERNEL);
    out.push(VISION_SCALED_RESIDUAL_ADD_KERNEL);
    out.push(TOP_K_POOL_KERNEL);
    out.push(TOP_K_CHUNK_STAGE1_KERNEL);
    out.push(TOP_K_CHUNK_STAGE2_KERNEL);
    out.extend_from_slice(HY4_VISION_KERNELS);
    out.extend(required_mla_kernels());
    out.extend(required_dsa_kernels());
    out.extend(required_ihc_engram_kernels());
    out.sort_unstable();
    out.dedup();
    out
}

pub(crate) fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

pub(crate) struct ShardBuffers {
    shards: Vec<Option<Buffer>>,
}

impl ShardBuffers {
    pub(crate) fn empty() -> Self {
        Self { shards: Vec::new() }
    }

    pub(crate) fn from_weights(device: &Device, weights: &Hy4Weights) -> Self {
        let shards = weights
            .map_shards()
            .into_iter()
            .map(|mapped| {
                let shard = mapped?;
                let aligned_len = shard.aligned_mapping_len();
                if aligned_len == 0 {
                    return None;
                }
                let mapping = shard.mapping_clone();
                let ptr = std::ptr::NonNull::new(mapping.as_ptr() as *mut std::ffi::c_void)?;
                let slot = std::sync::Mutex::new(Some(mapping));
                device
                    .buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                        if let Ok(mut guard) = slot.lock() {
                            *guard = None;
                        }
                    })
                    .ok()
            })
            .collect();
        Self { shards }
    }
}

pub(crate) struct UploadContext<'a> {
    pub(crate) device: &'a Device,
    pub(crate) shards: &'a ShardBuffers,
    pub(crate) weights: &'a Hy4Weights,
    pub(crate) nocache: &'a NocacheShardReaders,
}

impl UploadContext<'_> {
    pub(crate) fn upload_raw(
        &self,
        meta: &TensorMeta,
        len: usize,
        alignment: usize,
    ) -> Result<Buffer, Hy4ModelError> {
        if len > 0 && len <= meta.byte_len {
            if let Ok(offset) = usize::try_from(meta.file_offset) {
                if alignment == 0 || offset.is_multiple_of(alignment) {
                    if let Some(Some(shard_buf)) = self.shards.shards.get(meta.shard_index) {
                        if let Ok(view) = self.device.buffer_view(shard_buf, offset, len) {
                            return Ok(view);
                        }
                    }
                }
            }
        }
        let raw = self.nocache.read_slice(meta, 0, len)?;
        Ok(self.device.buffer_from_bytes(&raw)?)
    }

    pub(crate) fn upload_f32(&self, meta: &TensorMeta) -> Result<Buffer, Hy4ModelError> {
        if meta.dtype == Dtype::F32 {
            return self.upload_raw(meta, meta.byte_len, 16);
        }
        let vals = self.weights.read_f32(meta)?;
        Ok(self.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
    }
}

pub(crate) enum GpuEmbed {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        vocab_size: usize,
        hidden_size: usize,
    },
    Ggml {
        buffer: Buffer,
        byte_offset: u64,
        byte_len: usize,
        format: GgmlWeightFormat,
        vocab_size: usize,
        hidden_size: usize,
    },
    Bf16 {
        table: Buffer,
        vocab_size: usize,
        hidden_size: usize,
    },
    F32 {
        table: Buffer,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl GpuEmbed {
    fn upload_gguf(
        device: &Device,
        path: &Path,
        shard_buf: Option<&Buffer>,
        info: &GgufTensorInfo,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self, Hy4ModelError> {
        let byte_len = usize::try_from(info.byte_len).map_err(|_| WeightsError::CorruptSpan {
            path: path.to_path_buf(),
            key: info.name.clone(),
        })?;
        match info.ggml_type {
            GgmlType::Bf16 => {
                let table =
                    if let (Some(sb), Ok(off)) = (shard_buf, usize::try_from(info.data_offset)) {
                        if off.is_multiple_of(16) {
                            if let Ok(view) = sb.byte_slice(off, byte_len) {
                                view
                            } else {
                                let raw = read_gguf_tensor_raw_from_path(path, info)?;
                                device.buffer_from_bytes(&raw)?
                            }
                        } else {
                            let raw = read_gguf_tensor_raw_from_path(path, info)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw = read_gguf_tensor_raw_from_path(path, info)?;
                        device.buffer_from_bytes(&raw)?
                    };
                Ok(Self::Bf16 {
                    table,
                    vocab_size,
                    hidden_size,
                })
            }
            GgmlType::F32 | GgmlType::F16 => {
                let vals = read_gguf_tensor_f32_from_path(path, info)?;
                Ok(Self::F32 {
                    table: device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?,
                    vocab_size,
                    hidden_size,
                })
            }
            ty => {
                let format = ggml_type_to_weight_format(ty).ok_or_else(|| {
                    WeightsError::UnsupportedQuantization(format!(
                        "unsupported GGML embedding dtype {ty} on '{}'",
                        info.name
                    ))
                })?;
                if let Some(sb) = shard_buf {
                    Ok(Self::Ggml {
                        buffer: sb.clone(),
                        byte_offset: info.data_offset,
                        byte_len,
                        format,
                        vocab_size,
                        hidden_size,
                    })
                } else {
                    let raw = read_gguf_tensor_raw_from_path(path, info)?;
                    Ok(Self::Ggml {
                        buffer: device.buffer_from_bytes(&raw)?,
                        byte_offset: 0,
                        byte_len,
                        format,
                        vocab_size,
                        hidden_size,
                    })
                }
            }
        }
    }
    fn upload(ctx: &UploadContext<'_>, linear: &Linear2d) -> Result<Self, Hy4ModelError> {
        match linear {
            Linear2d::Quantized(q) if q.scales.dtype == Dtype::Bf16 => Ok(Self::Affine {
                bits: q.bits,
                packed: ctx.upload_raw(&q.packed, q.packed.byte_len, 16)?,
                scales: ctx.upload_raw(&q.scales, q.scales.byte_len, 4)?,
                biases: ctx.upload_raw(&q.biases, q.biases.byte_len, 4)?,
                vocab_size: q.shape.0,
                hidden_size: q.shape.1,
            }),
            Linear2d::Quantized(q) => {
                let vals = ctx.weights.read_linear_2d_f32(linear)?;
                Ok(Self::F32 {
                    table: ctx.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?,
                    vocab_size: q.shape.0,
                    hidden_size: q.shape.1,
                })
            }
            Linear2d::Dense { weight, shape } => {
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        table: ctx.upload_raw(weight, weight.byte_len, 16)?,
                        vocab_size: shape.0,
                        hidden_size: shape.1,
                    })
                } else {
                    Ok(Self::F32 {
                        table: ctx.upload_f32(weight)?,
                        vocab_size: shape.0,
                        hidden_size: shape.1,
                    })
                }
            }
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Ggml { byte_len, .. } => *byte_len,
            Self::Bf16 { table, .. } | Self::F32 { table, .. } => table.len(),
        }
    }

    pub(crate) fn encode(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        tokens_u32: &Buffer,
        out_f32: &Buffer,
    ) -> Result<(), GpuError> {
        if let Self::Ggml {
            buffer,
            byte_offset,
            format,
            vocab_size,
            hidden_size,
            ..
        } = self
        {
            return encode_ggml_embed_gather(
                encoder,
                GgmlWeight::new(*format, buffer, *byte_offset),
                tokens_u32,
                out_f32,
                rows,
                *hidden_size,
                *vocab_size,
            );
        }
        let (vocab_size, hidden_size, weight) = match self {
            Self::Ggml { .. } => unreachable!(),
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
                vocab_size,
                hidden_size,
            } => {
                let w = match bits {
                    QuantBits::Q4 => EmbedWeight::Q4G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q5 => EmbedWeight::Q5G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q6 => EmbedWeight::Q6G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q8 => EmbedWeight::Q8G64 {
                        packed,
                        scales,
                        biases,
                    },
                };
                (*vocab_size, *hidden_size, w)
            }
            Self::Bf16 {
                table,
                vocab_size,
                hidden_size,
            } => (*vocab_size, *hidden_size, EmbedWeight::Bf16 { table }),
            Self::F32 {
                table,
                vocab_size,
                hidden_size,
            } => (*vocab_size, *hidden_size, EmbedWeight::F32 { table }),
        };
        encode_embed_gather(
            encoder,
            rows,
            vocab_size,
            hidden_size,
            weight,
            tokens_u32,
            out_f32,
        )?;
        Ok(())
    }
}

fn use_apple8_q8_skinny_f16(encoder: &Encoder<'_>, rows: usize) -> bool {
    (2..=8).contains(&rows)
        && !encoder.supports_q8_tensor_matmul()
        && !encoder.supports_moe_tensor_gemm()
        && encoder.supports_q8_skinny()
}

pub(crate) enum GpuLinear2d {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        out_features: usize,
        in_features: usize,
    },
    Ggml {
        buffer: Buffer,
        byte_offset: u64,
        byte_len: usize,
        format: GgmlWeightFormat,
        out_features: usize,
        in_features: usize,
    },
    Bf16 {
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
    F32 {
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
}

impl GpuLinear2d {
    pub(crate) fn upload_gguf(
        device: &Device,
        path: &Path,
        shard_buf: Option<&Buffer>,
        info: &GgufTensorInfo,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, Hy4ModelError> {
        let byte_len = usize::try_from(info.byte_len).map_err(|_| WeightsError::CorruptSpan {
            path: path.to_path_buf(),
            key: info.name.clone(),
        })?;
        match info.ggml_type {
            GgmlType::Bf16 => {
                let weight =
                    if let (Some(sb), Ok(off)) = (shard_buf, usize::try_from(info.data_offset)) {
                        if off.is_multiple_of(16) {
                            if let Ok(view) = sb.byte_slice(off, byte_len) {
                                view
                            } else {
                                let raw = read_gguf_tensor_raw_from_path(path, info)?;
                                device.buffer_from_bytes(&raw)?
                            }
                        } else {
                            let raw = read_gguf_tensor_raw_from_path(path, info)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw = read_gguf_tensor_raw_from_path(path, info)?;
                        device.buffer_from_bytes(&raw)?
                    };
                Ok(Self::Bf16 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            GgmlType::F32 => {
                let weight =
                    if let (Some(sb), Ok(off)) = (shard_buf, usize::try_from(info.data_offset)) {
                        if off.is_multiple_of(16) {
                            if let Ok(view) = sb.byte_slice(off, byte_len) {
                                view
                            } else {
                                let raw = read_gguf_tensor_raw_from_path(path, info)?;
                                device.buffer_from_bytes(&raw)?
                            }
                        } else {
                            let raw = read_gguf_tensor_raw_from_path(path, info)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw = read_gguf_tensor_raw_from_path(path, info)?;
                        device.buffer_from_bytes(&raw)?
                    };
                Ok(Self::F32 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            GgmlType::F16 => {
                let vals = read_gguf_tensor_f32_from_path(path, info)?;
                Ok(Self::F32 {
                    weight: device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?,
                    out_features,
                    in_features,
                })
            }
            ty => {
                let format = ggml_type_to_weight_format(ty).ok_or_else(|| {
                    WeightsError::UnsupportedQuantization(format!(
                        "unsupported GGML linear dtype {ty} on '{}'",
                        info.name
                    ))
                })?;
                if let Some(sb) = shard_buf {
                    let end = info.data_offset.checked_add(byte_len as u64);
                    if end.is_none_or(|e| e > sb.len() as u64) {
                        return Err(WeightsError::CorruptSpan {
                            path: path.to_path_buf(),
                            key: info.name.clone(),
                        }
                        .into());
                    }
                    Ok(Self::Ggml {
                        buffer: sb.clone(),
                        byte_offset: info.data_offset,
                        byte_len,
                        format,
                        out_features,
                        in_features,
                    })
                } else {
                    let raw = read_gguf_tensor_raw_from_path(path, info)?;
                    Ok(Self::Ggml {
                        buffer: device.buffer_from_bytes(&raw)?,
                        byte_offset: 0,
                        byte_len,
                        format,
                        out_features,
                        in_features,
                    })
                }
            }
        }
    }

    /// Split a fused `[5 * out_features, in_features]` GGUF `engram_kv.weight` tensor
    /// into 5 zero-copy row-slab [`GpuLinear2d`] views (`4` keys + `1` value).
    fn upload_gguf_row_slabs<const N: usize>(
        device: &Device,
        path: &Path,
        shard_buf: Option<&Buffer>,
        info: &GgufTensorInfo,
        slab_out_features: usize,
        in_features: usize,
    ) -> Result<[Self; N], Hy4ModelError> {
        let total_out = N * slab_out_features;
        let full = Self::upload_gguf(device, path, shard_buf, info, total_out, in_features)?;
        let mut out = Vec::with_capacity(N);
        for s in 0..N {
            let item = match &full {
                Self::Bf16 { weight, .. } => {
                    let slab_bytes = slab_out_features * in_features * 2;
                    let expected_total = N.checked_mul(slab_bytes).ok_or_else(|| {
                        WeightsError::ShapeDisagreement {
                            key: info.name.clone(),
                            reason: "BF16 slab byte size overflow".to_string(),
                        }
                    })?;
                    if weight.len() != expected_total {
                        return Err(WeightsError::ShapeDisagreement {
                            key: info.name.clone(),
                            reason: format!(
                                "expected {} bytes for {N} BF16 slabs, got {}",
                                expected_total,
                                weight.len()
                            ),
                        }
                        .into());
                    }
                    let off = s * slab_bytes;
                    let view = if off.is_multiple_of(16) {
                        weight.byte_slice(off, slab_bytes)?
                    } else {
                        let slice =
                            weight
                                .as_bytes()
                                .get(off..off + slab_bytes)
                                .ok_or_else(|| WeightsError::CorruptSpan {
                                    path: path.to_path_buf(),
                                    key: info.name.clone(),
                                })?;
                        device.buffer_from_bytes(slice)?
                    };
                    Self::Bf16 {
                        weight: view,
                        out_features: slab_out_features,
                        in_features,
                    }
                }
                Self::F32 { weight, .. } => {
                    let slab_bytes = slab_out_features * in_features * 4;
                    let expected_total = N.checked_mul(slab_bytes).ok_or_else(|| {
                        WeightsError::ShapeDisagreement {
                            key: info.name.clone(),
                            reason: "F32 slab byte size overflow".to_string(),
                        }
                    })?;
                    if weight.len() != expected_total {
                        return Err(WeightsError::ShapeDisagreement {
                            key: info.name.clone(),
                            reason: format!(
                                "expected {} bytes for {N} F32 slabs, got {}",
                                expected_total,
                                weight.len()
                            ),
                        }
                        .into());
                    }
                    let off = s * slab_bytes;
                    let view = if off.is_multiple_of(16) {
                        weight.byte_slice(off, slab_bytes)?
                    } else {
                        let slice =
                            weight
                                .as_bytes()
                                .get(off..off + slab_bytes)
                                .ok_or_else(|| WeightsError::CorruptSpan {
                                    path: path.to_path_buf(),
                                    key: info.name.clone(),
                                })?;
                        device.buffer_from_bytes(slice)?
                    };
                    Self::F32 {
                        weight: view,
                        out_features: slab_out_features,
                        in_features,
                    }
                }
                Self::Ggml {
                    buffer,
                    byte_offset,
                    byte_len,
                    format,
                    ..
                } => {
                    let row_stride = format.row_bytes(in_features)?;
                    let slab_bytes = slab_out_features * row_stride;
                    let expected_total = N.checked_mul(slab_bytes).ok_or_else(|| {
                        WeightsError::ShapeDisagreement {
                            key: info.name.clone(),
                            reason: "GGML slab byte size overflow".to_string(),
                        }
                    })?;
                    if *byte_len != expected_total {
                        return Err(WeightsError::ShapeDisagreement {
                            key: info.name.clone(),
                            reason: format!(
                                "expected {} bytes for {N} GGML slabs, got {}",
                                expected_total, byte_len
                            ),
                        }
                        .into());
                    }
                    let slab_off = byte_offset
                        .checked_add((s * slab_bytes) as u64)
                        .ok_or_else(|| WeightsError::CorruptSpan {
                            path: path.to_path_buf(),
                            key: info.name.clone(),
                        })?;
                    if slab_off
                        .checked_add(slab_bytes as u64)
                        .is_none_or(|end| end > buffer.len() as u64)
                    {
                        return Err(WeightsError::CorruptSpan {
                            path: path.to_path_buf(),
                            key: info.name.clone(),
                        }
                        .into());
                    }
                    Self::Ggml {
                        buffer: buffer.clone(),
                        byte_offset: slab_off,
                        byte_len: slab_bytes,
                        format: *format,
                        out_features: slab_out_features,
                        in_features,
                    }
                }
                Self::Affine { .. } => unreachable!(),
            };
            out.push(item);
        }
        Ok(out
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact slab count")))
    }
    pub(crate) fn upload(
        ctx: &UploadContext<'_>,
        linear: &Linear2d,
    ) -> Result<Self, Hy4ModelError> {
        match linear {
            Linear2d::Quantized(q) => {
                if q.scales.dtype == Dtype::Bf16 {
                    Ok(Self::Affine {
                        bits: q.bits,
                        packed: ctx.upload_raw(&q.packed, q.packed.byte_len, 16)?,
                        scales: ctx.upload_raw(&q.scales, q.scales.byte_len, 4)?,
                        biases: ctx.upload_raw(&q.biases, q.biases.byte_len, 4)?,
                        out_features: q.shape.0,
                        in_features: q.shape.1,
                    })
                } else {
                    // `compressed_indexer.key_{gate,value}_projection` (`[128, 128]`) carries
                    // `F32` scales/biases; dequantizing once at upload (`64 KiB`) preserves
                    // bit-exact FP32 scale/bias arithmetic without BF16 rounding.
                    let vals = ctx.weights.read_linear_2d_f32(linear)?;
                    Ok(Self::F32 {
                        weight: ctx.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?,
                        out_features: q.shape.0,
                        in_features: q.shape.1,
                    })
                }
            }
            Linear2d::Dense { weight, shape } => {
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        weight: ctx.upload_raw(weight, weight.byte_len, 16)?,
                        out_features: shape.0,
                        in_features: shape.1,
                    })
                } else {
                    Ok(Self::F32 {
                        weight: ctx.upload_f32(weight)?,
                        out_features: shape.0,
                        in_features: shape.1,
                    })
                }
            }
        }
    }

    fn upload_dense_meta(
        ctx: &UploadContext<'_>,
        meta: &TensorMeta,
    ) -> Result<Self, Hy4ModelError> {
        let out_features = meta.shape[0];
        let in_features = meta.shape[1];
        if meta.dtype == Dtype::Bf16 {
            Ok(Self::Bf16 {
                weight: ctx.upload_raw(meta, meta.byte_len, 16)?,
                out_features,
                in_features,
            })
        } else {
            Ok(Self::F32 {
                weight: ctx.upload_f32(meta)?,
                out_features,
                in_features,
            })
        }
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Ggml { byte_len, .. } => *byte_len,
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.len(),
        }
    }

    pub(crate) fn as_q8_skinny_f16_parts(
        &self,
    ) -> Option<(&Buffer, &Buffer, &Buffer, usize, usize)> {
        match self {
            Self::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } if *out_features >= 64 && in_features.is_multiple_of(QUANT_GROUP) => {
                Some((packed, scales, biases, *out_features, *in_features))
            }
            _ => None,
        }
    }

    fn encode_with_ws(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        x_f32: &Buffer,
        out_f32: &Buffer,
        ws: &Hy4ForwardWorkspace,
    ) -> Result<(), GpuError> {
        if use_apple8_q8_skinny_f16(encoder, rows) {
            if let Some((packed, scales, biases, out_features, in_features)) =
                self.as_q8_skinny_f16_parts()
            {
                encode_skinny_f32_to_f16_rowsums(
                    encoder,
                    rows,
                    in_features,
                    x_f32,
                    &ws.act_half,
                    &ws.skinny_row_sums,
                )?;
                return encode_q8_matmul_skinny_f16(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    &ws.act_half,
                    &ws.skinny_row_sums,
                    packed,
                    scales,
                    biases,
                    Some(&ws.q8_ks4_partials),
                    out_f32,
                );
            }
        }
        self.encode(encoder, rows, x_f32, out_f32, Some(&ws.act_half))
    }

    pub(crate) fn encode(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        x_f32: &Buffer,
        out_f32: &Buffer,
        activation_scratch: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } => {
                let bufs = [x_f32, packed, scales, biases, out_f32];
                let weight = match bits {
                    QuantBits::Q4 => LinearWeight::Q4G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q5 => {
                        if *out_features < 64 {
                            return encode_q5_matmul_row(
                                encoder,
                                rows,
                                *out_features,
                                *in_features,
                                bufs,
                            );
                        }
                        LinearWeight::Q5G64 {
                            packed,
                            scales,
                            biases,
                        }
                    }
                    QuantBits::Q6 => {
                        if *out_features < 64 {
                            return encode_q6_matmul_row(
                                encoder,
                                rows,
                                *out_features,
                                *in_features,
                                bufs,
                            );
                        }
                        LinearWeight::Q6G64 {
                            packed,
                            scales,
                            biases,
                        }
                    }
                    QuantBits::Q8 => {
                        if *out_features < 64 {
                            return encode_q8_matmul_row(
                                encoder,
                                rows,
                                *out_features,
                                *in_features,
                                bufs,
                            );
                        }
                        LinearWeight::Q8G64 {
                            packed,
                            scales,
                            biases,
                        }
                    }
                };
                let f32_act = F32Act::new(x_f32.clone(), rows, *in_features)?;
                let scratch = LinearScratch::new().with_activation(activation_scratch);
                encode_linear_typed(
                    encoder,
                    LinearParams::f32_out(rows, *out_features, *in_features),
                    f32_act.into(),
                    weight,
                    out_f32,
                    scratch,
                )?;
                Ok(())
            }
            Self::Ggml {
                buffer,
                byte_offset,
                format,
                out_features,
                in_features,
                ..
            } => {
                let shape = GgmlLinearShape::new(*format, rows, *out_features, *in_features)?;
                encode_ggml_linear(
                    encoder,
                    shape,
                    x_f32,
                    GgmlWeight::new(*format, buffer, *byte_offset),
                    out_f32,
                    GgmlLinearScratch {
                        x_half: activation_scratch,
                        w_tiled: None,
                    },
                )?;
                Ok(())
            }
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => {
                if rows <= 1 {
                    encode_bf16_matmul_row_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x_f32,
                        weight,
                        out_f32,
                    )
                } else {
                    encode_bf16_matmul_f32_mma(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x_f32,
                        weight,
                        out_f32,
                    )
                }
            }
            Self::F32 {
                weight,
                out_features,
                in_features,
            } => {
                let f32_act = F32Act::new(x_f32.clone(), rows, *in_features)?;
                encode_linear_typed(
                    encoder,
                    LinearParams::f32_out(rows, *out_features, *in_features),
                    f32_act.into(),
                    LinearWeight::F32 { weight },
                    out_f32,
                    LinearScratch::new(),
                )?;
                Ok(())
            }
        }
    }

    /// High-precision FP32-input matmul used for MoE router `gate.weight` so top-16
    /// expert selection never drifts due to FP16 activation quantization.
    fn encode_router_f32(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        x_f32: &Buffer,
        out_f32: &Buffer,
    ) -> Result<(), GpuError> {
        match self {
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => {
                if rows <= 1 {
                    encode_bf16_matmul_row_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x_f32,
                        weight,
                        out_f32,
                    )
                } else {
                    encode_bf16_matmul_f32_mma(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x_f32,
                        weight,
                        out_f32,
                    )
                }
            }
            _ => self.encode(encoder, rows, x_f32, out_f32, None),
        }
    }

    /// Score a shortlist of `candidate_ids` rows of this linear projection directly from
    /// UMA shared memory (`scores_out[i] = dot(W[candidate_ids[i]], hidden_f32)`).
    ///
    /// Used by `DFly2` to score `rv = 256` shortlisted `lm_head` rows against each
    /// autoregressively corrected hidden state without re-running a full-vocabulary GEMV.
    pub(crate) fn score_candidates_host(
        &self,
        hidden_f32: &[f32],
        candidate_ids: &[u32],
        scores_out: &mut [f32],
    ) -> Result<(), Hy4ModelError> {
        if candidate_ids.len() != scores_out.len() {
            return Err(Hy4ModelError::InvalidState(format!(
                "candidate_ids len ({}) != scores_out len ({})",
                candidate_ids.len(),
                scores_out.len()
            )));
        }
        #[inline]
        fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
            let bits = u32::from(u16::from_le_bytes([lo, hi])) << 16;
            f32::from_bits(bits)
        }

        match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } => {
                if hidden_f32.len() != *in_features {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "hidden_f32 len ({}) != in_features ({in_features})",
                        hidden_f32.len()
                    )));
                }
                let groups = *in_features / QUANT_GROUP;
                let row_packed_bytes = bits.packed_words(*in_features) * 4;
                let row_sb_bytes = groups * 2;
                let p_all = packed.as_bytes();
                let s_all = scales.as_bytes();
                let b_all = biases.as_bytes();

                // Precompute per-group activation sums once across all candidates.
                let mut group_sums = vec![0.0f32; groups];
                for (g, sum_slot) in group_sums.iter_mut().enumerate() {
                    let x_grp = &hidden_f32[g * QUANT_GROUP..(g + 1) * QUANT_GROUP];
                    let mut s = 0.0f32;
                    for &xv in x_grp {
                        s += xv;
                    }
                    *sum_slot = s;
                }

                for (&cid, out_slot) in candidate_ids.iter().zip(scores_out.iter_mut()) {
                    let row = cid as usize;
                    if row >= *out_features {
                        return Err(Hy4ModelError::TokenOutOfVocabulary {
                            token: cid,
                            vocab_size: *out_features,
                        });
                    }
                    let p_row = &p_all[row * row_packed_bytes..(row + 1) * row_packed_bytes];
                    let s_row = &s_all[row * row_sb_bytes..(row + 1) * row_sb_bytes];
                    let b_row = &b_all[row * row_sb_bytes..(row + 1) * row_sb_bytes];

                    match bits {
                        QuantBits::Q8 => {
                            let mut total = 0.0f32;
                            for (g, &g_sum) in group_sums.iter().enumerate() {
                                let scale = bf16_le_to_f32(s_row[2 * g], s_row[2 * g + 1]);
                                let bias = bf16_le_to_f32(b_row[2 * g], b_row[2 * g + 1]);
                                let p_grp = &p_row[g * QUANT_GROUP..(g + 1) * QUANT_GROUP];
                                let x_grp = &hidden_f32[g * QUANT_GROUP..(g + 1) * QUANT_GROUP];
                                let mut d0 = 0.0f32;
                                let mut d1 = 0.0f32;
                                let mut d2 = 0.0f32;
                                let mut d3 = 0.0f32;
                                let mut d4 = 0.0f32;
                                let mut d5 = 0.0f32;
                                let mut d6 = 0.0f32;
                                let mut d7 = 0.0f32;
                                for (pc, xc) in p_grp
                                    .as_chunks::<8>()
                                    .0
                                    .iter()
                                    .zip(x_grp.as_chunks::<8>().0.iter())
                                {
                                    d0 = f32::from(pc[0]).mul_add(xc[0], d0);
                                    d1 = f32::from(pc[1]).mul_add(xc[1], d1);
                                    d2 = f32::from(pc[2]).mul_add(xc[2], d2);
                                    d3 = f32::from(pc[3]).mul_add(xc[3], d3);
                                    d4 = f32::from(pc[4]).mul_add(xc[4], d4);
                                    d5 = f32::from(pc[5]).mul_add(xc[5], d5);
                                    d6 = f32::from(pc[6]).mul_add(xc[6], d6);
                                    d7 = f32::from(pc[7]).mul_add(xc[7], d7);
                                }
                                let dot = (d0 + d1) + (d2 + d3) + (d4 + d5) + (d6 + d7);
                                total = dot.mul_add(scale, bias.mul_add(g_sum, total));
                            }
                            *out_slot = total;
                        }
                        QuantBits::Q4 => {
                            let mut total = 0.0f32;
                            for (g, &g_sum) in group_sums.iter().enumerate() {
                                let scale = bf16_le_to_f32(s_row[2 * g], s_row[2 * g + 1]);
                                let bias = bf16_le_to_f32(b_row[2 * g], b_row[2 * g + 1]);
                                let p_grp =
                                    &p_row[g * (QUANT_GROUP / 2)..(g + 1) * (QUANT_GROUP / 2)];
                                let x_grp = &hidden_f32[g * QUANT_GROUP..(g + 1) * QUANT_GROUP];
                                let mut d0 = 0.0f32;
                                let mut d1 = 0.0f32;
                                let mut d2 = 0.0f32;
                                let mut d3 = 0.0f32;
                                for (pc, xc) in p_grp
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .zip(x_grp.as_chunks::<8>().0.iter())
                                {
                                    d0 = f32::from(pc[0] & 0x0f).mul_add(xc[0], d0);
                                    d1 = f32::from(pc[0] >> 4).mul_add(xc[1], d1);
                                    d2 = f32::from(pc[1] & 0x0f).mul_add(xc[2], d2);
                                    d3 = f32::from(pc[1] >> 4).mul_add(xc[3], d3);
                                    d0 = f32::from(pc[2] & 0x0f).mul_add(xc[4], d0);
                                    d1 = f32::from(pc[2] >> 4).mul_add(xc[5], d1);
                                    d2 = f32::from(pc[3] & 0x0f).mul_add(xc[6], d2);
                                    d3 = f32::from(pc[3] >> 4).mul_add(xc[7], d3);
                                }
                                let dot = (d0 + d1) + (d2 + d3);
                                total = dot.mul_add(scale, bias.mul_add(g_sum, total));
                            }
                            *out_slot = total;
                        }
                        QuantBits::Q5 | QuantBits::Q6 => {
                            let row_w = dequantize_affine_block(
                                *bits,
                                Dtype::Bf16,
                                p_row,
                                s_row,
                                b_row,
                                1,
                                *in_features,
                            )?;
                            let mut total = 0.0f32;
                            for (&w, &x) in row_w.iter().zip(hidden_f32.iter()) {
                                total += w * x;
                            }
                            *out_slot = total;
                        }
                    }
                }
                Ok(())
            }
            Self::Ggml { .. } => Err(Hy4ModelError::InvalidState(
                "score_candidates_host is only used by schema_version 1 shortlist drafters"
                    .to_string(),
            )),
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => {
                if hidden_f32.len() != *in_features {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "hidden_f32 len ({}) != in_features ({in_features})",
                        hidden_f32.len()
                    )));
                }
                let raw = weight.as_bytes();
                let row_bytes = *in_features * 2;
                for (&cid, out_slot) in candidate_ids.iter().zip(scores_out.iter_mut()) {
                    let row = cid as usize;
                    if row >= *out_features {
                        return Err(Hy4ModelError::TokenOutOfVocabulary {
                            token: cid,
                            vocab_size: *out_features,
                        });
                    }
                    let w_row = &raw[row * row_bytes..(row + 1) * row_bytes];
                    let mut total = 0.0f32;
                    for (pair, &x) in w_row.as_chunks::<2>().0.iter().zip(hidden_f32.iter()) {
                        total += bf16_le_to_f32(pair[0], pair[1]) * x;
                    }
                    *out_slot = total;
                }
                Ok(())
            }
            Self::F32 {
                weight,
                out_features,
                in_features,
            } => {
                if hidden_f32.len() != *in_features {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "hidden_f32 len ({}) != in_features ({in_features})",
                        hidden_f32.len()
                    )));
                }
                let raw = weight.as_bytes();
                let row_bytes = *in_features * 4;
                for (&cid, out_slot) in candidate_ids.iter().zip(scores_out.iter_mut()) {
                    let row = cid as usize;
                    if row >= *out_features {
                        return Err(Hy4ModelError::TokenOutOfVocabulary {
                            token: cid,
                            vocab_size: *out_features,
                        });
                    }
                    let w_row = &raw[row * row_bytes..(row + 1) * row_bytes];
                    let mut total = 0.0f32;
                    for (chunk, &x) in w_row.as_chunks::<4>().0.iter().zip(hidden_f32.iter()) {
                        total += f32::from_le_bytes(*chunk) * x;
                    }
                    *out_slot = total;
                }
                Ok(())
            }
        }
    }
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) as u16) | u16::from((bits & 0x007F_FFFF) != 0);
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

pub(crate) enum GpuMla3d {
    Q8G64 {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    Q4G64 {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    Bf16 {
        weights: Buffer,
    },
}

impl GpuMla3d {
    /// Zero-copy bind (`BF16`) or read-only CPU dequant (`Q8_0` / `F32` / `F16` -> `BF16`)
    /// for GGUF `blk.{l}.attn_k_b.weight` (`[qk_nope, kv_lora, H]`) and `attn_v_b.weight`
    /// (`[kv_lora, v_dim, H]`) — zero transpose and zero dirty `MAP_PRIVATE` pages!
    pub(crate) fn upload_gguf(
        device: &Device,
        path: &Path,
        shard_buf: Option<&Buffer>,
        info: &GgufTensorInfo,
    ) -> Result<Self, Hy4ModelError> {
        let byte_len = usize::try_from(info.byte_len).map_err(|_| WeightsError::CorruptSpan {
            path: path.to_path_buf(),
            key: info.name.clone(),
        })?;
        match info.ggml_type {
            GgmlType::Bf16 => {
                let weights =
                    if let (Some(sb), Ok(off)) = (shard_buf, usize::try_from(info.data_offset)) {
                        if off.is_multiple_of(16) {
                            if let Ok(view) = sb.byte_slice(off, byte_len) {
                                view
                            } else {
                                let raw = read_gguf_tensor_raw_from_path(path, info)?;
                                device.buffer_from_bytes(&raw)?
                            }
                        } else {
                            let raw = read_gguf_tensor_raw_from_path(path, info)?;
                            device.buffer_from_bytes(&raw)?
                        }
                    } else {
                        let raw = read_gguf_tensor_raw_from_path(path, info)?;
                        device.buffer_from_bytes(&raw)?
                    };
                Ok(Self::Bf16 { weights })
            }
            GgmlType::Q8_0 => {
                let elems_u64 = info
                    .dims
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| WeightsError::CorruptSpan {
                        path: path.to_path_buf(),
                        key: info.name.clone(),
                    })?;
                let elems = usize::try_from(elems_u64).map_err(|_| WeightsError::CorruptSpan {
                    path: path.to_path_buf(),
                    key: info.name.clone(),
                })?;
                let raw = read_gguf_tensor_raw_from_path(path, info)?;
                let vals = dequantize_ggml_q8_0_to_f32(&raw, elems, &info.name)?;
                let bf16_bytes: Vec<u8> = vals
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_rne(v).to_le_bytes())
                    .collect();
                Ok(Self::Bf16 {
                    weights: device.buffer_from_bytes(&bf16_bytes)?,
                })
            }
            GgmlType::F32 | GgmlType::F16 => {
                let vals = read_gguf_tensor_f32_from_path(path, info)?;
                let bf16_bytes: Vec<u8> = vals
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_rne(v).to_le_bytes())
                    .collect();
                Ok(Self::Bf16 {
                    weights: device.buffer_from_bytes(&bf16_bytes)?,
                })
            }
            other => Err(WeightsError::UnsupportedQuantization(format!(
                "unsupported MLA 3D GGUF dtype {other} on '{}'",
                info.name
            ))
            .into()),
        }
    }

    pub(crate) fn upload(
        ctx: &UploadContext<'_>,
        tensor: &ExpertLinear3d,
    ) -> Result<Self, Hy4ModelError> {
        match tensor {
            ExpertLinear3d::Quantized(q)
                if q.scales.dtype == Dtype::Bf16
                    && matches!(q.bits, QuantBits::Q8 | QuantBits::Q4) =>
            {
                let packed = ctx.upload_raw(&q.packed, q.packed.byte_len, 16)?;
                let scales = ctx.upload_raw(&q.scales, q.scales.byte_len, 4)?;
                let biases = ctx.upload_raw(&q.biases, q.biases.byte_len, 4)?;
                match q.bits {
                    QuantBits::Q8 => Ok(Self::Q8G64 {
                        packed,
                        scales,
                        biases,
                    }),
                    QuantBits::Q4 => Ok(Self::Q4G64 {
                        packed,
                        scales,
                        biases,
                    }),
                    _ => unreachable!(),
                }
            }
            ExpertLinear3d::Quantized(q) => {
                let p = ctx.nocache.read_slice(&q.packed, 0, q.packed.byte_len)?;
                let s = ctx.nocache.read_slice(&q.scales, 0, q.scales.byte_len)?;
                let b = ctx.nocache.read_slice(&q.biases, 0, q.biases.byte_len)?;
                let vals = crate::weights::dequantize_affine_block(
                    q.bits,
                    q.scales.dtype,
                    &p,
                    &s,
                    &b,
                    q.shape.0 * q.shape.1,
                    q.shape.2,
                )?;
                let bf16_bytes: Vec<u8> = vals
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_rne(v).to_le_bytes())
                    .collect();
                Ok(Self::Bf16 {
                    weights: ctx.device.buffer_from_bytes(&bf16_bytes)?,
                })
            }
            ExpertLinear3d::Dense { weight, .. } => {
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        weights: ctx.upload_raw(weight, weight.byte_len, 16)?,
                    })
                } else {
                    let vals = ctx.weights.read_f32(weight)?;
                    let bf16_bytes: Vec<u8> = vals
                        .into_iter()
                        .flat_map(|v| f32_to_bf16_rne(v).to_le_bytes())
                        .collect();
                    Ok(Self::Bf16 {
                        weights: ctx.device.buffer_from_bytes(&bf16_bytes)?,
                    })
                }
            }
            ExpertLinear3d::SplitHalves(_) | ExpertLinear3d::SplitInterleaved { .. } => {
                Err(WeightsError::ShapeDisagreement {
                    key: "<mla_3d>".to_string(),
                    reason: "MLA 3D projection cannot be split".to_string(),
                }
                .into())
            }
        }
    }

    /// Upload MLA `embed_q` (`[heads, kv_lora_rank, qk_nope_head_dim]`) and
    /// `unembed_out` (`[heads, v_head_dim, kv_lora_rank]`) from either pre-split
    /// 3D tensors or a fused 2D `kv_b_proj` (`[heads * (qk_nope + v_dim), kv_lora_rank]`).
    pub(crate) fn upload_kv_b(
        ctx: &UploadContext<'_>,
        kv_b: &MappedMlaKvB,
    ) -> Result<(Self, Self), Hy4ModelError> {
        match kv_b {
            MappedMlaKvB::Split {
                embed_q,
                unembed_out,
            } => Ok((Self::upload(ctx, embed_q)?, Self::upload(ctx, unembed_out)?)),
            MappedMlaKvB::Fused {
                kv_b_proj,
                num_heads,
                qk_nope_head_dim,
                v_head_dim,
                kv_lora_rank,
            } => {
                let rows = *num_heads * (*qk_nope_head_dim + *v_head_dim);
                let cols = *kv_lora_rank;
                let bf16_matrix: Vec<u16> = match kv_b_proj.as_ref() {
                    Linear2d::Dense { weight, .. } if weight.dtype == Dtype::Bf16 => {
                        let raw = ctx.nocache.read_slice(weight, 0, weight.byte_len)?;
                        raw.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| u16::from_le_bytes(c))
                            .collect()
                    }
                    Linear2d::Dense { weight, .. } => {
                        let vals = ctx.weights.read_f32(weight)?;
                        vals.into_iter().map(f32_to_bf16_rne).collect()
                    }
                    Linear2d::Quantized(q) => {
                        let p = ctx.nocache.read_slice(&q.packed, 0, q.packed.byte_len)?;
                        let s = ctx.nocache.read_slice(&q.scales, 0, q.scales.byte_len)?;
                        let b = ctx.nocache.read_slice(&q.biases, 0, q.biases.byte_len)?;
                        let vals = dequantize_affine_block(
                            q.bits,
                            q.scales.dtype,
                            &p,
                            &s,
                            &b,
                            rows,
                            cols,
                        )?;
                        vals.into_iter().map(f32_to_bf16_rne).collect()
                    }
                };

                let head_stride = *qk_nope_head_dim + *v_head_dim;
                let mut embed_q_bytes =
                    Vec::with_capacity(*num_heads * *kv_lora_rank * *qk_nope_head_dim * 2);
                let mut unembed_bytes =
                    Vec::with_capacity(*num_heads * *v_head_dim * *kv_lora_rank * 2);

                for h in 0..*num_heads {
                    let head_row_base = h * head_stride;
                    // `embed_q[h]` is `W_UK[h]^T` with shape `[kv_lora_rank, qk_nope_head_dim]`.
                    for r in 0..*kv_lora_rank {
                        for d in 0..*qk_nope_head_dim {
                            let val = bf16_matrix[(head_row_base + d) * cols + r];
                            embed_q_bytes.extend_from_slice(&val.to_le_bytes());
                        }
                    }
                    // `unembed_out[h]` is `W_UV[h]` with shape `[v_head_dim, kv_lora_rank]`.
                    for v in 0..*v_head_dim {
                        let row_start = (head_row_base + *qk_nope_head_dim + v) * cols;
                        for r in 0..*kv_lora_rank {
                            let val = bf16_matrix[row_start + r];
                            unembed_bytes.extend_from_slice(&val.to_le_bytes());
                        }
                    }
                }

                Ok((
                    Self::Bf16 {
                        weights: ctx.device.buffer_from_bytes(&embed_q_bytes)?,
                    },
                    Self::Bf16 {
                        weights: ctx.device.buffer_from_bytes(&unembed_bytes)?,
                    },
                ))
            }
        }
    }

    pub(crate) fn as_view(&self) -> MlaQuantWeight<'_> {
        match self {
            Self::Q8G64 {
                packed,
                scales,
                biases,
            } => MlaQuantWeight::Q8G64 {
                packed,
                scales,
                biases,
            },
            Self::Q4G64 {
                packed,
                scales,
                biases,
            } => MlaQuantWeight::Q4G64 {
                packed,
                scales,
                biases,
            },
            Self::Bf16 { weights } => MlaQuantWeight::Bf16 { weights },
        }
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        match self {
            Self::Q8G64 {
                packed,
                scales,
                biases,
            }
            | Self::Q4G64 {
                packed,
                scales,
                biases,
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weights } => weights.len(),
        }
    }
}

fn interleave_single_expert_rows(
    gate: &[u8],
    up: &[u8],
    half_rows: usize,
    row_bytes: usize,
    dst: &mut [u8],
) {
    debug_assert_eq!(gate.len(), half_rows * row_bytes);
    debug_assert_eq!(up.len(), half_rows * row_bytes);
    debug_assert_eq!(dst.len(), 2 * half_rows * row_bytes);
    for r in 0..half_rows {
        let src_start = r * row_bytes;
        let src_end = src_start + row_bytes;
        let g_dst = (2 * r) * row_bytes;
        let u_dst = (2 * r + 1) * row_bytes;
        dst[g_dst..g_dst + row_bytes].copy_from_slice(&gate[src_start..src_end]);
        dst[u_dst..u_dst + row_bytes].copy_from_slice(&up[src_start..src_end]);
    }
}

fn convert_f32_bytes_to_bf16(raw_f32: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw_f32.len() / 2);
    for chunk in raw_f32.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

enum GpuExperts3d {
    Affine {
        bits: u32,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    Bf16 {
        weight: Buffer,
    },
    F32 {
        weight: Buffer,
    },
}

impl GpuExperts3d {
    fn upload_fused(
        ctx: &UploadContext<'_>,
        experts: &ExpertLinear3d,
    ) -> Result<Self, Hy4ModelError> {
        match experts {
            ExpertLinear3d::Quantized(q) => {
                let packed = ctx.upload_raw(&q.packed, q.packed.byte_len, 16)?;
                let (scales, biases) = if q.scales.dtype == Dtype::Bf16 {
                    (
                        ctx.upload_raw(&q.scales, q.scales.byte_len, 4)?,
                        ctx.upload_raw(&q.biases, q.biases.byte_len, 4)?,
                    )
                } else {
                    let s_f32 = ctx.nocache.read_slice(&q.scales, 0, q.scales.byte_len)?;
                    let b_f32 = ctx.nocache.read_slice(&q.biases, 0, q.biases.byte_len)?;
                    (
                        ctx.device
                            .buffer_from_bytes(&convert_f32_bytes_to_bf16(&s_f32))?,
                        ctx.device
                            .buffer_from_bytes(&convert_f32_bytes_to_bf16(&b_f32))?,
                    )
                };
                Ok(Self::Affine {
                    bits: q.bits.bits(),
                    packed,
                    scales,
                    biases,
                })
            }
            ExpertLinear3d::Dense { weight, .. } => {
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        weight: ctx.upload_raw(weight, weight.byte_len, 16)?,
                    })
                } else {
                    Ok(Self::F32 {
                        weight: ctx.upload_f32(weight)?,
                    })
                }
            }
            ExpertLinear3d::SplitHalves(inner) => Self::upload_split_halves(ctx, inner.as_ref()),
            ExpertLinear3d::SplitInterleaved { gate, up } => {
                Self::upload_split_pair(ctx, gate.as_ref(), up.as_ref())
            }
        }
    }

    /// Stream `SplitHalves` (`[num_experts, 2 * half_rows, in]`) expert-by-expert via
    /// `F_NOCACHE` `pread` and row-interleave directly into Metal buffers using `< 3 MiB`
    /// host scratch so 51.9 GiB of `gate_up_proj` never pollutes page cache or duplicates RAM.
    fn upload_split_halves(
        ctx: &UploadContext<'_>,
        inner: &ExpertLinear3d,
    ) -> Result<Self, Hy4ModelError> {
        match inner {
            ExpertLinear3d::Quantized(q) => Self::upload_split_quantized_pair(ctx, q, None),
            ExpertLinear3d::Dense {
                weight,
                shape: (num_exp, two_half, in_f),
            } => {
                let half_rows = *two_half / 2;
                let elem_bytes = if weight.dtype == Dtype::Bf16 { 2 } else { 4 };
                let dst_row_bytes = *in_f * elem_bytes;
                let exp_dst_bytes = *two_half * dst_row_bytes;
                let mut dst_buf = ctx.device.buffer(*num_exp * exp_dst_bytes)?;
                let mut dst_exp = vec![0u8; exp_dst_bytes];
                if weight.dtype == Dtype::Bf16 {
                    let mut raw_exp = vec![0u8; exp_dst_bytes];
                    for e in 0..*num_exp {
                        let file_off = weight.file_offset + (e * exp_dst_bytes) as u64;
                        ctx.nocache.read_exact_at(
                            weight.shard_index,
                            file_off,
                            &weight.name,
                            &mut raw_exp,
                        )?;
                        let half_b = exp_dst_bytes / 2;
                        interleave_single_expert_rows(
                            &raw_exp[..half_b],
                            &raw_exp[half_b..],
                            half_rows,
                            dst_row_bytes,
                            &mut dst_exp,
                        );
                        dst_buf.write_range(e * exp_dst_bytes, &dst_exp)?;
                    }
                    Ok(Self::Bf16 { weight: dst_buf })
                } else {
                    let all_f32 = ctx.weights.read_f32(weight)?;
                    let all_bytes = f32_slice_to_bytes(&all_f32);
                    for e in 0..*num_exp {
                        let raw_exp = &all_bytes[e * exp_dst_bytes..(e + 1) * exp_dst_bytes];
                        let half_b = exp_dst_bytes / 2;
                        interleave_single_expert_rows(
                            &raw_exp[..half_b],
                            &raw_exp[half_b..],
                            half_rows,
                            dst_row_bytes,
                            &mut dst_exp,
                        );
                        dst_buf.write_range(e * exp_dst_bytes, &dst_exp)?;
                    }
                    Ok(Self::F32 { weight: dst_buf })
                }
            }
            _ => Err(WeightsError::ShapeDisagreement {
                key: "<split_halves>".to_string(),
                reason: "nested split w13 layout is unsupported".to_string(),
            }
            .into()),
        }
    }

    fn upload_split_pair(
        ctx: &UploadContext<'_>,
        gate: &ExpertLinear3d,
        up: &ExpertLinear3d,
    ) -> Result<Self, Hy4ModelError> {
        match (gate, up) {
            (ExpertLinear3d::Quantized(qg), ExpertLinear3d::Quantized(qu)) => {
                Self::upload_split_quantized_pair(ctx, qg, Some(qu))
            }
            (
                ExpertLinear3d::Dense {
                    weight: wg,
                    shape: (num_exp, half_rows, in_f),
                },
                ExpertLinear3d::Dense { weight: wu, .. },
            ) => {
                let elem_bytes = if wg.dtype == Dtype::Bf16 && wu.dtype == Dtype::Bf16 {
                    2
                } else {
                    4
                };
                let row_bytes = *in_f * elem_bytes;
                let half_exp = *half_rows * row_bytes;
                let full_exp = 2 * half_exp;
                let mut dst_buf = ctx.device.buffer(*num_exp * full_exp)?;
                let mut dst_exp = vec![0u8; full_exp];
                if elem_bytes == 2 {
                    let mut raw_g = vec![0u8; half_exp];
                    let mut raw_u = vec![0u8; half_exp];
                    for e in 0..*num_exp {
                        ctx.nocache.read_exact_at(
                            wg.shard_index,
                            wg.file_offset + (e * half_exp) as u64,
                            &wg.name,
                            &mut raw_g,
                        )?;
                        ctx.nocache.read_exact_at(
                            wu.shard_index,
                            wu.file_offset + (e * half_exp) as u64,
                            &wu.name,
                            &mut raw_u,
                        )?;
                        interleave_single_expert_rows(
                            &raw_g,
                            &raw_u,
                            *half_rows,
                            row_bytes,
                            &mut dst_exp,
                        );
                        dst_buf.write_range(e * full_exp, &dst_exp)?;
                    }
                    Ok(Self::Bf16 { weight: dst_buf })
                } else {
                    let fg = f32_slice_to_bytes(&ctx.weights.read_f32(wg)?);
                    let fu = f32_slice_to_bytes(&ctx.weights.read_f32(wu)?);
                    for e in 0..*num_exp {
                        interleave_single_expert_rows(
                            &fg[e * half_exp..(e + 1) * half_exp],
                            &fu[e * half_exp..(e + 1) * half_exp],
                            *half_rows,
                            row_bytes,
                            &mut dst_exp,
                        );
                        dst_buf.write_range(e * full_exp, &dst_exp)?;
                    }
                    Ok(Self::F32 { weight: dst_buf })
                }
            }
            _ => Err(WeightsError::ShapeDisagreement {
                key: "<split_pair>".to_string(),
                reason: "split gate_proj and up_proj must share quantized or dense format"
                    .to_string(),
            }
            .into()),
        }
    }

    /// Shared per-expert streaming interleave for both `SplitHalves` (`qu == None`) and
    /// `SplitInterleaved` (`qu == Some`).
    fn upload_split_quantized_pair(
        ctx: &UploadContext<'_>,
        qg: &Quantized3d,
        qu: Option<&Quantized3d>,
    ) -> Result<Self, Hy4ModelError> {
        let (num_exp, rows_g, in_f) = qg.shape;
        let half_rows = if qu.is_some() { rows_g } else { rows_g / 2 };
        let p_row = qg.bits.packed_words(in_f) * 4;
        let sb_groups = in_f / QUANT_GROUP;
        let dst_sb_row = sb_groups * 2;
        let src_sb_row = sb_groups * qg.scales.dtype.width();

        let half_p = half_rows * p_row;
        let full_p = 2 * half_p;
        let half_src_sb = half_rows * src_sb_row;
        let half_dst_sb = half_rows * dst_sb_row;
        let full_dst_sb = 2 * half_dst_sb;

        let mut packed_buf = ctx.device.buffer(num_exp * full_p)?;
        let mut scales_buf = ctx.device.buffer(num_exp * full_dst_sb)?;
        let mut biases_buf = ctx.device.buffer(num_exp * full_dst_sb)?;

        let mut gp = vec![0u8; half_p];
        let mut up = vec![0u8; half_p];
        let mut dst_p = vec![0u8; full_p];

        let mut g_sb_raw = vec![0u8; half_src_sb];
        let mut u_sb_raw = vec![0u8; half_src_sb];
        let mut dst_sb = vec![0u8; full_dst_sb];

        for e in 0..num_exp {
            if let Some(qu_meta) = qu {
                ctx.nocache.read_exact_at(
                    qg.packed.shard_index,
                    qg.packed.file_offset + (e * half_p) as u64,
                    &qg.packed.name,
                    &mut gp,
                )?;
                ctx.nocache.read_exact_at(
                    qu_meta.packed.shard_index,
                    qu_meta.packed.file_offset + (e * half_p) as u64,
                    &qu_meta.packed.name,
                    &mut up,
                )?;
            } else {
                let base = qg.packed.file_offset + (e * full_p) as u64;
                ctx.nocache
                    .read_exact_at(qg.packed.shard_index, base, &qg.packed.name, &mut gp)?;
                ctx.nocache.read_exact_at(
                    qg.packed.shard_index,
                    base + half_p as u64,
                    &qg.packed.name,
                    &mut up,
                )?;
            }
            interleave_single_expert_rows(&gp, &up, half_rows, p_row, &mut dst_p);
            packed_buf.write_range(e * full_p, &dst_p)?;

            for (g_meta, u_meta_opt, dst_target) in [
                (&qg.scales, qu.map(|u| &u.scales), &mut scales_buf),
                (&qg.biases, qu.map(|u| &u.biases), &mut biases_buf),
            ] {
                if let Some(u_meta) = u_meta_opt {
                    ctx.nocache.read_exact_at(
                        g_meta.shard_index,
                        g_meta.file_offset + (e * half_src_sb) as u64,
                        &g_meta.name,
                        &mut g_sb_raw,
                    )?;
                    ctx.nocache.read_exact_at(
                        u_meta.shard_index,
                        u_meta.file_offset + (e * half_src_sb) as u64,
                        &u_meta.name,
                        &mut u_sb_raw,
                    )?;
                } else {
                    let base = g_meta.file_offset + (e * 2 * half_src_sb) as u64;
                    ctx.nocache.read_exact_at(
                        g_meta.shard_index,
                        base,
                        &g_meta.name,
                        &mut g_sb_raw,
                    )?;
                    ctx.nocache.read_exact_at(
                        g_meta.shard_index,
                        base + half_src_sb as u64,
                        &g_meta.name,
                        &mut u_sb_raw,
                    )?;
                }
                if g_meta.dtype == Dtype::Bf16 {
                    interleave_single_expert_rows(
                        &g_sb_raw,
                        &u_sb_raw,
                        half_rows,
                        dst_sb_row,
                        &mut dst_sb,
                    );
                } else {
                    let g_bf16 = convert_f32_bytes_to_bf16(&g_sb_raw);
                    let u_bf16 = convert_f32_bytes_to_bf16(&u_sb_raw);
                    interleave_single_expert_rows(
                        &g_bf16,
                        &u_bf16,
                        half_rows,
                        dst_sb_row,
                        &mut dst_sb,
                    );
                }
                dst_target.write_range(e * full_dst_sb, &dst_sb)?;
            }
        }

        Ok(Self::Affine {
            bits: qg.bits.bits(),
            packed: packed_buf,
            scales: scales_buf,
            biases: biases_buf,
        })
    }

    fn as_view(&self) -> MoeExpertWeights<'_> {
        match self {
            Self::Affine {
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
            Self::Bf16 { weight } => MoeExpertWeights::Bf16 { weight },
            Self::F32 { weight } => MoeExpertWeights::F32 { weight },
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weight } | Self::F32 { weight } => weight.len(),
        }
    }
}

struct GpuIhcLayer {
    hc_base: Buffer,
    hc_fn: Buffer,
    hc_scale: Buffer,
}

impl GpuIhcLayer {
    fn upload(ctx: &UploadContext<'_>, mapped: &MappedIhcLayer) -> Result<Self, Hy4ModelError> {
        Ok(Self {
            hc_base: ctx.upload_f32(&mapped.hc_base)?,
            hc_fn: ctx.upload_f32(&mapped.hc_fn)?,
            hc_scale: ctx.upload_f32(&mapped.hc_scale)?,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.hc_base.len() + self.hc_fn.len() + self.hc_scale.len()
    }
}

struct GpuIhcHead {
    hc_head_base: Buffer,
    hc_head_fn: Buffer,
    hc_head_scale: Buffer,
}

impl GpuIhcHead {
    fn upload(ctx: &UploadContext<'_>, mapped: &MappedIhcHead) -> Result<Self, Hy4ModelError> {
        Ok(Self {
            hc_head_base: ctx.upload_f32(&mapped.hc_head_base)?,
            hc_head_fn: ctx.upload_f32(&mapped.hc_head_fn)?,
            hc_head_scale: ctx.upload_f32(&mapped.hc_head_scale)?,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.hc_head_base.len() + self.hc_head_fn.len() + self.hc_head_scale.len()
    }
}

struct GpuCompressedIndexer {
    query_projection: GpuLinear2d,
    head_weight_projection: GpuLinear2d,
    token_key_projection: GpuLinear2d,
    token_key_norm: Buffer,
    key_gate_projection: GpuLinear2d,
    key_value_projection: GpuLinear2d,
    key_norm: Buffer,
    intra_group_ape: Buffer,
    num_heads: usize,
    index_topk: usize,
    top_pools: usize,
}

impl GpuCompressedIndexer {
    fn upload(
        ctx: &UploadContext<'_>,
        mapped: &MappedCompressedIndexerWeights,
        config: &Hy4Config,
    ) -> Result<Self, Hy4ModelError> {
        let num_heads = config.text.indexer_num_heads();
        let index_topk = config.text.indexer_topk();
        let ratio = config.text.indexer_compress_ratio();
        let top_pools = (index_topk / ratio.max(1)).saturating_sub(1).max(1);
        Ok(Self {
            query_projection: GpuLinear2d::upload(ctx, &mapped.query_projection)?,
            head_weight_projection: GpuLinear2d::upload(ctx, &mapped.head_weight_projection)?,
            token_key_projection: GpuLinear2d::upload(ctx, &mapped.token_key_projection)?,
            token_key_norm: ctx.upload_f32(&mapped.token_key_norm)?,
            key_gate_projection: GpuLinear2d::upload(ctx, &mapped.key_gate_projection)?,
            key_value_projection: GpuLinear2d::upload(ctx, &mapped.key_value_projection)?,
            key_norm: ctx.upload_f32(&mapped.key_norm)?,
            intra_group_ape: ctx.upload_f32(&mapped.intra_group_ape)?,
            num_heads,
            index_topk,
            top_pools,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.query_projection.resident_bytes()
            + self.head_weight_projection.resident_bytes()
            + self.token_key_projection.resident_bytes()
            + self.token_key_norm.len()
            + self.key_gate_projection.resident_bytes()
            + self.key_value_projection.resident_bytes()
            + self.key_norm.len()
            + self.intra_group_ape.len()
    }
}

struct GpuAttention {
    num_heads: usize,
    theta: f32,
    q_a_proj: GpuLinear2d,
    q_a_layernorm: Buffer,
    q_b_proj: GpuLinear2d,
    kv_a_proj_with_mqa: GpuLinear2d,
    kv_a_layernorm: Buffer,
    embed_q: GpuMla3d,
    unembed_out: GpuMla3d,
    linear_gate: GpuLinear2d,
    o_proj: GpuLinear2d,
    post_proj_norm: Option<Buffer>,
    learnable_sink: Buffer,
    indexer: Option<GpuCompressedIndexer>,
}

impl GpuAttention {
    fn upload(
        ctx: &UploadContext<'_>,
        layer_idx: usize,
        mapped: &MappedHy4AttentionWeights,
        config: &Hy4Config,
    ) -> Result<Self, Hy4ModelError> {
        let tc = &config.text;
        let is_swa = tc.is_swa_layer(layer_idx);
        let num_heads = tc.layer_num_heads(layer_idx);
        let rope_key = if is_swa {
            "sliding_attention"
        } else {
            match tc.layer_attention_kind(layer_idx) {
                Some(Hy4LayerAttentionKind::Dsa) => "deepseek_sparse_attention",
                _ => "full_attention",
            }
        };
        let theta = tc
            .rope_parameters
            .get(rope_key)
            .or_else(|| tc.rope_parameters.values().next())
            .map(|p| p.rope_theta as f32)
            .unwrap_or(10_000.0);

        let linear_gate_meta = mapped.linear_gate.as_ref().ok_or_else(|| {
            Hy4ModelError::InvalidState(format!(
                "layer {layer_idx} missing gated MLA linear_gate.weight"
            ))
        })?;
        let post_proj_norm = match &mapped.post_proj_norm {
            Some(m) => Some(ctx.upload_f32(m)?),
            None => None,
        };
        let learnable_sink = match &mapped.learnable_sink_param {
            Some(m) => ctx.upload_f32(m)?,
            None => ctx
                .device
                .buffer_from_bytes(&f32_slice_to_bytes(&vec![f32::NEG_INFINITY; num_heads]))?,
        };
        let indexer = match &mapped.compressed_indexer {
            Some(ci) => Some(GpuCompressedIndexer::upload(ctx, ci, config)?),
            None => None,
        };

        let (embed_q, unembed_out) = GpuMla3d::upload_kv_b(ctx, &mapped.kv_b)?;
        Ok(Self {
            num_heads,
            theta,
            q_a_proj: GpuLinear2d::upload(ctx, &mapped.q_a_proj)?,
            q_a_layernorm: ctx.upload_f32(&mapped.q_a_layernorm)?,
            q_b_proj: GpuLinear2d::upload(ctx, &mapped.q_b_proj)?,
            kv_a_proj_with_mqa: GpuLinear2d::upload(ctx, &mapped.kv_a_proj_with_mqa)?,
            kv_a_layernorm: ctx.upload_f32(&mapped.kv_a_layernorm)?,
            embed_q,
            unembed_out,
            linear_gate: GpuLinear2d::upload(ctx, linear_gate_meta)?,
            o_proj: GpuLinear2d::upload(ctx, &mapped.o_proj)?,
            post_proj_norm,
            learnable_sink,
            indexer,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.q_a_proj.resident_bytes()
            + self.q_a_layernorm.len()
            + self.q_b_proj.resident_bytes()
            + self.kv_a_proj_with_mqa.resident_bytes()
            + self.kv_a_layernorm.len()
            + self.embed_q.resident_bytes()
            + self.unembed_out.resident_bytes()
            + self.linear_gate.resident_bytes()
            + self.o_proj.resident_bytes()
            + self.post_proj_norm.as_ref().map_or(0, Buffer::len)
            + self.learnable_sink.len()
            + self
                .indexer
                .as_ref()
                .map_or(0, GpuCompressedIndexer::resident_bytes)
    }
}

struct GpuDenseMlp {
    gate_proj: GpuLinear2d,
    up_proj: GpuLinear2d,
    down_proj: GpuLinear2d,
    post_norm: Option<Buffer>,
    intermediate_size: usize,
}

impl GpuDenseMlp {
    fn upload(
        ctx: &UploadContext<'_>,
        mapped: &MappedDenseMlpWeights,
    ) -> Result<Self, Hy4ModelError> {
        let intermediate_size = mapped.gate_proj.shape().0;
        let post_norm = match &mapped.post_norm {
            Some(m) => Some(ctx.upload_f32(m)?),
            None => None,
        };
        Ok(Self {
            gate_proj: GpuLinear2d::upload(ctx, &mapped.gate_proj)?,
            up_proj: GpuLinear2d::upload(ctx, &mapped.up_proj)?,
            down_proj: GpuLinear2d::upload(ctx, &mapped.down_proj)?,
            post_norm,
            intermediate_size,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.gate_proj.resident_bytes()
            + self.up_proj.resident_bytes()
            + self.down_proj.resident_bytes()
            + self.post_norm.as_ref().map_or(0, Buffer::len)
    }
}

struct GgmlResidentMatrix {
    buffer: Buffer,
    format: GgmlMoeFormat,
    base_byte_offset: u64,
    expert_stride_bytes: u64,
    row_stride_bytes: usize,
    logical_bytes: usize,
}

impl GgmlResidentMatrix {
    fn as_slice(&self) -> GgmlMoeWeightSlice<'_> {
        GgmlMoeWeightSlice {
            buffer: &self.buffer,
            format: self.format,
            base_byte_offset: self.base_byte_offset,
            expert_stride_bytes: self.expert_stride_bytes,
            row_stride_bytes: self.row_stride_bytes,
        }
    }
}

enum GpuExpertsBackend {
    Resident {
        w13: GpuExperts3d,
        w2: GpuExperts3d,
    },
    GgmlResident {
        gate: GgmlResidentMatrix,
        up: GgmlResidentMatrix,
        down: GgmlResidentMatrix,
    },
    Streamed {
        pool_layer_idx: usize,
    },
    GgmlStreamed {
        pool_layer_idx: usize,
        gate_up_format: GgmlMoeFormat,
        down_format: GgmlMoeFormat,
        gate_slot_stride: u64,
        up_slot_stride: u64,
        down_slot_stride: u64,
        gate_row_stride: usize,
        down_row_stride: usize,
    },
}

impl GpuExpertsBackend {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident { w13, w2 } => w13.resident_bytes() + w2.resident_bytes(),
            Self::GgmlResident { gate, up, down } => {
                gate.logical_bytes + up.logical_bytes + down.logical_bytes
            }
            Self::Streamed { .. } | Self::GgmlStreamed { .. } => 0,
        }
    }
}

struct GpuLatentMoe {
    gate: GpuLinear2d,
    bias: Option<Buffer>,
    routed_down: GpuLinear2d,
    routed_up: GpuLinear2d,
    experts: GpuExpertsBackend,
    shared_experts: Option<GpuDenseMlp>,
    combine_output_norm: Option<Buffer>,
}

impl GpuLatentMoe {
    fn upload(
        ctx: &UploadContext<'_>,
        mapped: &MappedLatentMoeWeights,
        stream_pool_idx: Option<usize>,
    ) -> Result<Self, Hy4ModelError> {
        let gate = GpuLinear2d::upload_dense_meta(ctx, &mapped.gate_weight)?;
        let bias = match &mapped.gate_bias {
            Some(m) => Some(ctx.upload_f32(m)?),
            None => None,
        };
        let routed_down = GpuLinear2d::upload(ctx, &mapped.routed_expert_down_proj)?;
        let routed_up = GpuLinear2d::upload(ctx, &mapped.routed_expert_up_proj)?;
        let experts = match stream_pool_idx {
            Some(pool_layer_idx) => GpuExpertsBackend::Streamed { pool_layer_idx },
            None => GpuExpertsBackend::Resident {
                w13: GpuExperts3d::upload_fused(ctx, &mapped.switch_gate_up_proj)?,
                w2: GpuExperts3d::upload_fused(ctx, &mapped.switch_down_proj)?,
            },
        };
        let shared_experts = match &mapped.shared_experts {
            Some(sh) => Some(GpuDenseMlp::upload(ctx, sh)?),
            None => None,
        };
        let combine_output_norm = match &mapped.combine_output_norm {
            Some(m) => Some(ctx.upload_f32(m)?),
            None => None,
        };
        Ok(Self {
            gate,
            bias,
            routed_down,
            routed_up,
            experts,
            shared_experts,
            combine_output_norm,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.gate.resident_bytes()
            + self.bias.as_ref().map_or(0, Buffer::len)
            + self.routed_down.resident_bytes()
            + self.routed_up.resident_bytes()
            + self.experts.resident_bytes()
            + self
                .shared_experts
                .as_ref()
                .map_or(0, GpuDenseMlp::resident_bytes)
            + self.combine_output_norm.as_ref().map_or(0, Buffer::len)
    }
}

enum GpuMlp {
    Dense(Box<GpuDenseMlp>),
    LatentMoe(Box<GpuLatentMoe>),
}

impl GpuMlp {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Dense(d) => d.resident_bytes(),
            Self::LatentMoe(m) => m.resident_bytes(),
        }
    }
}

struct GpuEngramLayer {
    module_idx: usize,
    num_heads: usize,
    head_dim: usize,
    key_projs: [GpuLinear2d; 4],
    value_proj: GpuLinear2d,
    kv_biases: Option<Buffer>,
    lookup_per_head_norms: Buffer,
    norm_key: Buffer,
    norm_query: Buffer,
    unified_per_hc_scales: Buffer,
    unified_pre_gamma: Buffer,
}

impl GpuEngramLayer {
    fn upload(
        ctx: &UploadContext<'_>,
        module_idx: usize,
        mapped: &MappedHy4EngramLayerWeights,
        hidden_size: usize,
    ) -> Result<Self, Hy4ModelError> {
        if mapped.key_projs.len() != IHC_NUM_STREAMS {
            return Err(Hy4ModelError::InvalidState(format!(
                "Engram layer {} expected {} key_projs, got {}",
                mapped.layer_idx,
                IHC_NUM_STREAMS,
                mapped.key_projs.len()
            )));
        }
        let kp0 = GpuLinear2d::upload(ctx, &mapped.key_projs[0].weight)?;
        let kp1 = GpuLinear2d::upload(ctx, &mapped.key_projs[1].weight)?;
        let kp2 = GpuLinear2d::upload(ctx, &mapped.key_projs[2].weight)?;
        let kp3 = GpuLinear2d::upload(ctx, &mapped.key_projs[3].weight)?;
        let vp = GpuLinear2d::upload(ctx, &mapped.value_proj.weight)?;

        let any_bias =
            mapped.key_projs.iter().any(|k| k.bias.is_some()) || mapped.value_proj.bias.is_some();
        let kv_biases = if any_bias {
            let mut flat = Vec::with_capacity(5 * hidden_size);
            for k in &mapped.key_projs {
                if let Some(b) = &k.bias {
                    flat.extend_from_slice(&ctx.weights.read_f32(b)?);
                } else {
                    flat.resize(flat.len() + hidden_size, 0.0);
                }
            }
            if let Some(b) = &mapped.value_proj.bias {
                flat.extend_from_slice(&ctx.weights.read_f32(b)?);
            } else {
                flat.resize(flat.len() + hidden_size, 0.0);
            }
            Some(ctx.device.buffer_from_bytes(&f32_slice_to_bytes(&flat))?)
        } else {
            None
        };

        let num_heads = mapped.lookup_per_head_norms.len();
        let head_dim = mapped
            .lookup_per_head_norms
            .first()
            .map_or(0, |m| m.shape[0]);
        let mut ln_flat = Vec::with_capacity(num_heads * head_dim);
        for m in &mapped.lookup_per_head_norms {
            ln_flat.extend_from_slice(&ctx.weights.read_f32(m)?);
        }
        let mut nk_flat = Vec::with_capacity(IHC_NUM_STREAMS * hidden_size);
        let mut nq_flat = Vec::with_capacity(IHC_NUM_STREAMS * hidden_size);
        let mut hs_flat = Vec::with_capacity(IHC_NUM_STREAMS * hidden_size);
        for h in 0..IHC_NUM_STREAMS {
            nk_flat.extend_from_slice(&ctx.weights.read_f32(&mapped.norm_key[h])?);
            nq_flat.extend_from_slice(&ctx.weights.read_f32(&mapped.norm_query[h])?);
            hs_flat.extend_from_slice(&ctx.weights.read_f32(&mapped.unified_per_hc_scales[h])?);
        }

        Ok(Self {
            module_idx,
            num_heads,
            head_dim,
            key_projs: [kp0, kp1, kp2, kp3],
            value_proj: vp,
            kv_biases,
            lookup_per_head_norms: ctx
                .device
                .buffer_from_bytes(&f32_slice_to_bytes(&ln_flat))?,
            norm_key: ctx
                .device
                .buffer_from_bytes(&f32_slice_to_bytes(&nk_flat))?,
            norm_query: ctx
                .device
                .buffer_from_bytes(&f32_slice_to_bytes(&nq_flat))?,
            unified_per_hc_scales: ctx
                .device
                .buffer_from_bytes(&f32_slice_to_bytes(&hs_flat))?,
            unified_pre_gamma: ctx.upload_f32(&mapped.unified_pre_gamma)?,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.key_projs
            .iter()
            .map(GpuLinear2d::resident_bytes)
            .sum::<usize>()
            + self.value_proj.resident_bytes()
            + self.kv_biases.as_ref().map_or(0, Buffer::len)
            + self.lookup_per_head_norms.len()
            + self.norm_key.len()
            + self.norm_query.len()
            + self.unified_per_hc_scales.len()
            + self.unified_pre_gamma.len()
    }
}

struct GpuLayer {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    hc_attn: Option<GpuIhcLayer>,
    hc_mlp: Option<GpuIhcLayer>,
    engram: Option<GpuEngramLayer>,
    self_attn: GpuAttention,
    mlp: GpuMlp,
}

impl GpuLayer {
    fn upload(
        ctx: &UploadContext<'_>,
        layer_idx: usize,
        mapped: &MappedHy4LayerWeights,
        config: &Hy4Config,
        engram_mod_idx: Option<usize>,
        stream_pool_idx: Option<usize>,
    ) -> Result<Self, Hy4ModelError> {
        let hc_attn = match &mapped.hc_attn_layer {
            Some(h) => Some(GpuIhcLayer::upload(ctx, h)?),
            None => None,
        };
        let hc_mlp = match &mapped.hc_mlp_layer {
            Some(h) => Some(GpuIhcLayer::upload(ctx, h)?),
            None => None,
        };
        let engram = match (&mapped.engram, engram_mod_idx) {
            (Some(e), Some(mod_idx)) => Some(GpuEngramLayer::upload(
                ctx,
                mod_idx,
                e,
                config.text.hidden_size,
            )?),
            _ => None,
        };
        let self_attn = GpuAttention::upload(ctx, layer_idx, &mapped.self_attn, config)?;
        let mlp = match &mapped.mlp {
            MappedHy4MlpWeights::Dense(d) => GpuMlp::Dense(Box::new(GpuDenseMlp::upload(ctx, d)?)),
            MappedHy4MlpWeights::LatentMoe(m) => {
                GpuMlp::LatentMoe(Box::new(GpuLatentMoe::upload(ctx, m, stream_pool_idx)?))
            }
        };
        Ok(Self {
            input_layernorm: ctx.upload_f32(&mapped.input_layernorm)?,
            post_attention_layernorm: ctx.upload_f32(&mapped.post_attention_layernorm)?,
            hc_attn,
            hc_mlp,
            engram,
            self_attn,
            mlp,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.input_layernorm.len()
            + self.post_attention_layernorm.len()
            + self.hc_attn.as_ref().map_or(0, GpuIhcLayer::resident_bytes)
            + self.hc_mlp.as_ref().map_or(0, GpuIhcLayer::resident_bytes)
            + self
                .engram
                .as_ref()
                .map_or(0, GpuEngramLayer::resident_bytes)
            + self.self_attn.resident_bytes()
            + self.mlp.resident_bytes()
    }
}

struct PreparedEngramModuleBatch {
    resolved_layer_idx: usize,
    row_ids: Vec<u64>,
    valid_u8: Vec<u8>,
    prefetch_ticket: Option<EngramPrefetchTicket>,
}

struct Hy4EngramRuntime {
    hasher: EngramHasher,
    store: Arc<EngramStore>,
    prefetcher: Option<EngramPrefetcher>,
    resolved_layers: Vec<usize>,
    vision_special: Hy4VisionSpecialTokens,
    raw_bf16_scratch: Vec<u8>,
}

impl Hy4EngramRuntime {
    fn build(
        config: &Hy4Config,
        weights: &Hy4Weights,
        lookup_meta: &TensorMeta,
        resolved_layers: Vec<usize>,
        store: Arc<EngramStore>,
        disable_async_schedule: bool,
    ) -> Result<Self, Hy4ModelError> {
        let tc = &config.text;
        let mut token_map = weights.read_i32(lookup_meta)?;
        let max_cid = token_map.iter().copied().max().unwrap_or(0);
        if max_cid < 0 {
            return Err(Hy4ModelError::InvalidState(
                "engram_lookup_table contains no non-negative compressed IDs".to_string(),
            ));
        }
        let compressed_vocab_size = (max_cid as usize) + 1;
        if token_map.len() < tc.vocab_size {
            for id in token_map.len()..tc.vocab_size {
                token_map.push(id as i32);
            }
        }
        let pad_id = tc.engram_pad_id.unwrap_or(120_002) as i32;
        let heads_per_ngram = tc.engram_n_head_per_ngram.unwrap_or(8);
        let seed = tc.engram_seed.unwrap_or(0);

        let mut sorted_declared = tc.engram_layer_ids.clone();
        sorted_declared.sort_unstable();
        if sorted_declared.len() != resolved_layers.len() {
            return Err(Hy4ModelError::InvalidState(format!(
                "engram_layer_ids count ({}) disagrees with resolved Engram layers ({})",
                sorted_declared.len(),
                resolved_layers.len()
            )));
        }

        let mut modules = Vec::with_capacity(sorted_declared.len());
        for &declared_1based in &sorted_declared {
            let key = declared_1based.to_string();
            let groups = tc.engram_layer_head_vocab_sizes.get(&key).ok_or_else(|| {
                Hy4ModelError::InvalidState(format!(
                    "missing engram_layer_head_vocab_sizes['{key}']"
                ))
            })?;
            let flat_primes: Vec<u64> = groups.iter().flatten().map(|&p| p as u64).collect();
            modules.push(EngramModuleSpec::from_head_primes(
                seed,
                declared_1based as u64,
                compressed_vocab_size,
                flat_primes,
                0,
            )?);
        }

        let hasher = EngramHasher::new(token_map, pad_id, heads_per_ngram, modules)?;
        let prefetcher =
            (!disable_async_schedule).then(|| EngramPrefetcher::new(Arc::clone(&store), 8));
        Ok(Self {
            hasher,
            store,
            prefetcher,
            resolved_layers,
            vision_special: Hy4VisionSpecialTokens::from_config(config),
            raw_bf16_scratch: Vec::new(),
        })
    }

    fn build_gguf(
        config: &Hy4Config,
        store: Arc<EngramStore>,
        disable_async_schedule: bool,
    ) -> Result<Self, Hy4ModelError> {
        let eng_cfg = config.gguf_engram.as_ref().ok_or_else(|| {
            Hy4ModelError::InvalidState("build_gguf requires Hy4GgufEngramConfig".to_string())
        })?;
        let hasher = EngramHasher::new(
            eng_cfg.token_map.clone(),
            eng_cfg.pad_token_id,
            eng_cfg.heads_per_ngram,
            eng_cfg.modules.clone(),
        )?;
        let prefetcher =
            (!disable_async_schedule).then(|| EngramPrefetcher::new(Arc::clone(&store), 8));
        Ok(Self {
            hasher,
            store,
            prefetcher,
            resolved_layers: eng_cfg.layers_0based.clone(),
            vision_special: Hy4VisionSpecialTokens::from_config(config),
            raw_bf16_scratch: Vec::new(),
        })
    }

    fn set_disable_async_schedule(&mut self, disable: bool) {
        if disable {
            self.prefetcher = None;
        } else if self.prefetcher.is_none() {
            self.prefetcher = Some(EngramPrefetcher::new(Arc::clone(&self.store), 8));
        }
    }

    fn maybe_prefetch_ticket(
        &self,
        resolved_layer_idx: usize,
        row_ids: &[u64],
    ) -> Option<EngramPrefetchTicket> {
        self.prefetcher
            .as_ref()
            .and_then(|p| p.prefetch_rows_ticket(resolved_layer_idx, row_ids).ok())
    }

    fn mask_vision_i32_tokens(
        &self,
        valid_u8: &mut [u8],
        num_heads: usize,
        tokens: &[i32],
    ) -> Result<(), Hy4ModelError> {
        let is_masked: Vec<bool> = tokens
            .iter()
            .map(|&t| t >= 0 && self.vision_special.is_vision_token(t as u32))
            .collect();
        mask_engram_valid(valid_u8, num_heads, &is_masked)?;
        Ok(())
    }

    fn prepare_and_prefetch_contiguous(
        &self,
        full_tokens: &[i32],
        start: usize,
        end: usize,
    ) -> Result<Vec<PreparedEngramModuleBatch>, Hy4ModelError> {
        let count = end - start;
        let num_heads = self.hasher.num_heads();
        let mut batches = Vec::with_capacity(self.resolved_layers.len());
        for (mod_idx, &resolved_layer_idx) in self.resolved_layers.iter().enumerate() {
            let mut row_ids = vec![0u64; count * num_heads];
            let mut valid_u8 = vec![0u8; count * num_heads];
            self.hasher.hash_tokens(
                mod_idx,
                full_tokens,
                start,
                end,
                &mut row_ids,
                &mut valid_u8,
            )?;
            self.mask_vision_i32_tokens(&mut valid_u8, num_heads, &full_tokens[start..end])?;
            let prefetch_ticket = self.maybe_prefetch_ticket(resolved_layer_idx, &row_ids);
            batches.push(PreparedEngramModuleBatch {
                resolved_layer_idx,
                row_ids,
                valid_u8,
                prefetch_ticket,
            });
        }
        Ok(batches)
    }

    fn prepare_and_prefetch_lanes(
        &self,
        lane_trigrams: &[[i32; 3]],
    ) -> Result<Vec<PreparedEngramModuleBatch>, Hy4ModelError> {
        let lanes = lane_trigrams.len();
        let num_heads = self.hasher.num_heads();
        let mut batches = Vec::with_capacity(self.resolved_layers.len());
        for (mod_idx, &resolved_layer_idx) in self.resolved_layers.iter().enumerate() {
            let mut row_ids = vec![0u64; lanes * num_heads];
            let mut valid_u8 = vec![0u8; lanes * num_heads];
            let mut mini_seq = [0i32; 3];
            for (b, tri) in lane_trigrams.iter().enumerate() {
                // `tri` is `[prev2, prev1, cur]` where `< 0` denotes start-of-sequence padding.
                mini_seq[0] = tri[0];
                mini_seq[1] = tri[1];
                mini_seq[2] = tri[2];
                let r_slice = &mut row_ids[b * num_heads..(b + 1) * num_heads];
                let v_slice = &mut valid_u8[b * num_heads..(b + 1) * num_heads];
                self.hasher
                    .hash_tokens(mod_idx, &mini_seq, 2, 3, r_slice, v_slice)?;
                self.mask_vision_i32_tokens(v_slice, num_heads, &mini_seq[2..3])?;
            }
            let prefetch_ticket = self.maybe_prefetch_ticket(resolved_layer_idx, &row_ids);
            batches.push(PreparedEngramModuleBatch {
                resolved_layer_idx,
                row_ids,
                valid_u8,
                prefetch_ticket,
            });
        }
        Ok(batches)
    }

    fn prepare_and_prefetch_tree(
        &self,
        prefix_history: &[i32],
        p0: usize,
        tree_tokens: &[u32],
        tree_parents: &[i8],
    ) -> Result<Vec<PreparedEngramModuleBatch>, Hy4ModelError> {
        let count = tree_tokens.len();
        let num_heads = self.hasher.num_heads();
        let t_i32: Vec<i32> = tree_tokens.iter().map(|&t| t as i32).collect();
        let p_i32: Vec<i32> = tree_parents.iter().map(|&p| i32::from(p)).collect();
        let mut batches = Vec::with_capacity(self.resolved_layers.len());
        for (mod_idx, &resolved_layer_idx) in self.resolved_layers.iter().enumerate() {
            let mut row_ids = vec![0u64; count * num_heads];
            let mut valid_u8 = vec![0u8; count * num_heads];
            self.hasher.hash_tree(
                mod_idx,
                prefix_history,
                p0,
                &t_i32,
                &p_i32,
                &mut row_ids,
                &mut valid_u8,
            )?;
            apply_hy4_engram_vision_mask(
                &mut valid_u8,
                num_heads,
                tree_tokens,
                &self.vision_special,
            )?;
            let prefetch_ticket = self.maybe_prefetch_ticket(resolved_layer_idx, &row_ids);
            batches.push(PreparedEngramModuleBatch {
                resolved_layer_idx,
                row_ids,
                valid_u8,
                prefetch_ticket,
            });
        }
        Ok(batches)
    }

    fn prepare_and_prefetch_multi_lane_trees(
        &self,
        lanes: &[(&Hy4Session, &[u32], &[i8])],
    ) -> Result<Vec<PreparedEngramModuleBatch>, Hy4ModelError> {
        let total_rows: usize = lanes.iter().map(|(_, toks, _)| toks.len()).sum();
        let num_heads = self.hasher.num_heads();
        let mut batches = Vec::with_capacity(self.resolved_layers.len());
        for (mod_idx, &resolved_layer_idx) in self.resolved_layers.iter().enumerate() {
            let mut row_ids = vec![0u64; total_rows * num_heads];
            let mut valid_u8 = vec![0u8; total_rows * num_heads];
            let mut row_off = 0usize;
            for &(sess, tree_tokens, tree_parents) in lanes {
                let count = tree_tokens.len();
                let t_i32: Vec<i32> = tree_tokens.iter().map(|&t| t as i32).collect();
                let p_i32: Vec<i32> = tree_parents.iter().map(|&p| i32::from(p)).collect();
                let r_slice = &mut row_ids[row_off * num_heads..(row_off + count) * num_heads];
                let v_slice = &mut valid_u8[row_off * num_heads..(row_off + count) * num_heads];
                self.hasher.hash_tree(
                    mod_idx,
                    &sess.token_history,
                    sess.pos,
                    &t_i32,
                    &p_i32,
                    r_slice,
                    v_slice,
                )?;
                apply_hy4_engram_vision_mask(
                    v_slice,
                    num_heads,
                    tree_tokens,
                    &self.vision_special,
                )?;
                row_off += count;
            }
            let prefetch_ticket = self.maybe_prefetch_ticket(resolved_layer_idx, &row_ids);
            batches.push(PreparedEngramModuleBatch {
                resolved_layer_idx,
                row_ids,
                valid_u8,
                prefetch_ticket,
            });
        }
        Ok(batches)
    }
}

/// Target shared split-W13 staging buffer budget (`256 MiB`) for streamed MoE
/// layers so decode/verify waves (`<= 8 * top_k`) and large prefill scans avoid
/// repeated intra-wave synchronous GPU drains.
const SPLIT_STAGING_TARGET_BYTES: usize = 256 * 1024 * 1024;
/// Upper cap on experts staged per split-W13 interleave chunk.
const MAX_SPLIT_STAGING_EXPERTS: usize = 128;

fn split_staging_capacity_experts(
    max_split_bytes: usize,
    top_k: usize,
    num_experts: usize,
) -> usize {
    if max_split_bytes == 0 {
        return top_k;
    }
    let hi = num_experts.min(MAX_SPLIT_STAGING_EXPERTS).max(top_k);
    (SPLIT_STAGING_TARGET_BYTES / max_split_bytes).clamp(top_k, hi)
}

/// Optional diagnostic env var (`GENIE_MOE_STREAM_STATS=1`) enabling per-forward
/// and cumulative streamed-MoE cache hit/miss, wave, fence, staging-drain, and
/// NVMe I/O timing telemetry on stderr.
const MOE_STREAM_STATS_ENV: &str = "GENIE_MOE_STREAM_STATS";

#[derive(Debug, Default, Clone, Copy)]
struct MoeStreamStats {
    forward_count: u64,
    layer_calls: u64,
    full_hit_layers: u64,
    prefill_scan_layers: u64,
    hit_experts: u64,
    miss_experts: u64,
    waves_total: u64,
    fence_waits: u64,
    staging_chunks: u64,
    staging_drains: u64,
    load_bytes: u64,
    io_ns: u64,
    router_drain_ns: u64,
}

impl MoeStreamStats {
    fn accumulate(&mut self, other: &Self) {
        self.forward_count += 1;
        self.layer_calls += other.layer_calls;
        self.full_hit_layers += other.full_hit_layers;
        self.prefill_scan_layers += other.prefill_scan_layers;
        self.hit_experts += other.hit_experts;
        self.miss_experts += other.miss_experts;
        self.waves_total += other.waves_total;
        self.fence_waits += other.fence_waits;
        self.staging_chunks += other.staging_chunks;
        self.staging_drains += other.staging_drains;
        self.load_bytes += other.load_bytes;
        self.io_ns += other.io_ns;
        self.router_drain_ns += other.router_drain_ns;
    }

    fn hit_pct(&self) -> f64 {
        let total = self.hit_experts + self.miss_experts;
        if total == 0 {
            100.0
        } else {
            100.0 * (self.hit_experts as f64) / (total as f64)
        }
    }
}

struct Hy4PendingPrefetch {
    layer_idx: usize,
    submission: IoSubmission,
    loads: Vec<(u32, u32)>,
}

const PREFILL_LOOKAHEAD_ENV: &str = "GENIE_MOE_PREFILL_LOOKAHEAD";

fn prefill_lookahead_enabled() -> bool {
    std::env::var(PREFILL_LOOKAHEAD_ENV)
        .ok()
        .is_some_and(|val| {
            let trimmed = val.trim();
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("on")
        })
}

struct Hy4MoeStreamState {
    disk_index: Vec<LayerExpertDiskIndex>,
    gguf_disk_index: Vec<GgufLayerExpertDiskIndex>,
    transport: AnyIoTransport,
    is_pread: bool,
    pool: MoeSlotPool,
    caches: Vec<MoeLayerCache>,
    promoted_resident: Vec<bool>,
    stream_ws: MoeStreamWorkspace,
    topk_scratch: Vec<u32>,
    lookahead_topk_scratch: Vec<u32>,
    pread_interleave_scratch: Vec<u8>,
    pending_prefetch: Option<Hy4PendingPrefetch>,
    lookahead_enabled: bool,
    gpu_wave_ewma_secs: f64,
    poisoned: bool,
    stats_enabled: bool,
    step_stats: MoeStreamStats,
    cum_stats: MoeStreamStats,
    #[cfg(test)]
    fault_countdown: Option<usize>,
}

impl Hy4MoeStreamState {
    fn stats_enabled_from_env() -> bool {
        std::env::var(MOE_STREAM_STATS_ENV).is_ok_and(|v| v != "0" && !v.is_empty())
    }

    fn is_fully_promoted_resident(&self) -> bool {
        !self.poisoned && self.promoted_resident.iter().all(|&p| p)
    }

    fn drain_pending_prefetch(&mut self) -> Result<(), Hy4ModelError> {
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
            if pending.submission.wait_until_completed().is_err() {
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

    fn release_all_pins_after_drain(&mut self) {
        self.drain_and_rollback_pending_prefetch_on_error();
        let done = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(done);
            cache.release_all_pins();
        }
    }

    #[cfg(test)]
    fn maybe_inject_io_fault(&mut self) -> Result<(), IoError> {
        if let Some(rem) = self.fault_countdown.as_mut() {
            if *rem == 0 {
                self.fault_countdown = None;
                return Err(IoError::InvalidConfig("injected_hy4_io_fault".to_owned()));
            }
            *rem -= 1;
        }
        Ok(())
    }

    fn finish_forward_and_release_pins(&mut self, batch: usize) {
        self.release_all_pins_after_drain();
        if !self.stats_enabled || self.step_stats.layer_calls == 0 {
            return;
        }
        let s = self.step_stats;
        self.cum_stats.accumulate(&s);
        let c = self.cum_stats;
        metal::log_debug!(
            metal::log::LogDomain::Metal,
            model = crate::MODEL_TYPE,
            "moe_stream transport={} fwd={} batch={} layers={} full_hits={} scans={} hits={} misses={} hit_pct={:.2} waves={} fences={} staging_chunks={} staging_drains={} load_mib={:.2} io_ms={:.2} router_drain_ms={:.2} cum_hit_pct={:.2} cum_load_gib={:.3} cum_io_ms={:.1}",
            self.transport.name(),
            c.forward_count,
            batch,
            s.layer_calls,
            s.full_hit_layers,
            s.prefill_scan_layers,
            s.hit_experts,
            s.miss_experts,
            s.hit_pct(),
            s.waves_total,
            s.fence_waits,
            s.staging_chunks,
            s.staging_drains,
            s.load_bytes as f64 / (1024.0 * 1024.0),
            s.io_ns as f64 / 1e6,
            s.router_drain_ns as f64 / 1e6,
            c.hit_pct(),
            c.load_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            c.io_ns as f64 / 1e6,
        );
        self.step_stats = MoeStreamStats::default();
    }

    fn reset_layer_cache_on_io_error(&mut self, pool_layer_idx: usize) {
        let done = self.pool.fence().completed_epoch();
        if let Some(promoted) = self.promoted_resident.get_mut(pool_layer_idx) {
            *promoted = false;
        }
        if let Some(cache) = self.caches.get_mut(pool_layer_idx) {
            if let Ok(mut fresh) = MoeLayerCache::new(cache.num_experts(), cache.slot_count()) {
                fresh.advance_completed_epoch(done);
                *cache = fresh;
            }
        }
    }
}

impl Drop for Hy4MoeStreamState {
    fn drop(&mut self) {
        if self.stats_enabled && self.cum_stats.layer_calls > 0 {
            let c = self.cum_stats;
            metal::log_debug!(
                metal::log::LogDomain::Metal,
                model = crate::MODEL_TYPE,
                "moe_stream_summary transport={} forwards={} layers={} full_hits={} scans={} hits={} misses={} hit_pct={:.2} waves={} fences={} staging_chunks={} staging_drains={} load_gib={:.3} io_ms={:.1} router_drain_ms={:.1}",
                self.transport.name(),
                c.forward_count,
                c.layer_calls,
                c.full_hit_layers,
                c.prefill_scan_layers,
                c.hit_experts,
                c.miss_experts,
                c.hit_pct(),
                c.waves_total,
                c.fence_waits,
                c.staging_chunks,
                c.staging_drains,
                c.load_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                c.io_ns as f64 / 1e6,
                c.router_drain_ns as f64 / 1e6,
            );
        }
    }
}

fn slot_precision_for_layer(idx: &LayerExpertDiskIndex) -> Result<MoeSlotPrecision, Hy4ModelError> {
    let (hidden_size, intermediate_size) = idx.w2_shape;
    match idx.expert_w2(0)? {
        ExpertWeightSpans::Affine { bits, .. } => Ok(MoeSlotPrecision::from_affine_geometry(
            bits,
            hidden_size,
            intermediate_size,
        )?),
        ExpertWeightSpans::Bf16 { .. } => Ok(MoeSlotPrecision::from_bf16_geometry(
            hidden_size,
            intermediate_size,
        )?),
        ExpertWeightSpans::F32 { .. } => Ok(MoeSlotPrecision::from_f32_geometry(
            hidden_size,
            intermediate_size,
        )?),
    }
}

fn expert_primary_disk_offset(
    layer_meta: &LayerExpertDiskIndex,
    expert_id: usize,
) -> (usize, u64, usize) {
    let span_key = |sp: ExpertWeightSpans| match sp {
        ExpertWeightSpans::Affine { packed, .. } => (packed.shard_index, packed.file_offset),
        ExpertWeightSpans::Bf16 { weight } | ExpertWeightSpans::F32 { weight } => {
            (weight.shard_index, weight.file_offset)
        }
    };
    let (shard_idx, file_offset) = match layer_meta.expert_w13(expert_id) {
        Ok(ExpertW13Spans::Fused(sp)) => span_key(sp),
        Ok(ExpertW13Spans::Split { gate, .. }) => span_key(gate),
        Err(_) => (usize::MAX, u64::MAX),
    };
    (shard_idx, file_offset, expert_id)
}

fn push_span_op<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    span: DiskByteSpan,
    buffer: &'a Buffer,
    dst_offset: usize,
    expected_len: usize,
) -> Result<(), Hy4ModelError> {
    if span.byte_len != expected_len {
        return Err(GpuError::Encode(format!(
            "expert span byte_len ({}) disagrees with slot target ({expected_len})",
            span.byte_len
        ))
        .into());
    }
    ops.push(IoBatchOp {
        span: ShardReadSpan {
            shard_index: span.shard_index,
            file_offset: span.file_offset,
            byte_len: span.byte_len,
            dst_offset,
        },
        dst: buffer,
    });
    Ok(())
}

fn push_weight_span_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    spans: ExpertWeightSpans,
    target: MoeSlotWriteTarget<'a>,
) -> Result<(), Hy4ModelError> {
    match (spans, target) {
        (
            ExpertWeightSpans::Affine {
                bits: s_bits,
                packed,
                scales,
                biases,
            },
            MoeSlotWriteTarget::Affine {
                bits: t_bits,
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
        ) if s_bits == t_bits => {
            push_span_op(ops, packed, dst_p, packed_offset, packed_bytes)?;
            push_span_op(ops, scales, dst_s, scales_offset, scales_bytes)?;
            push_span_op(ops, biases, dst_b, biases_offset, biases_bytes)
        }
        (
            ExpertWeightSpans::Bf16 { weight } | ExpertWeightSpans::F32 { weight },
            MoeSlotWriteTarget::Dense {
                weight: dst_w,
                weight_offset,
                weight_bytes,
            },
        ) => push_span_op(ops, weight, dst_w, weight_offset, weight_bytes),
        _ => {
            Err(GpuError::Encode("expert disk span format disagrees with slot pool".into()).into())
        }
    }
}

fn push_split_staging_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    staging_buf: &'a Buffer,
    gate: ExpertWeightSpans,
    up: ExpertWeightSpans,
    offsets: MoeSplitExpertOffsets,
) -> Result<(), Hy4ModelError> {
    match (gate, up, offsets) {
        (
            ExpertWeightSpans::Affine {
                bits: bg,
                packed: gp,
                scales: gs,
                biases: gb,
            },
            ExpertWeightSpans::Affine {
                bits: bu,
                packed: up_p,
                scales: up_s,
                biases: up_b,
            },
            MoeSplitExpertOffsets::Affine {
                gate_packed_offset,
                up_packed_offset,
                packed_bytes,
                gate_scales_offset,
                up_scales_offset,
                gate_biases_offset,
                up_biases_offset,
                sb_bytes,
            },
        ) if bg == bu => {
            push_span_op(ops, gp, staging_buf, gate_packed_offset, packed_bytes)?;
            push_span_op(ops, up_p, staging_buf, up_packed_offset, packed_bytes)?;
            push_span_op(ops, gs, staging_buf, gate_scales_offset, sb_bytes)?;
            push_span_op(ops, up_s, staging_buf, up_scales_offset, sb_bytes)?;
            push_span_op(ops, gb, staging_buf, gate_biases_offset, sb_bytes)?;
            push_span_op(ops, up_b, staging_buf, up_biases_offset, sb_bytes)
        }
        (
            ExpertWeightSpans::Bf16 { weight: gw },
            ExpertWeightSpans::Bf16 { weight: uw },
            MoeSplitExpertOffsets::Dense {
                gate_weight_offset,
                up_weight_offset,
                weight_bytes,
            },
        )
        | (
            ExpertWeightSpans::F32 { weight: gw },
            ExpertWeightSpans::F32 { weight: uw },
            MoeSplitExpertOffsets::Dense {
                gate_weight_offset,
                up_weight_offset,
                weight_bytes,
            },
        ) => {
            push_span_op(ops, gw, staging_buf, gate_weight_offset, weight_bytes)?;
            push_span_op(ops, uw, staging_buf, up_weight_offset, weight_bytes)
        }
        _ => Err(
            GpuError::Encode("split w13 disk spans disagree with staging offsets".into()).into(),
        ),
    }
}

struct Hy4ForwardWorkspace {
    max_score_stride: usize,
    tokens_u32: Buffer,
    mrope_positions: Buffer,
    embed_out: Buffer,
    x_4stream: Buffer,
    cur: Buffer,
    post: Buffer,
    normed: Buffer,
    act_half: Buffer,
    skinny_row_sums: Buffer,
    q8_ks4_partials: Buffer,
    q_a: Buffer,
    qr: Buffer,
    q_b: Buffer,
    kv_a: Buffer,
    qa_f16: Buffer,
    attn_ctx_f16: Buffer,
    attn_gate: Buffer,
    attn_vup: Buffer,
    mla_splitk: Buffer,
    dsa_ik_raw: Buffer,
    dsa_ik: Buffer,
    dsa_iv: Buffer,
    dsa_ig: Buffer,
    dsa_iq_f32: Buffer,
    dsa_iq_f16: Buffer,
    dsa_hw_f32: Buffer,
    dsa_scores: Buffer,
    dsa_key_indices: Buffer,
    dsa_key_counts: Buffer,
    dsa_tmp_pooled: Buffer,
    dense_gate: Buffer,
    dense_up: Buffer,
    dense_act: Buffer,
    router_logits: Buffer,
    latent_z: Buffer,
    latent_z_out: Buffer,
    moe_up_out: Buffer,
    shared_gate: Buffer,
    shared_up: Buffer,
    shared_act: Buffer,
    shared_out: Buffer,
    sub_raw: Buffer,
    sub_out: Buffer,
    head_out: Buffer,
    final_norm_out: Buffer,
    logits_out: Buffer,
    engram_raw_slots: Vec<Buffer>,
    engram_valid_slots: Vec<Buffer>,
    engram_normed: Buffer,
    engram_keys: [Buffer; 4],
    engram_val: Buffer,
    moe_ws: MoeGroupedWorkspace,
    moe_tensor_scratch: Option<MoeTensorPrefillScratch>,
}

impl Hy4ForwardWorkspace {
    fn allocate(
        device: &Device,
        config: &Hy4Config,
        max_tokens: usize,
        max_context_tokens: usize,
        moe_ws_experts: usize,
        engram_module_count: usize,
    ) -> Result<Self, Hy4ModelError> {
        let tc = &config.text;
        let h = tc.hidden_size;
        let max_heads = tc
            .swa_num_attention_heads
            .unwrap_or(tc.num_attention_heads)
            .max(tc.num_attention_heads);
        let qk_dim = tc.qk_nope_head_dim + tc.qk_rope_head_dim;
        let kv_row = tc.kv_lora_rank + tc.qk_rope_head_dim;
        let max_v_total = max_heads * tc.v_head_dim;
        let engram_heads = tc.engram_num_orders() * tc.engram_n_head_per_ngram.unwrap_or(8);
        let engram_in = tc.engram_num_orders() * tc.engram_n_embed_per_ngram.unwrap_or(768);
        let max_in_features = h
            .max(max_v_total)
            .max(tc.intermediate_size)
            .max(tc.latent_expert_dim())
            .max(tc.moe_intermediate_size)
            .max(engram_in)
            .max(tc.q_lora_rank)
            .max(DSA_IDX_DIM);

        let idx_heads = tc.indexer_num_heads();
        let idx_topk = tc.indexer_topk().max(16);
        let max_score_stride = max_context_tokens
            .div_ceil(DSA_POOL_RATIO)
            .max(64)
            .div_ceil(4)
            * 4;
        let latent_dim = tc.latent_expert_dim();
        let moe_inter = tc.moe_intermediate_size;
        let shared_inter = tc.moe_intermediate_size * tc.n_shared_experts.max(1);

        let mut engram_raw_slots = Vec::with_capacity(engram_module_count);
        let mut engram_valid_slots = Vec::with_capacity(engram_module_count);
        for _ in 0..engram_module_count {
            engram_raw_slots.push(device.buffer_untracked((max_tokens * engram_in * 2).max(16))?);
            engram_valid_slots.push(device.buffer_untracked((max_tokens * engram_heads).max(16))?);
        }

        let moe_ws = MoeGroupedWorkspace::allocate(
            device,
            max_tokens,
            moe_ws_experts,
            tc.num_experts_per_tok,
            latent_dim,
            moe_inter,
        )?;
        let moe_tensor_scratch = if device.supports_moe_tensor_gemm() {
            Some(MoeTensorPrefillScratch::allocate_with_inter(
                device,
                max_tokens,
                tc.num_experts_per_tok,
                latent_dim,
                moe_inter,
            )?)
        } else {
            None
        };

        let small_splitk_tokens = max_tokens.clamp(1, 8);
        let mla_splitk = device.buffer_untracked(mla_splitk_workspace_bytes(
            small_splitk_tokens,
            max_heads,
            MAX_MLA_SPLITS,
        ))?;

        Ok(Self {
            max_score_stride,
            tokens_u32: device.buffer_untracked(max_tokens * 4)?,
            mrope_positions: device
                .buffer_untracked((max_tokens + DSA_POOL_RATIO) * 3 * size_of::<i32>())?,
            embed_out: device.buffer_untracked(max_tokens * h * 4)?,
            x_4stream: device.buffer_untracked(max_tokens * IHC_NUM_STREAMS * h * 4)?,
            cur: device.buffer_untracked(max_tokens * h * 4)?,
            post: device.buffer_untracked(max_tokens * IHC_NUM_STREAMS * 4)?,
            normed: device.buffer_untracked(max_tokens * h * 4)?,
            act_half: device.buffer_untracked(
                (max_tokens.max(16) * max_in_features * 2).div_ceil(16) * 16
                    + max_in_features.div_ceil(QUANT_GROUP) * 16 * size_of::<f32>()
                    + 4096,
            )?,
            skinny_row_sums: device.buffer_untracked(
                (max_in_features.div_ceil(QUANT_GROUP) * 16 * size_of::<f32>()).max(64),
            )?,
            q8_ks4_partials: device
                .buffer_untracked((4 * 8 * h.max(4096) * size_of::<f32>()).max(64))?,
            q_a: device.buffer_untracked(max_tokens * tc.q_lora_rank * 4)?,
            qr: device.buffer_untracked(max_tokens * tc.q_lora_rank * 4)?,
            q_b: device.buffer_untracked(max_tokens * max_heads * qk_dim * 4)?,
            kv_a: device.buffer_untracked(max_tokens * kv_row * 4)?,
            qa_f16: device.buffer_untracked(max_tokens * max_heads * kv_row * 2)?,
            attn_ctx_f16: device.buffer_untracked(max_tokens * max_heads * tc.kv_lora_rank * 2)?,
            attn_gate: device.buffer_untracked(max_tokens * max_v_total * 4)?,
            attn_vup: device.buffer_untracked(max_tokens * max_v_total * 4)?,
            mla_splitk,
            dsa_ik_raw: device.buffer_untracked(max_tokens * DSA_IDX_DIM * 4)?,
            dsa_ik: device.buffer_untracked(max_tokens * DSA_IDX_DIM * 4)?,
            dsa_iv: device.buffer_untracked(max_tokens * DSA_IDX_DIM * 4)?,
            dsa_ig: device.buffer_untracked(max_tokens * DSA_IDX_DIM * 4)?,
            dsa_iq_f32: device.buffer_untracked(max_tokens * idx_heads * DSA_IDX_DIM * 4)?,
            dsa_iq_f16: device.buffer_untracked(max_tokens * idx_heads * DSA_IDX_DIM * 2)?,
            dsa_hw_f32: device.buffer_untracked(max_tokens * idx_heads * 4)?,
            dsa_scores: device.buffer_untracked(max_tokens * max_score_stride * 4)?,
            dsa_key_indices: device.buffer_untracked(max_tokens * idx_topk * 4)?,
            dsa_key_counts: device.buffer_untracked(max_tokens * 4)?,
            dsa_tmp_pooled: device
                .buffer_untracked(MAX_MLA_TREE_NODES * 2 * DSA_IDX_DIM * size_of::<u16>())?,
            dense_gate: device.buffer_untracked(max_tokens * tc.intermediate_size * 4)?,
            dense_up: device.buffer_untracked(max_tokens * tc.intermediate_size * 4)?,
            dense_act: device.buffer_untracked(max_tokens * tc.intermediate_size * 4)?,
            router_logits: device.buffer_untracked(max_tokens * tc.n_routed_experts * 4)?,
            latent_z: device.buffer_untracked(max_tokens * latent_dim * 4)?,
            latent_z_out: device.buffer_untracked(max_tokens * latent_dim * 4)?,
            moe_up_out: device.buffer_untracked(max_tokens * h * 4)?,
            shared_gate: device.buffer_untracked(max_tokens * shared_inter * 4)?,
            shared_up: device.buffer_untracked(max_tokens * shared_inter * 4)?,
            shared_act: device.buffer_untracked(max_tokens * shared_inter * 4)?,
            shared_out: device.buffer_untracked(max_tokens * h * 4)?,
            sub_raw: device.buffer_untracked(max_tokens * h * 4)?,
            sub_out: device.buffer_untracked(max_tokens * h * 4)?,
            head_out: device.buffer_untracked(max_tokens * h * 4)?,
            final_norm_out: device.buffer_untracked(max_tokens * h * 4)?,
            logits_out: device.buffer_untracked(max_tokens * tc.vocab_size * 4)?,
            engram_raw_slots,
            engram_valid_slots,
            engram_normed: device.buffer_untracked((max_tokens * engram_in * 4).max(16))?,
            engram_keys: [
                device.buffer_untracked(max_tokens * h * 4)?,
                device.buffer_untracked(max_tokens * h * 4)?,
                device.buffer_untracked(max_tokens * h * 4)?,
                device.buffer_untracked(max_tokens * h * 4)?,
            ],
            engram_val: device.buffer_untracked(max_tokens * h * 4)?,
            moe_ws,
            moe_tensor_scratch,
        })
    }

    fn estimated_bytes(config: &Hy4Config, max_tokens: usize, max_context_tokens: usize) -> usize {
        let tc = &config.text;
        let h = tc.hidden_size;
        let max_heads = tc
            .swa_num_attention_heads
            .unwrap_or(tc.num_attention_heads)
            .max(tc.num_attention_heads);
        let qk_dim = tc.qk_nope_head_dim + tc.qk_rope_head_dim;
        let kv_row = tc.kv_lora_rank + tc.qk_rope_head_dim;
        let max_score_stride = max_context_tokens.div_ceil(DSA_POOL_RATIO).max(64);
        let per_tok = (IHC_NUM_STREAMS * h * 4)
            + (max_heads * qk_dim * 4)
            + (max_heads * kv_row * 2)
            + (max_heads * tc.v_head_dim * 8)
            + (tc.intermediate_size * 12)
            + (tc.vocab_size * 4)
            + (max_score_stride * 4)
            + (tc.num_experts_per_tok * tc.latent_expert_dim() * 12);
        max_tokens.saturating_mul(per_tok).saturating_add(32 << 20)
    }
}

pub(crate) enum SessionLayerCache {
    Swa {
        kv_ring: Buffer,
        ring_capacity: usize,
        window_size: usize,
        kv_row_dim: usize,
    },
    Dsa {
        kv_cache: Buffer,
        ivg_cache: Option<Buffer>,
        pooled_cache: Option<Buffer>,
        kv_row_dim: usize,
    },
}

/// Per-session captured target DSA IndexPool key lists for `DFly2` speculative drafting.
///
/// Tracks `target_index_layers` (`[25, 29, 33, 37, 41]`) across prefill, plain decode, and
/// Tree-8 verification steps. When sparse DSA is inactive (`pos <= 2048`), `active[d]` stays
/// `false` and `DFly2` uses dense causal MLA directly.
pub(crate) struct Dfly2TargetCapture {
    pub(crate) target_index_layers: Vec<usize>,
    pub(crate) max_keys: usize,
    pub(crate) active: Vec<bool>,
    pub(crate) key_indices: Vec<Vec<i32>>,
    pub(crate) key_counts: Vec<i32>,
    pub(crate) staged_indices: Vec<Buffer>,
    pub(crate) staged_counts: Vec<Buffer>,
    pub(crate) staged_active: Vec<bool>,
    pub(crate) staged_rows: usize,
    pub(crate) staged_count_offset: usize,
}

impl Dfly2TargetCapture {
    fn allocate(
        device: &Device,
        target_index_layers: &[usize],
        max_keys: usize,
        max_staged_rows: usize,
    ) -> Result<Self, Hy4ModelError> {
        let count = target_index_layers.len();
        let rows = max_staged_rows.max(MAX_MLA_TREE_NODES);
        let mut staged_indices = Vec::with_capacity(count);
        let mut staged_counts = Vec::with_capacity(count);
        let mut key_indices = Vec::with_capacity(count);
        for _ in 0..count {
            staged_indices.push(device.buffer_untracked(rows * max_keys * size_of::<i32>())?);
            staged_counts.push(device.buffer_untracked((rows + 4) * size_of::<i32>())?);
            key_indices.push(vec![0i32; max_keys]);
        }
        Ok(Self {
            target_index_layers: target_index_layers.to_vec(),
            max_keys,
            active: vec![false; count],
            key_indices,
            key_counts: vec![0i32; count],
            staged_indices,
            staged_counts,
            staged_active: vec![false; count],
            staged_rows: 0,
            staged_count_offset: 0,
        })
    }

    fn clear_staged(&mut self) {
        self.staged_active.fill(false);
        self.staged_rows = 0;
        self.staged_count_offset = 0;
    }

    fn reset(&mut self) {
        self.active.fill(false);
        self.key_counts.fill(0);
        self.clear_staged();
    }

    pub(crate) fn layer_slot(&self, target_layer: usize) -> Option<usize> {
        self.target_index_layers
            .iter()
            .position(|&l| l == target_layer)
    }

    fn commit_staged_row(&mut self, row: usize) {
        for d in 0..self.target_index_layers.len() {
            if !self.staged_active[d] || row >= self.staged_rows {
                self.active[d] = false;
                self.key_counts[d] = 0;
                continue;
            }
            let cnt_idx = self.staged_count_offset + row;
            let cnt_bytes = &self.staged_counts[d].as_bytes()[cnt_idx * 4..(cnt_idx + 1) * 4];
            let cnt = i32::from_le_bytes([cnt_bytes[0], cnt_bytes[1], cnt_bytes[2], cnt_bytes[3]]);
            let n = cnt.clamp(0, self.max_keys as i32) as usize;
            self.key_counts[d] = n as i32;
            self.active[d] = n > 0;
            if n > 0 {
                let row_off = row * self.max_keys * 4;
                let idx_raw = &self.staged_indices[d].as_bytes()[row_off..row_off + n * 4];
                for (dst, chunk) in self.key_indices[d][..n]
                    .iter_mut()
                    .zip(idx_raw.as_chunks::<4>().0.iter())
                {
                    *dst = i32::from_le_bytes(*chunk);
                }
            }
        }
        self.clear_staged();
    }
}

const HY4_CHECKPOINT_MAGIC: &[u8; 8] = b"HY4CKPT\0";
const HY4_CHECKPOINT_FORMAT_VERSION: u16 = 1;
const MAX_HY4_CHECKPOINT_BYTES: usize = 16 * 1024 * 1024 * 1024;
const MAX_HY4_CHECKPOINT_TOKENS: usize = 1_048_576;
const MAX_HY4_CHECKPOINT_LAYERS: usize = 1_024;
const CHECKPOINT_LAYER_TAG_SWA: u8 = 0;
const CHECKPOINT_LAYER_TAG_DSA: u8 = 1;

/// Why a serialized [`Hy4Checkpoint`] payload could not be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hy4CheckpointCodecError {
    /// Leading magic header did not match `HY4CKPT\0`.
    InvalidMagic,
    /// Format version is not supported by this build.
    UnsupportedVersion {
        /// Version number stored in the header.
        found: u16,
    },
    /// Input ended before a declared header or tensor slice finished.
    Truncated,
    /// Unconsumed trailing bytes remained after the last layer record.
    TrailingBytes {
        /// Number of unexpected trailing bytes.
        trailing_bytes: usize,
    },
    /// Declared or recomputed payload size exceeded [`MAX_HY4_CHECKPOINT_BYTES`].
    OversizedPayload {
        /// Byte count encountered.
        payload_bytes: u64,
        /// Maximum permitted byte count.
        max_bytes: u64,
    },
    /// Sequence position exceeded [`MAX_HY4_CHECKPOINT_TOKENS`].
    OversizedPosition {
        /// Token position stored in the header.
        pos_tokens: u64,
        /// Maximum permitted token position.
        max_tokens: usize,
    },
    /// Layer count was zero or exceeded [`MAX_HY4_CHECKPOINT_LAYERS`].
    InvalidLayerCount {
        /// Layer count stored in the header.
        layer_count: usize,
        /// Maximum permitted layer count.
        max_layers: usize,
    },
    /// Encountered an unknown `CheckpointLayerData` variant tag.
    UnknownLayerTag {
        /// Zero-based layer index.
        layer_index: usize,
        /// Unrecognized tag byte.
        tag: u8,
    },
    /// Recomputed host-RAM `byte_len` disagreed with the header's declared `byte_len`.
    ByteLenMismatch {
        /// Byte length declared in the header.
        declared_bytes: u64,
        /// Byte length recomputed from decoded fields.
        recomputed_bytes: usize,
    },
    /// Structural invariant between `pos`, history, MRoPE, or layer tensor lengths failed.
    InconsistentPayload(String),
}

impl fmt::Display for Hy4CheckpointCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid Hy4Checkpoint magic header"),
            Self::UnsupportedVersion { found } => write!(
                f,
                "unsupported Hy4Checkpoint format version {found} (expected {HY4_CHECKPOINT_FORMAT_VERSION})"
            ),
            Self::Truncated => f.write_str("truncated Hy4Checkpoint binary payload"),
            Self::TrailingBytes { trailing_bytes } => write!(
                f,
                "Hy4Checkpoint payload has {trailing_bytes} unexpected trailing bytes"
            ),
            Self::OversizedPayload {
                payload_bytes,
                max_bytes,
            } => write!(
                f,
                "Hy4Checkpoint payload of {payload_bytes} bytes exceeds limit of {max_bytes} bytes"
            ),
            Self::OversizedPosition {
                pos_tokens,
                max_tokens,
            } => write!(
                f,
                "Hy4Checkpoint position {pos_tokens} exceeds limit of {max_tokens} tokens"
            ),
            Self::InvalidLayerCount {
                layer_count,
                max_layers,
            } => write!(
                f,
                "invalid Hy4Checkpoint layer count {layer_count} (expected 1..={max_layers})"
            ),
            Self::UnknownLayerTag { layer_index, tag } => write!(
                f,
                "unknown Hy4Checkpoint layer tag 0x{tag:02x} at layer {layer_index}"
            ),
            Self::ByteLenMismatch {
                declared_bytes,
                recomputed_bytes,
            } => write!(
                f,
                "Hy4Checkpoint byte_len mismatch: header declared {declared_bytes}, recomputed {recomputed_bytes}"
            ),
            Self::InconsistentPayload(reason) => {
                write!(f, "inconsistent Hy4Checkpoint payload: {reason}")
            }
        }
    }
}

impl std::error::Error for Hy4CheckpointCodecError {}

struct CheckpointCursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> CheckpointCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], Hy4CheckpointCodecError> {
        let end = self
            .at
            .checked_add(count)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(Hy4CheckpointCodecError::Truncated)?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, Hy4CheckpointCodecError> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, Hy4CheckpointCodecError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, Hy4CheckpointCodecError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, Hy4CheckpointCodecError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, Hy4CheckpointCodecError> {
        let b = self.take(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(b);
        Ok(u64::from_le_bytes(arr))
    }

    fn read_len(&mut self) -> Result<usize, Hy4CheckpointCodecError> {
        let raw = self.read_u64()?;
        usize::try_from(raw).map_err(|_| Hy4CheckpointCodecError::OversizedPayload {
            payload_bytes: raw,
            max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
        })
    }
}

/// Host-RAM prefix-cache checkpoint of a [`Hy4Session`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hy4Checkpoint {
    pos: usize,
    rope_delta: i32,
    mrope_positions: Vec<[i32; 3]>,
    token_history: Vec<i32>,
    layers: Vec<CheckpointLayerData>,
    byte_len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CheckpointLayerData {
    Swa {
        start_pos: usize,
        window_rows_f16: Vec<u8>,
    },
    Dsa {
        kv_f16: Vec<u8>,
        ivg_f16: Vec<u8>,
        pooled_f16: Vec<u8>,
    },
}

impl Hy4Checkpoint {
    /// Committed token count captured in this checkpoint.
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Signed 3D MRoPE offset (`next_pos - prompt_len`) captured in this checkpoint.
    pub const fn rope_delta(&self) -> i32 {
        self.rope_delta
    }

    /// Captured 3D `(t, h, w)` MRoPE positions `0..pos` (or empty when unpopulated).
    pub fn mrope_positions(&self) -> &[[i32; 3]] {
        &self.mrope_positions
    }

    /// Committed token IDs `0..pos`.
    pub fn token_history(&self) -> &[i32] {
        &self.token_history
    }

    /// Number of per-layer KV/IndexPool records captured in this checkpoint.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Exact host-RAM payload footprint in bytes.
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Serialize this checkpoint into a self-describing versioned little-endian byte buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header_overhead = 8 + 2 + 8 + 8 + 4 + 8 + 8 + 4 + self.layers.len().saturating_mul(25);
        let mut out = Vec::with_capacity(self.byte_len.saturating_add(header_overhead));
        out.extend_from_slice(HY4_CHECKPOINT_MAGIC);
        out.extend_from_slice(&HY4_CHECKPOINT_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.byte_len as u64).to_le_bytes());
        out.extend_from_slice(&(self.pos as u64).to_le_bytes());
        out.extend_from_slice(&self.rope_delta.to_le_bytes());

        out.extend_from_slice(&(self.mrope_positions.len() as u64).to_le_bytes());
        for &[t, h, w] in &self.mrope_positions {
            out.extend_from_slice(&t.to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&w.to_le_bytes());
        }

        out.extend_from_slice(&(self.token_history.len() as u64).to_le_bytes());
        for &tok in &self.token_history {
            out.extend_from_slice(&tok.to_le_bytes());
        }

        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for layer in &self.layers {
            match layer {
                CheckpointLayerData::Swa {
                    start_pos,
                    window_rows_f16,
                } => {
                    out.push(CHECKPOINT_LAYER_TAG_SWA);
                    out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                    out.extend_from_slice(&(window_rows_f16.len() as u64).to_le_bytes());
                    out.extend_from_slice(window_rows_f16);
                }
                CheckpointLayerData::Dsa {
                    kv_f16,
                    ivg_f16,
                    pooled_f16,
                } => {
                    out.push(CHECKPOINT_LAYER_TAG_DSA);
                    out.extend_from_slice(&(kv_f16.len() as u64).to_le_bytes());
                    out.extend_from_slice(kv_f16);
                    out.extend_from_slice(&(ivg_f16.len() as u64).to_le_bytes());
                    out.extend_from_slice(ivg_f16);
                    out.extend_from_slice(&(pooled_f16.len() as u64).to_le_bytes());
                    out.extend_from_slice(pooled_f16);
                }
            }
        }
        out
    }

    /// Decode and strictly validate a serialized [`Hy4Checkpoint`] binary payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Hy4CheckpointCodecError> {
        if bytes.len() > MAX_HY4_CHECKPOINT_BYTES {
            return Err(Hy4CheckpointCodecError::OversizedPayload {
                payload_bytes: bytes.len() as u64,
                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
            });
        }
        let mut cursor = CheckpointCursor::new(bytes);
        let magic = cursor.take(8)?;
        if magic != HY4_CHECKPOINT_MAGIC {
            return Err(Hy4CheckpointCodecError::InvalidMagic);
        }
        let version = cursor.read_u16()?;
        if version != HY4_CHECKPOINT_FORMAT_VERSION {
            return Err(Hy4CheckpointCodecError::UnsupportedVersion { found: version });
        }

        let declared_bytes = cursor.read_u64()?;
        if declared_bytes > MAX_HY4_CHECKPOINT_BYTES as u64 {
            return Err(Hy4CheckpointCodecError::OversizedPayload {
                payload_bytes: declared_bytes,
                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
            });
        }

        let raw_pos = cursor.read_u64()?;
        let pos = usize::try_from(raw_pos)
            .ok()
            .filter(|&p| p <= MAX_HY4_CHECKPOINT_TOKENS)
            .ok_or(Hy4CheckpointCodecError::OversizedPosition {
                pos_tokens: raw_pos,
                max_tokens: MAX_HY4_CHECKPOINT_TOKENS,
            })?;
        let rope_delta = cursor.read_i32()?;

        let mrope_count = cursor.read_len()?;
        let mrope_wire_bytes = mrope_count.checked_mul(size_of::<[i32; 3]>()).ok_or(
            Hy4CheckpointCodecError::OversizedPayload {
                payload_bytes: u64::MAX,
                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
            },
        )?;
        let mrope_raw = cursor.take(mrope_wire_bytes)?;
        if mrope_count != 0 && mrope_count != pos {
            return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                "mrope_positions length ({mrope_count}) must be 0 or pos ({pos})"
            )));
        }
        let mut mrope_positions = Vec::with_capacity(mrope_count);
        for triple in mrope_raw.as_chunks::<12>().0 {
            let t = i32::from_le_bytes([triple[0], triple[1], triple[2], triple[3]]);
            let h = i32::from_le_bytes([triple[4], triple[5], triple[6], triple[7]]);
            let w = i32::from_le_bytes([triple[8], triple[9], triple[10], triple[11]]);
            mrope_positions.push([t, h, w]);
        }

        let history_count = cursor.read_len()?;
        let history_wire_bytes = history_count.checked_mul(size_of::<i32>()).ok_or(
            Hy4CheckpointCodecError::OversizedPayload {
                payload_bytes: u64::MAX,
                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
            },
        )?;
        let history_raw = cursor.take(history_wire_bytes)?;
        if history_count != pos {
            return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                "token_history length ({history_count}) disagrees with pos ({pos})"
            )));
        }
        let mut token_history = Vec::with_capacity(history_count);
        for chunk in history_raw.as_chunks::<4>().0 {
            token_history.push(i32::from_le_bytes(*chunk));
        }

        let layer_count = cursor.read_u32()? as usize;
        if layer_count == 0 || layer_count > MAX_HY4_CHECKPOINT_LAYERS {
            return Err(Hy4CheckpointCodecError::InvalidLayerCount {
                layer_count,
                max_layers: MAX_HY4_CHECKPOINT_LAYERS,
            });
        }
        if cursor.remaining() < layer_count {
            return Err(Hy4CheckpointCodecError::Truncated);
        }

        let mut recomputed_bytes = history_wire_bytes.checked_add(mrope_wire_bytes).ok_or(
            Hy4CheckpointCodecError::OversizedPayload {
                payload_bytes: u64::MAX,
                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
            },
        )?;
        let mut expected_kv_row_bytes: Option<usize> = None;
        let mut layers = Vec::with_capacity(layer_count);

        for layer_index in 0..layer_count {
            let tag = cursor.read_u8()?;
            match tag {
                CHECKPOINT_LAYER_TAG_SWA => {
                    let start_pos = cursor.read_len()?;
                    let window_bytes_len = cursor.read_len()?;
                    let window_slice = cursor.take(window_bytes_len)?;
                    if start_pos > pos {
                        return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                            "SWA layer {layer_index} start_pos ({start_pos}) exceeds pos ({pos})"
                        )));
                    }
                    let keep = pos - start_pos;
                    if keep == 0 {
                        if window_bytes_len != 0 {
                            return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                "SWA layer {layer_index} has keep=0 but {window_bytes_len} window bytes"
                            )));
                        }
                    } else {
                        let min_stride = keep.checked_mul(size_of::<u16>()).ok_or(
                            Hy4CheckpointCodecError::OversizedPayload {
                                payload_bytes: u64::MAX,
                                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                            },
                        )?;
                        if window_bytes_len == 0 || !window_bytes_len.is_multiple_of(min_stride) {
                            return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                "SWA layer {layer_index} window bytes ({window_bytes_len}) is not a positive f16 row multiple of keep ({keep})"
                            )));
                        }
                        let row_bytes = window_bytes_len / keep;
                        if let Some(prev) = expected_kv_row_bytes {
                            if prev != row_bytes {
                                return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                    "layer {layer_index} kv_row_bytes ({row_bytes}) disagrees with earlier layer ({prev})"
                                )));
                            }
                        } else {
                            expected_kv_row_bytes = Some(row_bytes);
                        }
                    }
                    recomputed_bytes = recomputed_bytes
                        .checked_add(window_bytes_len)
                        .filter(|&sum| sum <= MAX_HY4_CHECKPOINT_BYTES)
                        .ok_or(Hy4CheckpointCodecError::OversizedPayload {
                            payload_bytes: (recomputed_bytes as u64)
                                .saturating_add(window_bytes_len as u64),
                            max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                        })?;
                    layers.push(CheckpointLayerData::Swa {
                        start_pos,
                        window_rows_f16: window_slice.to_vec(),
                    });
                }
                CHECKPOINT_LAYER_TAG_DSA => {
                    let kv_bytes_len = cursor.read_len()?;
                    let kv_slice = cursor.take(kv_bytes_len)?;
                    let ivg_bytes_len = cursor.read_len()?;
                    let ivg_slice = cursor.take(ivg_bytes_len)?;
                    let pooled_bytes_len = cursor.read_len()?;
                    let pooled_slice = cursor.take(pooled_bytes_len)?;

                    if pos == 0 {
                        if kv_bytes_len != 0 || ivg_bytes_len != 0 || pooled_bytes_len != 0 {
                            return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                "DSA layer {layer_index} has pos=0 but non-empty KV/indexer slices"
                            )));
                        }
                    } else {
                        let min_stride = pos.checked_mul(size_of::<u16>()).ok_or(
                            Hy4CheckpointCodecError::OversizedPayload {
                                payload_bytes: u64::MAX,
                                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                            },
                        )?;
                        if kv_bytes_len == 0 || !kv_bytes_len.is_multiple_of(min_stride) {
                            return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                "DSA layer {layer_index} kv_f16 ({kv_bytes_len} bytes) is not a positive f16 row multiple of pos ({pos})"
                            )));
                        }
                        let row_bytes = kv_bytes_len / pos;
                        if let Some(prev) = expected_kv_row_bytes {
                            if prev != row_bytes {
                                return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                    "layer {layer_index} kv_row_bytes ({row_bytes}) disagrees with earlier layer ({prev})"
                                )));
                            }
                        } else {
                            expected_kv_row_bytes = Some(row_bytes);
                        }

                        if ivg_bytes_len == 0 {
                            if pooled_bytes_len != 0 {
                                return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                    "DSA layer {layer_index} has empty ivg_f16 but {pooled_bytes_len} bytes of pooled_f16"
                                )));
                            }
                        } else {
                            let expected_ivg = pos
                                .checked_mul(DSA_IVG_ROW_DIM * size_of::<u16>())
                                .ok_or(Hy4CheckpointCodecError::OversizedPayload {
                                    payload_bytes: u64::MAX,
                                    max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                                })?;
                            let expected_pooled = (pos / DSA_POOL_RATIO)
                                .checked_mul(DSA_IDX_DIM * size_of::<u16>())
                                .ok_or(Hy4CheckpointCodecError::OversizedPayload {
                                    payload_bytes: u64::MAX,
                                    max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                                })?;
                            if ivg_bytes_len != expected_ivg || pooled_bytes_len != expected_pooled
                            {
                                return Err(Hy4CheckpointCodecError::InconsistentPayload(format!(
                                    "DSA layer {layer_index} indexer byte lengths (ivg={ivg_bytes_len}, pooled={pooled_bytes_len}) disagree with expected (ivg={expected_ivg}, pooled={expected_pooled}) for pos={pos}"
                                )));
                            }
                        }
                    }

                    let layer_total = kv_bytes_len
                        .checked_add(ivg_bytes_len)
                        .and_then(|v| v.checked_add(pooled_bytes_len))
                        .ok_or(Hy4CheckpointCodecError::OversizedPayload {
                            payload_bytes: u64::MAX,
                            max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                        })?;
                    recomputed_bytes = recomputed_bytes
                        .checked_add(layer_total)
                        .filter(|&sum| sum <= MAX_HY4_CHECKPOINT_BYTES)
                        .ok_or(Hy4CheckpointCodecError::OversizedPayload {
                            payload_bytes: (recomputed_bytes as u64)
                                .saturating_add(layer_total as u64),
                            max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
                        })?;
                    layers.push(CheckpointLayerData::Dsa {
                        kv_f16: kv_slice.to_vec(),
                        ivg_f16: ivg_slice.to_vec(),
                        pooled_f16: pooled_slice.to_vec(),
                    });
                }
                other => {
                    return Err(Hy4CheckpointCodecError::UnknownLayerTag {
                        layer_index,
                        tag: other,
                    });
                }
            }
        }

        if cursor.remaining() != 0 {
            return Err(Hy4CheckpointCodecError::TrailingBytes {
                trailing_bytes: cursor.remaining(),
            });
        }
        if declared_bytes != recomputed_bytes as u64 {
            return Err(Hy4CheckpointCodecError::ByteLenMismatch {
                declared_bytes,
                recomputed_bytes,
            });
        }

        Ok(Self {
            pos,
            rope_delta,
            mrope_positions,
            token_history,
            layers,
            byte_len: recomputed_bytes,
        })
    }
}

/// Multimodal prefill payload pairing 3D `(t, h, w)` MRoPE positions with GPU-encoded
/// visual embeddings from [`Hy4VisionEncoder::encode_image`].
pub struct Hy4MultimodalInput<'a> {
    /// Prompt 3D MRoPE positions and verified image spans (`build_hy4_mrope_positions`).
    pub mrope: &'a Hy4MropePositions,
    /// Concatenated FP32 visual embeddings `[total_visual_rows, hidden_size]` on GPU.
    pub visual_embeddings: &'a Buffer,
}

/// One lane's speculative verification tree passed to [`Hy4FlashModel::forward_multi_lane_verify_gpu`].
pub struct Hy4VerifyLane<'a> {
    /// Target session holding this lane's committed KV/IndexPool caches.
    pub session: &'a mut Hy4Session,
    /// Tree node token IDs (`1..=MAX_MLA_TREE_NODES`), with root anchor at index `0`.
    pub tokens: &'a [u32],
    /// Topological parent indices (`parents[0] == -1`, `0 <= parents[t] < t` for `t >= 1`).
    pub parents: &'a [i8],
}

/// One lane's accepted path passed to [`Hy4FlashModel::commit_multi_lane_tree_paths`].
pub struct Hy4VerifyCommit<'a> {
    /// Target session to advance and compact.
    pub session: &'a mut Hy4Session,
    /// Original tree node token IDs submitted in [`Hy4VerifyLane::tokens`].
    pub tree_tokens: &'a [u32],
    /// Starting flat row offset of this lane in the preceding multi-lane verify batch.
    pub row_offset: usize,
    /// Strictly increasing accepted node indices (`accepted_nodes[0] == 0`).
    pub accepted_nodes: &'a [u8],
    /// Whether this lane's verified tree had non-chain side branches requiring KV/IVG compaction.
    pub is_branched: bool,
}

/// Per-request GPU inference state (`MLA` SWA rings, `DSA` `kv`/`ivg`/`pooled` caches,
/// 3D MRoPE offset, `DFly2` target hidden/DSA capture, and committed `token_history`).
pub struct Hy4Session {
    pos: usize,
    max_context_tokens: usize,
    rope_delta: i32,
    mrope_positions: Vec<[i32; 3]>,
    token_history: Vec<i32>,
    pub(crate) layers: Vec<SessionLayerCache>,
    pub(crate) last_final_hidden: Vec<f32>,
    pub(crate) dfly_capture: Option<Dfly2TargetCapture>,
    resident_bytes: usize,
}

impl Hy4Session {
    fn allocate(
        device: &Device,
        config: &Hy4Config,
        max_context_tokens: usize,
        swa_ring_capacity: usize,
    ) -> Result<Self, Hy4ModelError> {
        let tc = &config.text;
        let kv_row_dim = tc.kv_lora_rank + tc.qk_rope_head_dim;
        let kv_row_bytes = kv_row_dim * size_of::<u16>();
        let max_pools = max_context_tokens.div_ceil(DSA_POOL_RATIO).max(1);
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut resident_bytes = 0usize;

        for l in 0..tc.num_hidden_layers {
            if tc.is_swa_layer(l) {
                let kv_ring = device.buffer_untracked(swa_ring_capacity * kv_row_bytes)?;
                resident_bytes += kv_ring.len();
                layers.push(SessionLayerCache::Swa {
                    kv_ring,
                    ring_capacity: swa_ring_capacity,
                    window_size: tc.sliding_window,
                    kv_row_dim,
                });
            } else {
                let kv_cache = device.buffer_untracked(max_context_tokens * kv_row_bytes)?;
                resident_bytes += kv_cache.len();
                let (ivg_cache, pooled_cache) =
                    if matches!(tc.layer_attention_kind(l), Some(Hy4LayerAttentionKind::Dsa))
                        && tc.use_dsa
                        && tc.use_compressed_indexer
                    {
                        let ivg =
                            device.buffer_untracked(max_context_tokens * DSA_IVG_ROW_DIM * 2)?;
                        let pooled = device.buffer_untracked(max_pools * DSA_IDX_DIM * 2)?;
                        resident_bytes += ivg.len() + pooled.len();
                        (Some(ivg), Some(pooled))
                    } else {
                        (None, None)
                    };
                layers.push(SessionLayerCache::Dsa {
                    kv_cache,
                    ivg_cache,
                    pooled_cache,
                    kv_row_dim,
                });
            }
        }

        Ok(Self {
            pos: 0,
            max_context_tokens,
            rope_delta: 0,
            mrope_positions: Vec::new(),
            token_history: Vec::with_capacity(max_context_tokens.min(4096)),
            layers,
            last_final_hidden: Vec::new(),
            dfly_capture: None,
            resident_bytes,
        })
    }

    /// Current committed sequence length in tokens.
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Signed 3D MRoPE offset applied to post-prompt decode positions (`0` for text-only).
    pub const fn rope_delta(&self) -> i32 {
        self.rope_delta
    }

    /// Maximum sequence length supported by this session's allocated KV buffers.
    pub const fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    /// Committed token history `0..pos`.
    pub fn token_history(&self) -> &[i32] {
        &self.token_history
    }

    /// Last committed post-`model.norm` target hidden state (`h_{pos-1}`, `[hidden_size]`),
    /// populated whenever `DFly2` capture is active on this session.
    pub fn last_final_hidden(&self) -> Option<&[f32]> {
        (!self.last_final_hidden.is_empty()).then_some(self.last_final_hidden.as_slice())
    }

    /// Total GPU buffer bytes held by this session.
    pub const fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Enable `DFly2` target hidden-state and DSA IndexPool key-list capture on this session.
    pub fn enable_dfly_capture(
        &mut self,
        device: &Device,
        target_index_layers: &[usize],
        max_keys: usize,
    ) -> Result<(), Hy4ModelError> {
        if let Some(cap) = &self.dfly_capture {
            if cap.target_index_layers == target_index_layers && cap.max_keys == max_keys {
                return Ok(());
            }
        }
        let cap = Dfly2TargetCapture::allocate(
            device,
            target_index_layers,
            max_keys.max(16),
            MAX_MLA_TREE_NODES,
        )?;
        self.dfly_capture = Some(cap);
        Ok(())
    }

    /// Reset this session back to position `0` without reallocating GPU buffers.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.mrope_positions.clear();
        self.token_history.clear();
        self.last_final_hidden.clear();
        if let Some(cap) = &mut self.dfly_capture {
            cap.reset();
        }
    }

    /// Truncate committed sequence state back to `new_pos <= self.pos` (permitted
    /// whenever SWA rings have not overwritten `new_pos - window_size .. new_pos`).
    pub fn truncate(&mut self, new_pos: usize) -> Result<(), Hy4ModelError> {
        if new_pos > self.pos {
            return Err(Hy4ModelError::InvalidState(format!(
                "cannot truncate session from {} up to {new_pos}",
                self.pos
            )));
        }
        for layer in &self.layers {
            if let SessionLayerCache::Swa {
                ring_capacity,
                window_size,
                ..
            } = layer
            {
                let needed_oldest = new_pos.saturating_sub(*window_size);
                if self.pos.saturating_sub(needed_oldest) > *ring_capacity {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "SWA ring (capacity {ring_capacity}) wrapped past rollback target {new_pos} from pos {}",
                        self.pos
                    )));
                }
            }
        }
        self.pos = new_pos;
        self.token_history.truncate(new_pos);
        if self.mrope_positions.len() > new_pos {
            self.mrope_positions.truncate(new_pos);
        }
        if new_pos == 0 {
            self.rope_delta = 0;
            self.last_final_hidden.clear();
            if let Some(cap) = &mut self.dfly_capture {
                cap.reset();
            }
        }
        Ok(())
    }

    /// Capture a compact host-RAM [`Hy4Checkpoint`] at the current committed position.
    pub fn snapshot_checkpoint(&self) -> Hy4Checkpoint {
        self.snapshot_checkpoint_at(self.pos)
            .expect("snapshot_checkpoint_at(self.pos) is always in ring bounds")
    }

    /// Capture a compact host-RAM [`Hy4Checkpoint`] at an earlier committed position
    /// `pos <= self.pos` without splitting prefill chunks, returning `None` only if an
    /// SWA ring has already wrapped past `pos - window_size`.
    pub fn snapshot_checkpoint_at(&self, pos: usize) -> Option<Hy4Checkpoint> {
        if pos > self.pos {
            return None;
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut byte_len = pos * size_of::<i32>();

        for layer in &self.layers {
            match layer {
                SessionLayerCache::Swa {
                    kv_ring,
                    ring_capacity,
                    window_size,
                    kv_row_dim,
                } => {
                    let row_bytes = kv_row_dim * 2;
                    let keep = pos.min(*window_size);
                    let start_pos = pos - keep;
                    if self.pos.saturating_sub(start_pos) > *ring_capacity {
                        return None;
                    }
                    let mut window_rows_f16 = Vec::with_capacity(keep * row_bytes);
                    let raw = kv_ring.as_bytes();
                    for p in start_pos..pos {
                        let slot = p % *ring_capacity;
                        let off = slot * row_bytes;
                        window_rows_f16.extend_from_slice(&raw[off..off + row_bytes]);
                    }
                    byte_len += window_rows_f16.len();
                    layers.push(CheckpointLayerData::Swa {
                        start_pos,
                        window_rows_f16,
                    });
                }
                SessionLayerCache::Dsa {
                    kv_cache,
                    ivg_cache,
                    pooled_cache,
                    kv_row_dim,
                } => {
                    let kv_bytes = pos * kv_row_dim * 2;
                    let kv_f16 = kv_cache.as_bytes()[..kv_bytes].to_vec();
                    let ivg_f16 = ivg_cache.as_ref().map_or_else(Vec::new, |b| {
                        b.as_bytes()[..pos * DSA_IVG_ROW_DIM * 2].to_vec()
                    });
                    let completed_pools = pos / DSA_POOL_RATIO;
                    let pooled_f16 = pooled_cache.as_ref().map_or_else(Vec::new, |b| {
                        b.as_bytes()[..completed_pools * DSA_IDX_DIM * 2].to_vec()
                    });
                    byte_len += kv_f16.len() + ivg_f16.len() + pooled_f16.len();
                    layers.push(CheckpointLayerData::Dsa {
                        kv_f16,
                        ivg_f16,
                        pooled_f16,
                    });
                }
            }
        }

        let mrope_positions = if self.mrope_positions.len() >= pos {
            self.mrope_positions[..pos].to_vec()
        } else {
            Vec::new()
        };
        byte_len += mrope_positions.len() * size_of::<[i32; 3]>();

        Some(Hy4Checkpoint {
            pos,
            rope_delta: self.rope_delta,
            mrope_positions,
            token_history: self.token_history[..pos].to_vec(),
            layers,
            byte_len,
        })
    }

    /// Restore this session to `checkpoint`'s exact committed KV, DSA IndexPool, and
    /// Engram token history state.
    pub fn restore_checkpoint(&mut self, checkpoint: &Hy4Checkpoint) -> Result<(), Hy4ModelError> {
        if checkpoint.pos > self.max_context_tokens {
            return Err(Hy4ModelError::ContextExceeded {
                requested: checkpoint.pos,
                limit: self.max_context_tokens,
            });
        }
        if checkpoint.token_history.len() != checkpoint.pos {
            return Err(Hy4ModelError::InvalidState(format!(
                "checkpoint token_history length ({}) disagrees with pos ({})",
                checkpoint.token_history.len(),
                checkpoint.pos
            )));
        }
        if !checkpoint.mrope_positions.is_empty()
            && checkpoint.mrope_positions.len() != checkpoint.pos
        {
            return Err(Hy4ModelError::InvalidState(format!(
                "checkpoint mrope_positions length ({}) disagrees with pos ({})",
                checkpoint.mrope_positions.len(),
                checkpoint.pos
            )));
        }
        if checkpoint.layers.len() != self.layers.len() {
            return Err(Hy4ModelError::InvalidState(format!(
                "checkpoint layer count ({}) disagrees with session ({})",
                checkpoint.layers.len(),
                self.layers.len()
            )));
        }
        // Validate every layer's shape and byte length before writing any GPU buffer so
        // a mismatched checkpoint never leaves the session partially overwritten.
        for (dst, src) in self.layers.iter().zip(checkpoint.layers.iter()) {
            match (dst, src) {
                (
                    SessionLayerCache::Swa { kv_row_dim, .. },
                    CheckpointLayerData::Swa {
                        start_pos,
                        window_rows_f16,
                    },
                ) => {
                    if *start_pos > checkpoint.pos {
                        return Err(Hy4ModelError::InvalidState(
                            "corrupt SWA checkpoint start_pos".to_string(),
                        ));
                    }
                    let row_bytes = *kv_row_dim * 2;
                    let count = checkpoint.pos - *start_pos;
                    if window_rows_f16.len() != count * row_bytes {
                        return Err(Hy4ModelError::InvalidState(
                            "corrupt SWA checkpoint byte length".to_string(),
                        ));
                    }
                }
                (
                    SessionLayerCache::Dsa {
                        ivg_cache,
                        pooled_cache,
                        kv_row_dim,
                        ..
                    },
                    CheckpointLayerData::Dsa {
                        kv_f16,
                        ivg_f16,
                        pooled_f16,
                    },
                ) => {
                    let expected_kv = checkpoint.pos * *kv_row_dim * 2;
                    if kv_f16.len() != expected_kv {
                        return Err(Hy4ModelError::InvalidState(
                            "corrupt DSA checkpoint KV byte length".to_string(),
                        ));
                    }
                    let expected_ivg = if ivg_cache.is_some() {
                        checkpoint.pos * DSA_IVG_ROW_DIM * 2
                    } else {
                        0
                    };
                    if ivg_f16.len() != expected_ivg {
                        return Err(Hy4ModelError::InvalidState(
                            "corrupt DSA checkpoint IVG byte length".to_string(),
                        ));
                    }
                    let expected_pooled = if pooled_cache.is_some() {
                        (checkpoint.pos / DSA_POOL_RATIO) * DSA_IDX_DIM * 2
                    } else {
                        0
                    };
                    if pooled_f16.len() != expected_pooled {
                        return Err(Hy4ModelError::InvalidState(
                            "corrupt DSA checkpoint pooled byte length".to_string(),
                        ));
                    }
                }
                _ => {
                    return Err(Hy4ModelError::InvalidState(
                        "checkpoint attention layer kind mismatch".to_string(),
                    ));
                }
            }
        }

        for (dst, src) in self.layers.iter_mut().zip(checkpoint.layers.iter()) {
            match (dst, src) {
                (
                    SessionLayerCache::Swa {
                        kv_ring,
                        ring_capacity,
                        kv_row_dim,
                        ..
                    },
                    CheckpointLayerData::Swa {
                        start_pos,
                        window_rows_f16,
                    },
                ) => {
                    let row_bytes = *kv_row_dim * 2;
                    let count = checkpoint.pos - *start_pos;
                    for i in 0..count {
                        let slot = (*start_pos + i) % *ring_capacity;
                        kv_ring.write_range(
                            slot * row_bytes,
                            &window_rows_f16[i * row_bytes..(i + 1) * row_bytes],
                        )?;
                    }
                }
                (
                    SessionLayerCache::Dsa {
                        kv_cache,
                        ivg_cache,
                        pooled_cache,
                        ..
                    },
                    CheckpointLayerData::Dsa {
                        kv_f16,
                        ivg_f16,
                        pooled_f16,
                    },
                ) => {
                    if !kv_f16.is_empty() {
                        kv_cache.write_range(0, kv_f16)?;
                    }
                    if let Some(ivg) = ivg_cache {
                        if !ivg_f16.is_empty() {
                            ivg.write_range(0, ivg_f16)?;
                        }
                    }
                    if let Some(pooled) = pooled_cache {
                        if !pooled_f16.is_empty() {
                            pooled.write_range(0, pooled_f16)?;
                        }
                    }
                }
                _ => unreachable!("layer kinds validated above"),
            }
        }
        self.pos = checkpoint.pos;
        self.rope_delta = checkpoint.rope_delta;
        self.mrope_positions.clear();
        self.mrope_positions
            .extend_from_slice(&checkpoint.mrope_positions);
        self.token_history.clear();
        self.token_history
            .extend_from_slice(&checkpoint.token_history);
        self.last_final_hidden.clear();
        if let Some(cap) = &mut self.dfly_capture {
            cap.reset();
        }
        Ok(())
    }
}

/// Per-layer diagnostic capture returned by [`Hy4FlashModel::forward_inspect`].
#[derive(Debug, Clone)]
pub struct Hy4LayerTrace {
    /// 0-based layer index.
    pub layer_idx: usize,
    /// Post-Engram 4-stream tensor `[tokens * 4 * hidden_size]` when Engram ran at this layer.
    pub post_engram_4stream: Option<Vec<f32>>,
    /// Post-attention 4-stream tensor `[tokens * 4 * hidden_size]` (or `[tokens * hidden_size]` if `!enable_ihc`).
    pub post_attn_state: Vec<f32>,
    /// Post-MLP 4-stream tensor `[tokens * 4 * hidden_size]` (or `[tokens * hidden_size]` if `!enable_ihc`).
    pub post_mlp_state: Vec<f32>,
    /// Selected top-k expert IDs `[tokens * top_k]` on sparse LatentMoE layers.
    pub router_topk_ids: Option<Vec<u32>>,
    /// Normalized & scaled top-k expert weights `[tokens * top_k]` on sparse LatentMoE layers.
    pub router_topk_weights: Option<Vec<f32>>,
}

/// Full layer-by-layer inspection output from [`Hy4FlashModel::forward_inspect`].
#[derive(Debug, Clone)]
pub struct Hy4ForwardInspection {
    /// Per-layer traces `0..num_hidden_layers`.
    pub layers: Vec<Hy4LayerTrace>,
    /// Final RMS-normalized hidden state `h_final [tokens * hidden_size]`.
    pub final_hidden: Vec<f32>,
    /// Output logits `[vocab_size]` for the final token in the inspected batch.
    pub last_logits: Vec<f32>,
}

pub(crate) struct Hy4GpuTrunk {
    pub(crate) config: Hy4Config,
    moe_activation: MoeActivationKind,
    moe_scoring: MoeScoringKind,
    pub(crate) embed_tokens: GpuEmbed,
    hc_head: Option<GpuIhcHead>,
    final_norm: Buffer,
    pub(crate) lm_head: GpuLinear2d,
    layers: Vec<GpuLayer>,
}

/// Metal GPU runtime for `Hy4-flash` (`hy_v4_flash`).
pub struct Hy4FlashModel {
    device: Device,
    model_dir: Option<PathBuf>,
    gguf_mmproj_path: Option<PathBuf>,
    weight_identity: Option<String>,
    pub(crate) trunk: Hy4GpuTrunk,
    residency_plan: UmaResidencyPlan,
    max_context_tokens: usize,
    max_batch_tokens: usize,
    max_lanes: usize,
    swa_ring_capacity: usize,
    mrope_selector: Buffer,
    vision_encoder: Option<Hy4VisionEncoder>,
    engram_rt: Option<Hy4EngramRuntime>,
    moe_stream: Option<Hy4MoeStreamState>,
    ws: Hy4ForwardWorkspace,
    resident_weight_bytes: usize,
    disable_async_schedule: bool,
}

impl Hy4FlashModel {
    /// Open a `Hy4-flash` checkpoint directory on the default Metal GPU with default options.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, Hy4ModelError> {
        Ok(Self::open_with_options(directory, Hy4OpenOptions::default())?.0)
    }

    /// Open a `Hy4-flash` checkpoint directory with explicit [`Hy4OpenOptions`].
    pub fn open_with_options(
        directory: impl AsRef<Path>,
        options: Hy4OpenOptions<'_>,
    ) -> Result<(Self, Option<String>), Hy4ModelError> {
        let dir = directory.as_ref();
        let config = Hy4Config::from_file(&dir.join("config.json"))?;
        let weights = Hy4Weights::open(dir)?;
        let identity = if options.compute_identity {
            Some(weights.weight_identity()?)
        } else {
            None
        };

        let engram_store = if !config.text.engram_layer_ids.is_empty() {
            Some(Arc::new(EngramStore::open_auto(
                dir,
                &config,
                &weights,
                options.engram_cache_rows,
                DEFAULT_ENGRAM_CACHE_ROWS,
            )?))
        } else {
            None
        };

        let mut kernels = required_hy4_kernels();
        for &k in options.extra_kernels {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels)?;
        let mut model =
            Self::from_weights_and_engram(device, config, &weights, engram_store, options)?;
        model.model_dir = Some(dir.to_path_buf());
        model.weight_identity = identity.clone();
        Ok((model, identity))
    }

    /// Load a `hy_v4_flash` GGUF v3 checkpoint (zero-copy `MAP_PRIVATE` backbone,
    /// external `F_NOCACHE` `BF16` Engram outside GPU UMA, and lazy `mmproj` discovery).
    pub fn load_gguf(
        path: impl AsRef<Path>,
        auxiliary_paths: &[PathBuf],
        options: Hy4OpenOptions<'_>,
    ) -> Result<Self, Hy4ModelError> {
        let weights = Hy4GgufWeights::open_with_auxiliary(path, auxiliary_paths)?;
        let mut kernels = weights.required_kernels();
        for &k in options.extra_kernels {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels)?;
        Self::from_gguf_weights(device, &weights, options)
    }

    /// Upload and bind a validated [`Hy4GgufWeights`] checkpoint onto `device`.
    pub fn from_gguf_weights(
        device: Device,
        weights: &Hy4GgufWeights,
        options: Hy4OpenOptions<'_>,
    ) -> Result<Self, Hy4ModelError> {
        let config = weights.config().clone();
        let tc = &config.text;

        // First-layer RoPE / MRoPE interleaved layout probe (fail-closed on NeoX drift).
        let mrope_selector_bytes = build_hy4_mrope_selector(&config)?;
        if tc.qk_rope_head_dim == 64 {
            let expected_ref = metal::nn::mla::build_interleaved_mrope_selector([12, 10, 10], 64)?;
            let active_sec = tc
                .rope_parameters
                .get("deepseek_sparse_attention")
                .map(|r| r.mrope_section);
            if active_sec == Some([12, 10, 10]) && mrope_selector_bytes != expected_ref {
                return Err(Hy4ModelError::InvalidState(
                    "MRoPE selector probe mismatch for [12, 10, 10] interleaved layout".to_string(),
                ));
            }
        }

        let max_lanes = options.max_lanes.clamp(1, MAX_MOE_INDIRECT_GEMV_TOKENS);
        let raw_batch = options.max_batch_tokens.max(max_lanes).max(4);
        let max_batch_tokens = raw_batch.div_ceil(DSA_POOL_RATIO) * DSA_POOL_RATIO;
        let max_context_tokens = options.max_context_tokens.max(max_batch_tokens).max(64);
        let swa_ring_capacity = tc.sliding_window.saturating_add(max_batch_tokens.max(16));

        let gguf_disk_all = weights.build_gguf_expert_disk_index()?;
        let mut gguf_moe_layers = Vec::new();
        let mut layer_specs = Vec::new();
        let mut stream_idx_by_layer = vec![None; tc.num_hidden_layers];
        for (l, entry) in gguf_disk_all.iter().enumerate() {
            if let Some(idx) = entry {
                let pool_idx = gguf_moe_layers.len();
                stream_idx_by_layer[l] = Some(pool_idx);
                layer_specs.push(LayerExpertSpec {
                    num_experts: idx.num_experts,
                    top_k: tc.num_experts_per_tok,
                    bytes_per_expert: idx.bytes_per_expert,
                    visit_weight: 1,
                });
                gguf_moe_layers.push(idx.clone());
            }
        }

        // Non-expert UMA budget strictly excludes external NVMe Engram and lazy `mmproj`!
        let trunk_weight_bytes = weights.non_expert_weight_bytes() as usize;
        let session_kv_bytes = hy4_swa_fixed_bytes_per_lane(&config, max_batch_tokens)
            .saturating_add(hy4_kv_bytes_per_token(&config).saturating_mul(max_context_tokens));
        let ws_est_bytes =
            Hy4ForwardWorkspace::estimated_bytes(&config, max_batch_tokens, max_context_tokens);
        let fixed_non_expert_bytes = trunk_weight_bytes
            .saturating_add(session_kv_bytes)
            .saturating_add(ws_est_bytes)
            .saturating_add(options.extra_reserve_bytes);

        let recommended_max_working_set_bytes = device.recommended_max_working_set_bytes();
        let total_uma_bytes = metal::os::total_memory_bytes().unwrap_or_else(|| {
            (recommended_max_working_set_bytes / 3)
                .saturating_mul(4)
                .max(recommended_max_working_set_bytes)
        });
        let shard_paths = weights.backbone_shard_paths();
        let mut residency_plan = if layer_specs.is_empty() {
            UmaResidencyPlan {
                mode: blocks::ExpertResidencyMode::FullResident,
                layer_slots: Vec::new(),
                total_experts: 0,
                expert_budget_bytes: 0,
                shared_staging_bytes: 0,
                total_pool_bytes: 0,
            }
        } else {
            let total_routed_bytes: usize = layer_specs.iter().fold(0usize, |acc, s| {
                acc.saturating_add(s.num_experts.saturating_mul(s.bytes_per_expert))
            });
            let safe_budget = blocks::moe_cache::safe_uma_budget_bytes(
                recommended_max_working_set_bytes,
                total_uma_bytes,
                blocks::moe_cache::DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES,
            );
            let managed_uma = metal::os::managed_memory_bytes().unwrap_or(total_uma_bytes);
            let os_reserve = blocks::os_reserve_bytes(managed_uma);
            let non_streaming_live_ceiling = metal::os::host_vm_snapshot()
                .and_then(|snap| {
                    metal::os::compute_live_wireable_genie_ceiling_for_device(
                        snap,
                        0,
                        os_reserve,
                        Some(recommended_max_working_set_bytes),
                        false,
                    )
                })
                .map(|b| usize::try_from(b).unwrap_or(usize::MAX));
            let non_streaming_ceiling =
                non_streaming_live_ceiling.map_or(safe_budget, |live| safe_budget.min(live));
            let zero_copy_full_fits =
                matches!(options.residency_policy, ExpertResidencyPolicy::Auto)
                    && options
                        .auto_expert_pool_cap_bytes
                        .is_none_or(|cap| cap >= total_routed_bytes)
                    && fixed_non_expert_bytes.saturating_add(total_routed_bytes)
                        <= non_streaming_ceiling;
            if zero_copy_full_fits {
                let total_experts: usize = layer_specs.iter().map(|s| s.num_experts).sum();
                UmaResidencyPlan {
                    mode: blocks::ExpertResidencyMode::FullResident,
                    layer_slots: layer_specs.iter().map(|s| s.num_experts).collect(),
                    total_experts,
                    expert_budget_bytes: total_routed_bytes,
                    shared_staging_bytes: 0,
                    total_pool_bytes: total_routed_bytes,
                }
            } else {
                let inputs = ContextFirstResidencyInputs::new(
                    recommended_max_working_set_bytes,
                    total_uma_bytes,
                    fixed_non_expert_bytes,
                    0,
                    layer_specs,
                    options.residency_policy,
                )
                .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
                .with_hotset_profile(options.hotset_profile);
                plan_moe_residency_context_first(&inputs)?
            }
        };
        let all_experts_fit = !gguf_moe_layers.is_empty()
            && residency_plan.layer_slots.len() == gguf_moe_layers.len()
            && residency_plan
                .layer_slots
                .iter()
                .zip(gguf_moe_layers.iter())
                .all(|(&slots, layer)| slots >= layer.num_experts);
        if matches!(options.residency_policy, ExpertResidencyPolicy::Auto) && all_experts_fit {
            residency_plan.mode = blocks::ExpertResidencyMode::FullResident;
            residency_plan.shared_staging_bytes = 0;
        }
        let is_streamed = residency_plan.is_streamed();

        // Map backbone GGUF shards zero-copy when resident (NEVER map `engram_gguf_path`!).
        let shard_buffers: Vec<Option<Buffer>> = if is_streamed {
            vec![None; shard_paths.len()]
        } else {
            shard_paths
                .iter()
                .map(|p| map_gguf_shard_zero_copy(&device, p))
                .collect()
        };

        let upload_f32_buf = |name: &str| -> Result<Buffer, Hy4ModelError> {
            let vals = weights.read_tensor_f32(name)?;
            Ok(device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
        };
        let upload_linear =
            |name: &str, out_f: usize, in_f: usize| -> Result<GpuLinear2d, Hy4ModelError> {
                let st = weights.require_tensor(name)?;
                let path = &shard_paths[st.shard_index];
                let sb = shard_buffers.get(st.shard_index).and_then(Option::as_ref);
                GpuLinear2d::upload_gguf(&device, path, sb, &st.info, out_f, in_f)
            };

        let h = tc.hidden_size;
        let hc = tc.hc_mult;
        let vocab = tc.vocab_size;

        let emb_st = weights.require_tensor("token_embd.weight")?;
        let embed_tokens = GpuEmbed::upload_gguf(
            &device,
            &shard_paths[emb_st.shard_index],
            shard_buffers
                .get(emb_st.shard_index)
                .and_then(Option::as_ref),
            &emb_st.info,
            vocab,
            h,
        )?;
        let hc_head = if tc.enable_ihc {
            Some(GpuIhcHead {
                hc_head_base: upload_f32_buf("output_hc_base.weight")?,
                hc_head_fn: upload_f32_buf("output_hc_fn.weight")?,
                hc_head_scale: upload_f32_buf("output_hc_scale.weight")?,
            })
        } else {
            None
        };
        let final_norm = upload_f32_buf("output_norm.weight")?;
        let lm_head = upload_linear("output.weight", vocab, h)?;

        let engram_layers = config
            .gguf_engram
            .as_ref()
            .map_or(&[][..], |e| e.layers_0based.as_slice());

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for (l, &layer_pool_idx) in stream_idx_by_layer
            .iter()
            .enumerate()
            .take(tc.num_hidden_layers)
        {
            let is_swa = tc.is_swa_layer(l);
            let nh = tc.layer_num_heads(l);
            let q_lora = tc.q_lora_rank;
            let kv_lora = tc.kv_lora_rank;
            let qk_nope = tc.qk_nope_head_dim;
            let qk_rope = tc.qk_rope_head_dim;
            let qk_dim = qk_nope + qk_rope;
            let v_dim = tc.v_head_dim;

            let rope_key = if is_swa {
                "sliding_attention"
            } else {
                "deepseek_sparse_attention"
            };
            let theta = tc
                .rope_parameters
                .get(rope_key)
                .or_else(|| tc.rope_parameters.values().next())
                .map_or(10_000.0, |p| p.rope_theta as f32);

            let input_layernorm = upload_f32_buf(&format!("blk.{l}.attn_norm.weight"))?;
            // Landmine A: `ffn_norm` is pre-FFN (`post_attention_layernorm` field)!
            let post_attention_layernorm = upload_f32_buf(&format!("blk.{l}.ffn_norm.weight"))?;
            // Landmine A: `post_attention_norm` is post-`o_proj` sandwich norm!
            let post_proj_norm = Some(upload_f32_buf(&format!(
                "blk.{l}.post_attention_norm.weight"
            ))?);
            let post_mlp_norm = Some(upload_f32_buf(&format!("blk.{l}.post_ffw_norm.weight"))?);

            let hc_attn = if tc.enable_ihc {
                Some(GpuIhcLayer {
                    hc_base: upload_f32_buf(&format!("blk.{l}.hc_attn_base.weight"))?,
                    hc_fn: upload_f32_buf(&format!("blk.{l}.hc_attn_fn.weight"))?,
                    hc_scale: upload_f32_buf(&format!("blk.{l}.hc_attn_scale.weight"))?,
                })
            } else {
                None
            };
            let hc_mlp = if tc.enable_ihc {
                Some(GpuIhcLayer {
                    hc_base: upload_f32_buf(&format!("blk.{l}.hc_ffn_base.weight"))?,
                    hc_fn: upload_f32_buf(&format!("blk.{l}.hc_ffn_fn.weight"))?,
                    hc_scale: upload_f32_buf(&format!("blk.{l}.hc_ffn_scale.weight"))?,
                })
            } else {
                None
            };

            let kb_st = weights.require_tensor(&format!("blk.{l}.attn_k_b.weight"))?;
            let vb_st = weights.require_tensor(&format!("blk.{l}.attn_v_b.weight"))?;
            // Landmine B: `attn_k_b` & `attn_v_b` are already in Genie's [H, 512, 192] & [H, 256, 512] layout!
            let embed_q = GpuMla3d::upload_gguf(
                &device,
                &shard_paths[kb_st.shard_index],
                shard_buffers
                    .get(kb_st.shard_index)
                    .and_then(Option::as_ref),
                &kb_st.info,
            )?;
            let unembed_out = GpuMla3d::upload_gguf(
                &device,
                &shard_paths[vb_st.shard_index],
                shard_buffers
                    .get(vb_st.shard_index)
                    .and_then(Option::as_ref),
                &vb_st.info,
            )?;

            let indexer = if !is_swa && tc.use_dsa && tc.use_compressed_indexer {
                let idx_h = tc.indexer_head_dim();
                let idx_nh = tc.indexer_num_heads();
                let index_topk = tc.indexer_topk();
                let ratio = tc.indexer_compress_ratio();
                let top_pools = (index_topk / ratio.max(1)).saturating_sub(1).max(1);
                Some(GpuCompressedIndexer {
                    query_projection: upload_linear(
                        &format!("blk.{l}.indexer.attn_q_b.weight"),
                        idx_nh * idx_h,
                        q_lora,
                    )?,
                    head_weight_projection: upload_linear(
                        &format!("blk.{l}.indexer.proj.weight"),
                        idx_nh,
                        h,
                    )?,
                    token_key_projection: upload_linear(
                        &format!("blk.{l}.indexer.attn_k.weight"),
                        idx_h,
                        h,
                    )?,
                    token_key_norm: upload_f32_buf(&format!("blk.{l}.indexer.k_norm.weight"))?,
                    key_gate_projection: upload_linear(
                        &format!("blk.{l}.indexer_compressor_gate.weight"),
                        idx_h,
                        idx_h,
                    )?,
                    key_value_projection: upload_linear(
                        &format!("blk.{l}.indexer_compressor_value.weight"),
                        idx_h,
                        idx_h,
                    )?,
                    key_norm: upload_f32_buf(&format!("blk.{l}.indexer_compressor_norm.weight"))?,
                    intra_group_ape: upload_f32_buf(&format!(
                        "blk.{l}.indexer_compressor_ape.weight"
                    ))?,
                    num_heads: idx_nh,
                    index_topk,
                    top_pools,
                })
            } else {
                None
            };

            let self_attn = GpuAttention {
                num_heads: nh,
                theta,
                q_a_proj: upload_linear(&format!("blk.{l}.attn_q_a.weight"), q_lora, h)?,
                q_a_layernorm: upload_f32_buf(&format!("blk.{l}.attn_q_a_norm.weight"))?,
                q_b_proj: upload_linear(&format!("blk.{l}.attn_q_b.weight"), nh * qk_dim, q_lora)?,
                kv_a_proj_with_mqa: upload_linear(
                    &format!("blk.{l}.attn_kv_a_mqa.weight"),
                    kv_lora + qk_rope,
                    h,
                )?,
                kv_a_layernorm: upload_f32_buf(&format!("blk.{l}.attn_kv_a_norm.weight"))?,
                embed_q,
                unembed_out,
                linear_gate: upload_linear(&format!("blk.{l}.attn_gate.weight"), nh * v_dim, h)?,
                o_proj: upload_linear(&format!("blk.{l}.attn_output.weight"), h, nh * v_dim)?,
                post_proj_norm,
                learnable_sink: upload_f32_buf(&format!("blk.{l}.attn_sinks.weight"))?,
                indexer,
            };

            let engram = if let Some(mod_idx) = engram_layers.iter().position(|&el| el == l) {
                let eng_cfg = config.gguf_engram.as_ref().expect("checked");
                let num_heads = eng_cfg.heads_per_ngram * 2;
                let head_dim = eng_cfg.row_dim;
                let in_dim = num_heads * head_dim;
                let kv_st = weights.require_tensor(&format!("blk.{l}.engram_kv.weight"))?;
                let [k0, k1, k2, k3, v_proj] = GpuLinear2d::upload_gguf_row_slabs::<5>(
                    &device,
                    &shard_paths[kv_st.shard_index],
                    shard_buffers
                        .get(kv_st.shard_index)
                        .and_then(Option::as_ref),
                    &kv_st.info,
                    h,
                    in_dim,
                )?;
                let kv_biases = Some(upload_f32_buf(&format!("blk.{l}.engram_kv_b.weight"))?);
                // Landmine C: `engram_gate` pre-folds `norm_key * norm_query`; bind `norm_query = ones`!
                let norm_key = upload_f32_buf(&format!("blk.{l}.engram_gate.weight"))?;
                let norm_query =
                    device.buffer_from_bytes(&f32_slice_to_bytes(&vec![1.0f32; hc * h]))?;
                let lookup_per_head_norms =
                    upload_f32_buf(&format!("blk.{l}.engram_lookup_norm.weight"))?;
                let unified_pre_gamma =
                    upload_f32_buf(&format!("blk.{l}.engram_pre_gamma.weight"))?;
                let unified_per_hc_scales =
                    upload_f32_buf(&format!("blk.{l}.engram_hc_scale.weight"))?;
                Some(GpuEngramLayer {
                    module_idx: mod_idx,
                    num_heads,
                    head_dim,
                    key_projs: [k0, k1, k2, k3],
                    value_proj: v_proj,
                    kv_biases,
                    lookup_per_head_norms,
                    norm_key,
                    norm_query,
                    unified_per_hc_scales,
                    unified_pre_gamma,
                })
            } else {
                None
            };

            let mlp = match tc.layer_mlp_kind(l) {
                Some(Hy4MlpKind::Dense) => {
                    let inter = tc.intermediate_size;
                    GpuMlp::Dense(Box::new(GpuDenseMlp {
                        gate_proj: upload_linear(&format!("blk.{l}.ffn_gate.weight"), inter, h)?,
                        up_proj: upload_linear(&format!("blk.{l}.ffn_up.weight"), inter, h)?,
                        down_proj: upload_linear(&format!("blk.{l}.ffn_down.weight"), h, inter)?,
                        post_norm: post_mlp_norm,
                        intermediate_size: inter,
                    }))
                }
                Some(Hy4MlpKind::Sparse) => {
                    let lat = tc.latent_expert_dim();
                    let moe_inter = tc.moe_intermediate_size;
                    let n_exp = tc.n_routed_experts;
                    let gate = upload_linear(&format!("blk.{l}.ffn_gate_inp.weight"), n_exp, h)?;
                    let bias_name = format!("blk.{l}.exp_probs_b.bias");
                    let bias = if weights.shards().tensor(&bias_name).is_some() {
                        Some(upload_f32_buf(&bias_name)?)
                    } else {
                        None
                    };
                    let routed_down =
                        upload_linear(&format!("blk.{l}.ffn_routed_down.weight"), lat, h)?;
                    let routed_up =
                        upload_linear(&format!("blk.{l}.ffn_routed_up.weight"), h, lat)?;

                    let pool_idx = layer_pool_idx.expect("sparse layer indexed");
                    let idx = &gguf_moe_layers[pool_idx];
                    let experts = if is_streamed {
                        GpuExpertsBackend::GgmlStreamed {
                            pool_layer_idx: pool_idx,
                            gate_up_format: idx.gate_up_format,
                            down_format: idx.down_format,
                            gate_slot_stride: idx.gate_slot_stride as u64,
                            up_slot_stride: idx.up_slot_stride as u64,
                            down_slot_stride: idx.down_slot_stride as u64,
                            gate_row_stride: idx.gate_row_stride_bytes,
                            down_row_stride: idx.down_row_stride_bytes,
                        }
                    } else {
                        let bind_exps = |name: &str,
                                         fmt: GgmlMoeFormat,
                                         row_stride: usize,
                                         exp_bytes: usize|
                         -> Result<GgmlResidentMatrix, Hy4ModelError> {
                            let st = weights.require_tensor(name)?;
                            let logical_bytes = n_exp.checked_mul(exp_bytes).ok_or_else(|| {
                                WeightsError::ShapeDisagreement {
                                    key: name.to_string(),
                                    reason: "expert matrix logical byte size overflow".to_string(),
                                }
                            })?;
                            if st.info.byte_len != logical_bytes as u64 {
                                return Err(WeightsError::ShapeDisagreement {
                                    key: name.to_string(),
                                    reason: format!(
                                        "expected {logical_bytes} bytes ({n_exp} experts * {exp_bytes} B), got {}",
                                        st.info.byte_len
                                    ),
                                }
                                .into());
                            }
                            if let Some(sb) =
                                shard_buffers.get(st.shard_index).and_then(Option::as_ref)
                            {
                                if st
                                    .info
                                    .data_offset
                                    .checked_add(logical_bytes as u64)
                                    .is_none_or(|end| end > sb.len() as u64)
                                {
                                    return Err(WeightsError::CorruptSpan {
                                        path: shard_paths[st.shard_index].clone(),
                                        key: name.to_string(),
                                    }
                                    .into());
                                }
                                Ok(GgmlResidentMatrix {
                                    buffer: sb.clone(),
                                    format: fmt,
                                    base_byte_offset: st.info.data_offset,
                                    expert_stride_bytes: exp_bytes as u64,
                                    row_stride_bytes: row_stride,
                                    logical_bytes,
                                })
                            } else {
                                let raw = read_gguf_tensor_raw_from_path(
                                    &shard_paths[st.shard_index],
                                    &st.info,
                                )?;
                                Ok(GgmlResidentMatrix {
                                    buffer: device.buffer_from_bytes(&raw)?,
                                    format: fmt,
                                    base_byte_offset: 0,
                                    expert_stride_bytes: exp_bytes as u64,
                                    row_stride_bytes: row_stride,
                                    logical_bytes,
                                })
                            }
                        };
                        GpuExpertsBackend::GgmlResident {
                            gate: bind_exps(
                                &format!("blk.{l}.ffn_gate_exps.weight"),
                                idx.gate_up_format,
                                idx.gate_row_stride_bytes,
                                idx.gate_expert_bytes,
                            )?,
                            up: bind_exps(
                                &format!("blk.{l}.ffn_up_exps.weight"),
                                idx.gate_up_format,
                                idx.up_row_stride_bytes,
                                idx.up_expert_bytes,
                            )?,
                            down: bind_exps(
                                &format!("blk.{l}.ffn_down_exps.weight"),
                                idx.down_format,
                                idx.down_row_stride_bytes,
                                idx.down_expert_bytes,
                            )?,
                        }
                    };

                    let shared_experts = if tc.n_shared_experts > 0 {
                        let sh_inter = moe_inter * tc.n_shared_experts;
                        Some(GpuDenseMlp {
                            gate_proj: upload_linear(
                                &format!("blk.{l}.ffn_gate_shexp.weight"),
                                sh_inter,
                                h,
                            )?,
                            up_proj: upload_linear(
                                &format!("blk.{l}.ffn_up_shexp.weight"),
                                sh_inter,
                                h,
                            )?,
                            down_proj: upload_linear(
                                &format!("blk.{l}.ffn_down_shexp.weight"),
                                h,
                                sh_inter,
                            )?,
                            post_norm: None,
                            intermediate_size: sh_inter,
                        })
                    } else {
                        None
                    };

                    GpuMlp::LatentMoe(Box::new(GpuLatentMoe {
                        gate,
                        bias,
                        routed_down,
                        routed_up,
                        experts,
                        shared_experts,
                        combine_output_norm: post_mlp_norm,
                    }))
                }
                None => {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "layer {l} has invalid mlp kind"
                    )));
                }
            };

            layers.push(GpuLayer {
                input_layernorm,
                post_attention_layernorm,
                hc_attn,
                hc_mlp,
                engram,
                self_attn,
                mlp,
            });
        }

        // Open external NVMe BF16 Engram store strictly outside GPU UMA (`F_NOCACHE` `pread` only!).
        let engram_rt = if let Some(eng_cfg) = &config.gguf_engram {
            let eng_path = weights.engram_gguf_path().ok_or_else(|| {
                Hy4ModelError::InvalidState(
                    "GGUF config enables Engram but no companion Engram GGUF path resolved"
                        .to_string(),
                )
            })?;
            let row_bytes = eng_cfg.row_dim * 2;
            let cache_budget_bytes = options
                .engram_cache_rows
                .map_or(DEFAULT_GGUF_ENGRAM_CACHE_BYTES, |r| {
                    r.saturating_mul(row_bytes)
                });
            let store = Arc::new(EngramStore::open_gguf_bf16(
                eng_path,
                &eng_cfg.layers_0based,
                eng_cfg.row_dim,
                eng_cfg.required_rows,
                cache_budget_bytes,
            )?);
            Some(Hy4EngramRuntime::build_gguf(
                &config,
                store,
                options.disable_async_schedule,
            )?)
        } else {
            None
        };

        let moe_ws_experts = if is_streamed {
            residency_plan
                .layer_slots
                .iter()
                .copied()
                .max()
                .unwrap_or(tc.n_routed_experts)
        } else {
            tc.n_routed_experts
        };

        let moe_stream = if is_streamed {
            let mut pool_layers = Vec::with_capacity(gguf_moe_layers.len());
            let mut caches = Vec::with_capacity(gguf_moe_layers.len());
            for (i, idx) in gguf_moe_layers.iter().enumerate() {
                let slots = residency_plan.layer_slots[i];
                pool_layers.push(MoeLayerSlotPool::allocate_with_layout(
                    &device,
                    slots,
                    idx.slot_precision(),
                    MoeW13Layout::Split,
                )?);
                caches.push(MoeLayerCache::new(idx.num_experts, slots)?);
            }
            #[cfg(all(test, feature = "device-tests"))]
            let transport = if options.force_pread_transport {
                AnyIoTransport::Pread(PreadTransport::open(shard_paths)?)
            } else {
                AnyIoTransport::open_auto(&device, shard_paths)?
            };
            #[cfg(not(all(test, feature = "device-tests")))]
            let transport = AnyIoTransport::open_auto(&device, shard_paths)?;
            let is_pread = matches!(&transport, AnyIoTransport::Pread(_));

            let pool = MoeSlotPool::new(&device, pool_layers, None)?;
            let stream_ws = MoeStreamWorkspace::allocate(
                &device,
                max_batch_tokens,
                tc.num_experts_per_tok,
                tc.latent_expert_dim(),
            )?;
            let promoted_resident = vec![false; gguf_moe_layers.len()];
            Some(Hy4MoeStreamState {
                disk_index: Vec::new(),
                gguf_disk_index: gguf_moe_layers,
                transport,
                is_pread,
                pool,
                caches,
                promoted_resident,
                stream_ws,
                topk_scratch: Vec::with_capacity(max_batch_tokens * tc.num_experts_per_tok),
                lookahead_topk_scratch: Vec::new(),
                pread_interleave_scratch: Vec::new(),
                pending_prefetch: None,
                lookahead_enabled: false,
                gpu_wave_ewma_secs: 0.001,
                poisoned: false,
                stats_enabled: Hy4MoeStreamState::stats_enabled_from_env(),
                step_stats: MoeStreamStats::default(),
                cum_stats: MoeStreamStats::default(),
                #[cfg(test)]
                fault_countdown: None,
            })
        } else {
            None
        };

        let ws = Hy4ForwardWorkspace::allocate(
            &device,
            &config,
            max_batch_tokens,
            max_context_tokens,
            moe_ws_experts,
            engram_rt.as_ref().map_or(0, |rt| rt.resolved_layers.len()),
        )?;

        let mut resident_weight_bytes = embed_tokens.resident_bytes()
            + hc_head.as_ref().map_or(0, GpuIhcHead::resident_bytes)
            + final_norm.len()
            + lm_head.resident_bytes()
            + layers.iter().map(GpuLayer::resident_bytes).sum::<usize>();
        if let Some(st) = &moe_stream {
            resident_weight_bytes += st.pool.resident_bytes();
        }

        let moe_activation = match tc.swiglu_limit {
            Some(limit) => MoeActivationKind::ClampedSwiGlu { limit },
            None => MoeActivationKind::SwiGlu,
        };
        let moe_scoring = if tc.moe_router_use_sigmoid {
            MoeScoringKind::Sigmoid
        } else {
            MoeScoringKind::Softmax
        };
        let mrope_selector = device.buffer_from_bytes(&mrope_selector_bytes)?;

        let trunk = Hy4GpuTrunk {
            config,
            moe_activation,
            moe_scoring,
            embed_tokens,
            hc_head,
            final_norm,
            lm_head,
            layers,
        };

        Ok(Self {
            device,
            model_dir: None,
            gguf_mmproj_path: weights.mmproj_gguf_path().map(Path::to_path_buf),
            weight_identity: Some(weights.weight_identity().to_string()),
            trunk,
            residency_plan,
            max_context_tokens,
            max_batch_tokens,
            max_lanes,
            swa_ring_capacity,
            mrope_selector,
            vision_encoder: None,
            engram_rt,
            moe_stream,
            ws,
            resident_weight_bytes,
            disable_async_schedule: options.disable_async_schedule,
        })
    }

    /// Upload a validated [`Hy4Weights`] checkpoint + optional [`EngramStore`] onto `device`.
    pub fn from_weights_and_engram(
        device: Device,
        config: Hy4Config,
        weights: &Hy4Weights,
        engram_store: Option<Arc<EngramStore>>,
        options: Hy4OpenOptions<'_>,
    ) -> Result<Self, Hy4ModelError> {
        let mapped = weights.map_architecture(&config)?;
        let disk_index = weights.build_expert_disk_index(&config)?;

        let max_lanes = options.max_lanes.clamp(1, MAX_MOE_INDIRECT_GEMV_TOKENS);
        let raw_batch = options.max_batch_tokens.max(max_lanes).max(4);
        let max_batch_tokens = raw_batch.div_ceil(DSA_POOL_RATIO) * DSA_POOL_RATIO;
        let max_context_tokens = options.max_context_tokens.max(max_batch_tokens).max(64);
        let swa_ring_capacity = config
            .text
            .sliding_window
            .saturating_add(max_batch_tokens.max(16));

        let mut moe_disk_layers = Vec::new();
        let mut layer_specs = Vec::new();
        let mut layer_precisions = Vec::new();
        let mut stream_idx_by_layer = vec![None; config.text.num_hidden_layers];
        let mut any_split_w13 = false;

        for (l, entry) in disk_index.layers.iter().enumerate() {
            if let Some(idx) = entry {
                if idx.w13_is_split {
                    any_split_w13 = true;
                }
                let prec = slot_precision_for_layer(idx)?;
                let pool_idx = moe_disk_layers.len();
                stream_idx_by_layer[l] = Some(pool_idx);
                layer_specs.push(LayerExpertSpec {
                    num_experts: idx.num_experts,
                    top_k: config.text.num_experts_per_tok,
                    bytes_per_expert: idx.bytes_per_expert,
                    visit_weight: 1,
                });
                layer_precisions.push(prec);
                moe_disk_layers.push(idx.clone());
            }
        }

        // Exclude `vision_tower.*` (not uploaded by text runtime) and external NVMe Engram tables!
        let trunk_weight_bytes = weights
            .non_expert_weight_bytes_from_index(&disk_index)
            .saturating_sub(weights.vision_weight_bytes());
        let session_kv_bytes = hy4_swa_fixed_bytes_per_lane(&config, max_batch_tokens)
            .saturating_add(hy4_kv_bytes_per_token(&config).saturating_mul(max_context_tokens));
        let ws_est_bytes =
            Hy4ForwardWorkspace::estimated_bytes(&config, max_batch_tokens, max_context_tokens);
        let fixed_non_expert_bytes = trunk_weight_bytes
            .saturating_add(session_kv_bytes)
            .saturating_add(ws_est_bytes)
            .saturating_add(options.extra_reserve_bytes);

        let max_split_bytes = disk_index.max_split_staging_bytes();
        let mut k_stage = split_staging_capacity_experts(
            max_split_bytes,
            config.text.num_experts_per_tok,
            config.text.n_routed_experts,
        );
        let shared_staging_bytes = if max_split_bytes > 0 {
            MoeSplitStagingBuffer::required_bytes(k_stage, max_split_bytes)?
        } else {
            0
        };

        let recommended_max_working_set_bytes = device.recommended_max_working_set_bytes();
        let total_uma_bytes = metal::os::total_memory_bytes().unwrap_or_else(|| {
            (recommended_max_working_set_bytes / 3)
                .saturating_mul(4)
                .max(recommended_max_working_set_bytes)
        });
        let residency_plan = if layer_specs.is_empty() {
            UmaResidencyPlan {
                mode: blocks::ExpertResidencyMode::FullResident,
                layer_slots: Vec::new(),
                total_experts: 0,
                expert_budget_bytes: 0,
                shared_staging_bytes: 0,
                total_pool_bytes: 0,
            }
        } else {
            let primary_inputs = ContextFirstResidencyInputs::new(
                recommended_max_working_set_bytes,
                total_uma_bytes,
                fixed_non_expert_bytes,
                shared_staging_bytes,
                layer_specs.clone(),
                options.residency_policy,
            )
            .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
            .with_hotset_profile(options.hotset_profile);
            match plan_moe_residency_context_first(&primary_inputs) {
                Ok(plan) => plan,
                Err(blocks::MoeCacheError::InsufficientUma { .. })
                    if k_stage > config.text.num_experts_per_tok =>
                {
                    k_stage = config.text.num_experts_per_tok;
                    let fallback_staging_bytes = if max_split_bytes > 0 {
                        MoeSplitStagingBuffer::required_bytes(k_stage, max_split_bytes)?
                    } else {
                        0
                    };
                    let fallback_inputs = ContextFirstResidencyInputs::new(
                        recommended_max_working_set_bytes,
                        total_uma_bytes,
                        fixed_non_expert_bytes,
                        fallback_staging_bytes,
                        layer_specs,
                        options.residency_policy,
                    )
                    .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
                    .with_hotset_profile(options.hotset_profile);
                    plan_moe_residency_context_first(&fallback_inputs)?
                }
                Err(err) => return Err(err.into()),
            }
        };

        let is_streamed = residency_plan.is_streamed();
        // Only zero-copy-map whole safetensors shards when all routed experts are resident AND
        // pre-interleaved on disk (`!any_split_w13`). Otherwise `F_NOCACHE` `pread` avoids
        // wiring un-interleaved shard pages alongside the interleaved GPU buffers.
        let shards = if is_streamed || any_split_w13 {
            ShardBuffers::empty()
        } else {
            ShardBuffers::from_weights(&device, weights)
        };
        let nocache = weights.open_nocache_readers()?;
        let upload_ctx = UploadContext {
            device: &device,
            shards: &shards,
            weights,
            nocache: &nocache,
        };

        let embed_tokens = GpuEmbed::upload(&upload_ctx, &mapped.embed_tokens)?;
        let hc_head = match &mapped.hc_head {
            Some(h) => Some(GpuIhcHead::upload(&upload_ctx, h)?),
            None => None,
        };
        let final_norm = upload_ctx.upload_f32(&mapped.norm)?;
        let lm_head = GpuLinear2d::upload(&upload_ctx, &mapped.lm_head)?;

        let mut resolved_engram_layers = Vec::new();
        for layer in &mapped.layers {
            if let Some(eng) = &layer.engram {
                resolved_engram_layers.push(eng.layer_idx);
            }
        }

        let mut layers = Vec::with_capacity(mapped.layers.len());
        let mut eng_cursor = 0usize;
        for (l, ml) in mapped.layers.iter().enumerate() {
            let eng_mod_idx = if ml.engram.is_some() {
                let idx = eng_cursor;
                eng_cursor += 1;
                Some(idx)
            } else {
                None
            };
            let stream_pool_idx = if is_streamed {
                stream_idx_by_layer[l]
            } else {
                None
            };
            layers.push(GpuLayer::upload(
                &upload_ctx,
                l,
                ml,
                &config,
                eng_mod_idx,
                stream_pool_idx,
            )?);
        }

        let engram_rt = if !resolved_engram_layers.is_empty() {
            let lookup_meta = mapped.engram_lookup_table.as_ref().ok_or_else(|| {
                Hy4ModelError::InvalidState(
                    "engram_layer_ids non-empty without engram_lookup_table".to_string(),
                )
            })?;
            let store = engram_store.ok_or_else(|| {
                Hy4ModelError::InvalidState(
                    "Engram layers present in checkpoint but no EngramStore supplied".to_string(),
                )
            })?;
            Some(Hy4EngramRuntime::build(
                &config,
                weights,
                lookup_meta,
                resolved_engram_layers,
                store,
                options.disable_async_schedule,
            )?)
        } else {
            None
        };

        let moe_ws_experts = if is_streamed {
            residency_plan
                .layer_slots
                .iter()
                .copied()
                .max()
                .unwrap_or(config.text.n_routed_experts)
        } else {
            config.text.n_routed_experts
        };

        let moe_stream = if is_streamed {
            let mut pool_layers = Vec::with_capacity(moe_disk_layers.len());
            let mut caches = Vec::with_capacity(moe_disk_layers.len());
            for (i, idx) in moe_disk_layers.iter().enumerate() {
                let slots = residency_plan.layer_slots[i];
                pool_layers.push(MoeLayerSlotPool::allocate(
                    &device,
                    slots,
                    layer_precisions[i],
                )?);
                caches.push(MoeLayerCache::new(idx.num_experts, slots)?);
            }
            #[cfg(all(test, feature = "device-tests"))]
            let transport = if options.force_pread_transport {
                AnyIoTransport::Pread(PreadTransport::open(weights.shard_paths())?)
            } else {
                AnyIoTransport::open_auto(&device, weights.shard_paths())?
            };
            #[cfg(not(all(test, feature = "device-tests")))]
            let transport = AnyIoTransport::open_auto(&device, weights.shard_paths())?;
            let is_pread = matches!(&transport, AnyIoTransport::Pread(_));

            let staging = if max_split_bytes > 0 {
                let cap = if is_pread { 1 } else { k_stage };
                Some(MoeSplitStagingBuffer::allocate_bytes(
                    &device,
                    cap,
                    max_split_bytes,
                )?)
            } else {
                None
            };
            let pool = MoeSlotPool::new(&device, pool_layers, staging)?;
            let stream_ws = MoeStreamWorkspace::allocate(
                &device,
                max_batch_tokens,
                config.text.num_experts_per_tok,
                config.text.latent_expert_dim(),
            )?;
            let pread_interleave_scratch = if is_pread && max_split_bytes > 0 {
                vec![0u8; max_split_bytes]
            } else {
                Vec::new()
            };
            let promoted_resident = vec![false; moe_disk_layers.len()];
            Some(Hy4MoeStreamState {
                disk_index: moe_disk_layers,
                gguf_disk_index: Vec::new(),
                transport,
                is_pread,
                pool,
                caches,
                promoted_resident,
                stream_ws,
                topk_scratch: Vec::with_capacity(
                    max_batch_tokens * config.text.num_experts_per_tok,
                ),
                lookahead_topk_scratch: Vec::new(),
                pread_interleave_scratch,
                pending_prefetch: None,
                lookahead_enabled: prefill_lookahead_enabled(),
                gpu_wave_ewma_secs: 0.001,
                poisoned: false,
                stats_enabled: Hy4MoeStreamState::stats_enabled_from_env(),
                step_stats: MoeStreamStats::default(),
                cum_stats: MoeStreamStats::default(),
                #[cfg(test)]
                fault_countdown: None,
            })
        } else {
            None
        };

        let ws = Hy4ForwardWorkspace::allocate(
            &device,
            &config,
            max_batch_tokens,
            max_context_tokens,
            moe_ws_experts,
            engram_rt.as_ref().map_or(0, |rt| rt.resolved_layers.len()),
        )?;

        let mut resident_weight_bytes = embed_tokens.resident_bytes()
            + hc_head.as_ref().map_or(0, GpuIhcHead::resident_bytes)
            + final_norm.len()
            + lm_head.resident_bytes()
            + layers.iter().map(GpuLayer::resident_bytes).sum::<usize>();
        if let Some(st) = &moe_stream {
            resident_weight_bytes += st.pool.resident_bytes();
        }

        let moe_activation = match config.text.swiglu_limit {
            Some(limit) => MoeActivationKind::ClampedSwiGlu { limit },
            None => MoeActivationKind::SwiGlu,
        };
        let moe_scoring = if config.text.moe_router_use_sigmoid {
            MoeScoringKind::Sigmoid
        } else {
            MoeScoringKind::Softmax
        };

        let mrope_selector_bytes = build_hy4_mrope_selector(&config)?;
        let mrope_selector = device.buffer_from_bytes(&mrope_selector_bytes)?;

        let trunk = Hy4GpuTrunk {
            config,
            moe_activation,
            moe_scoring,
            embed_tokens,
            hc_head,
            final_norm,
            lm_head,
            layers,
        };

        Ok(Self {
            device,
            model_dir: None,
            gguf_mmproj_path: None,
            weight_identity: None,
            trunk,
            residency_plan,
            max_context_tokens,
            max_batch_tokens,
            max_lanes,
            swa_ring_capacity,
            mrope_selector,
            vision_encoder: None,
            engram_rt,
            moe_stream,
            ws,
            resident_weight_bytes,
            disable_async_schedule: options.disable_async_schedule,
        })
    }

    /// Whether asynchronous CPU/GPU/Engram overlap is disabled (`--no-async-schedule`).
    pub const fn disable_async_schedule(&self) -> bool {
        self.disable_async_schedule
    }

    /// Enable or disable asynchronous CPU/GPU/Engram overlap at runtime.
    ///
    /// When `true`, drops any background [`EngramPrefetcher`] threads so Engram
    /// rows are fetched synchronously on demand and skips non-blocking
    /// mid-forward command-buffer splits.
    pub fn set_disable_async_schedule(&mut self, disable: bool) {
        self.disable_async_schedule = disable;
        if let Some(rt) = self.engram_rt.as_mut() {
            rt.set_disable_async_schedule(disable);
        }
    }

    /// Borrow the underlying Metal [`Device`].
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Borrow the validated [`Hy4Config`].
    pub const fn config(&self) -> &Hy4Config {
        &self.trunk.config
    }

    /// Borrow the checkpoint directory path if opened from disk.
    pub fn model_dir(&self) -> Option<&Path> {
        self.model_dir.as_deref()
    }

    /// Borrow the pre-uploaded 3D MRoPE axis selector buffer (`[qk_rope_head_dim / 2]` `u8`).
    pub(crate) const fn mrope_selector(&self) -> &Buffer {
        &self.mrope_selector
    }

    /// Whether the checkpoint declares a `vision_config` block.
    pub const fn has_vision_config(&self) -> bool {
        self.trunk.config.vision.is_some()
    }

    /// Attach a pre-uploaded [`Hy4VisionEncoder`] (e.g. in synthetic GPU tests).
    pub fn with_vision_encoder(mut self, encoder: Hy4VisionEncoder) -> Self {
        self.vision_encoder = Some(encoder);
        self
    }

    /// Resident Metal GPU buffer bytes held by the lazily loaded vision encoder (`0` until loaded).
    pub fn vision_resident_weight_bytes(&self) -> usize {
        self.vision_encoder
            .as_ref()
            .map_or(0, Hy4VisionEncoder::resident_weight_bytes)
    }

    /// Deterministic Cold Tier weight identity (`Some` for GGUF checkpoints or when
    /// `compute_identity` was enabled for SafeTensors).
    pub fn weight_identity(&self) -> Option<&str> {
        self.weight_identity.as_deref()
    }

    /// Lazily load and upload [`Hy4VisionEncoder`] on first visual request without inflating
    /// text-only GPU memory.
    pub fn ensure_vision_encoder(&mut self) -> Result<&Hy4VisionEncoder, Hy4ModelError> {
        if self.vision_encoder.is_none() {
            if let Some(mm_path) = self.gguf_mmproj_path.as_deref() {
                let enc = Hy4VisionEncoder::open_mmproj_gguf(
                    &self.device,
                    mm_path,
                    self.trunk.config.text.hidden_size,
                )?;
                self.vision_encoder = Some(enc);
                return Ok(self.vision_encoder.as_ref().expect("populated above"));
            }
            let vision_cfg = self.trunk.config.vision.clone().ok_or_else(|| {
                VisionError::InvalidWeights("checkpoint does not declare vision_config".to_string())
            })?;
            let dir = self.model_dir.as_deref().ok_or_else(|| {
                VisionError::InvalidWeights(
                    "vision encoder was not attached and model has no directory on disk"
                        .to_string(),
                )
            })?;
            let weights = Hy4Weights::open(dir)?;
            let mapped = weights.map_vision(&vision_cfg)?;
            let enc = Hy4VisionEncoder::upload(&self.device, vision_cfg, &weights, &mapped)?;
            self.vision_encoder = Some(enc);
        }
        Ok(self.vision_encoder.as_ref().expect("populated above"))
    }

    /// Encode one [`PreparedHy4Image`] through the SigLIP2-400M + Perceive vision tower on GPU,
    /// returning `[merged_h * (merged_w + 1), hidden_size]` FP32 embeddings ready for 4-stream
    /// iHC injection.
    pub fn encode_image(&mut self, image: &PreparedHy4Image) -> Result<Buffer, Hy4ModelError> {
        let _ = self.ensure_vision_encoder()?;
        let enc = self.vision_encoder.as_ref().expect("populated above");
        Ok(enc.encode_image(&self.device, image)?)
    }

    /// Encode and concatenate one or more [`PreparedHy4Image`] inputs into a single contiguous
    /// FP32 GPU [`Buffer`] `[sum(visual_token_count), hidden_size]`.
    pub fn encode_images(&mut self, images: &[PreparedHy4Image]) -> Result<Buffer, Hy4ModelError> {
        if images.is_empty() {
            return Err(Hy4ModelError::EmptyInput);
        }
        if images.len() == 1 {
            return self.encode_image(&images[0]);
        }
        let _ = self.ensure_vision_encoder()?;
        let enc = self.vision_encoder.as_ref().expect("populated above");
        let h = self.trunk.config.text.hidden_size;
        let total_rows: usize = images.iter().map(|img| img.grid.visual_token_count()).sum();
        let mut all_bytes = Vec::with_capacity(total_rows * h * size_of::<f32>());
        for img in images {
            let buf = enc.encode_image(&self.device, img)?;
            all_bytes.extend_from_slice(buf.as_bytes());
        }
        Ok(self.device.buffer_from_bytes(&all_bytes)?)
    }

    /// Borrow the planned [`UmaResidencyPlan`].
    pub const fn residency_plan(&self) -> &UmaResidencyPlan {
        &self.residency_plan
    }

    /// Whether routed MoE experts are streamed on demand through `MoeSlotPool`.
    pub const fn is_expert_streamed(&self) -> bool {
        self.moe_stream.is_some()
    }

    /// Streamed MoE hotset geometry `(num_moe_layers, num_experts)`, or `None`
    /// when all routed experts are `FullResident`.
    pub fn expert_hotset_geometry(&self) -> Option<(usize, usize)> {
        let st = self.moe_stream.as_ref()?;
        let num_layers = st.caches.len();
        let num_experts = st.caches.first().map_or(0, MoeLayerCache::num_experts);
        (num_layers > 0 && num_experts > 0).then_some((num_layers, num_experts))
    }

    /// Total routed tokens observed across streamed MoE caches, or `0` when `FullResident`.
    pub fn expert_hotset_routed_tokens(&self) -> u64 {
        let Some(st) = self.moe_stream.as_ref() else {
            return 0;
        };
        st.caches
            .iter()
            .map(MoeLayerCache::routed_tokens)
            .max()
            .unwrap_or(0)
    }

    /// Export a persisted [`ExpertHotsetProfile`] v2 snapshot (with `sorted_mass`)
    /// when streamed and at least `min_tokens` routed tokens have been observed.
    pub fn export_expert_hotset(
        &self,
        weights_digest: &str,
        min_tokens: u64,
    ) -> Option<ExpertHotsetProfile> {
        if !self.is_expert_streamed() || self.expert_hotset_routed_tokens() < min_tokens {
            return None;
        }
        let st = self.moe_stream.as_ref()?;
        let top_ks = vec![self.trunk.config.text.num_experts_per_tok; st.caches.len()];
        Some(ExpertHotsetProfile::from_caches_with_top_k(
            weights_digest,
            &st.caches,
            &top_ks,
        ))
    }

    /// Whether every MoE layer is either eagerly `FullResident` or has completed
    /// verified Identity-Slot in-place `FullResident` promotion.
    pub fn is_fully_promoted_resident(&self) -> bool {
        self.moe_stream
            .as_ref()
            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
    }

    /// Total cold expert bytes read from NVMe/storage by the streaming transport
    /// (`0` when eagerly resident or before any expert miss is faulted).
    pub fn stream_bytes_read(&self) -> u64 {
        self.moe_stream
            .as_ref()
            .map_or(0, |st| st.transport.total_bytes_read())
    }

    #[cfg(test)]
    pub(crate) fn inject_stream_io_fault_after(&mut self, successes_before_fault: usize) {
        if let Some(st) = &mut self.moe_stream {
            st.fault_countdown = Some(successes_before_fault);
        }
    }

    #[cfg(test)]
    pub(crate) fn total_pinned_stream_slots(&self) -> usize {
        self.moe_stream.as_ref().map_or(0, |st| {
            st.caches.iter().map(MoeLayerCache::pinned_slot_count).sum()
        })
    }

    /// Prewarm free `Probation` slots in `MoeSlotPool` from a validated
    /// [`ExpertHotsetProfile`] (v1 or v2), sorting per-layer reads ascending by
    /// safetensors shard/file offset for sequential NVMe I/O.
    ///
    /// Returns the total number of experts successfully loaded across all layers.
    /// Returns `0` immediately when `FullResident`. Rolls back any failing layer's
    /// cache state cleanly so `MoeLayerCache` never references uninitialized GPU slots.
    pub fn prewarm_expert_hotset(&mut self, profile: &ExpertHotsetProfile) -> usize {
        let Self {
            ref device,
            ref mut moe_stream,
            ..
        } = *self;
        let Some(st) = moe_stream.as_mut() else {
            return 0;
        };
        if st.poisoned
            || !(1..=EXPERT_HOTSET_VERSION).contains(&profile.version)
            || profile.num_layers != st.caches.len()
        {
            return 0;
        }
        let done = st.pool.fence().completed_epoch();
        for cache in &mut st.caches {
            cache.advance_completed_epoch(done);
        }

        let prev_stats_enabled = st.stats_enabled;
        st.stats_enabled = false;
        let mut total_prewarmed = 0usize;

        for layer_hotset in &profile.layers {
            let pool_layer_idx = layer_hotset.layer;
            if pool_layer_idx >= st.caches.len() || pool_layer_idx >= st.disk_index.len() {
                continue;
            }
            let num_experts = st.caches[pool_layer_idx].num_experts();
            let slot_count = st.caches[pool_layer_idx].slot_count();
            let free_slots = slot_count.saturating_sub(st.caches[pool_layer_idx].resident_count());
            if free_slots == 0 {
                continue;
            }

            let mut candidates: Vec<u32> = Vec::with_capacity(free_slots);
            for &eid in &layer_hotset.hot_experts {
                if (eid as usize) >= num_experts
                    || st.caches[pool_layer_idx].slot_of(eid).is_some()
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

            let saved_cache = st.caches[pool_layer_idx].clone();
            let mut claimed: Vec<(u32, u32)> = Vec::with_capacity(candidates.len());
            // Seed in reverse rank order so the hottest experts hold the newest
            // Probation timestamps if partial eviction occurs before first hit.
            for &eid in candidates.iter().rev() {
                match st.caches[pool_layer_idx].seed_probation(eid) {
                    Ok(Some(slot)) => claimed.push((eid, slot)),
                    Ok(None) => {
                        if st.caches[pool_layer_idx].resident_count() >= slot_count {
                            break;
                        }
                    }
                    Err(_) => continue,
                }
            }
            if claimed.is_empty() {
                continue;
            }

            {
                let layer_meta = &st.disk_index[pool_layer_idx];
                claimed
                    .sort_by_key(|&(eid, _)| expert_primary_disk_offset(layer_meta, eid as usize));
            }

            let Ok(mut enc) = device.encode_plain() else {
                st.caches[pool_layer_idx] = saved_cache;
                break;
            };
            let mut split_staging_in_flight = false;
            let mut last_interleave_epoch = 0u64;
            let load_res = load_hy4_wave_misses(
                &mut enc,
                st,
                pool_layer_idx,
                &claimed,
                0,
                0,
                &mut split_staging_in_flight,
                &mut last_interleave_epoch,
            );
            let finish_res = enc.finish();
            match (load_res, finish_res) {
                (Ok(()), Ok(())) => {
                    st.try_promote_layer(device, pool_layer_idx);
                    total_prewarmed += claimed.len();
                }
                (Err(err), Ok(())) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "expert-hotset prewarm failed on layer {pool_layer_idx} ({err}); rolling back layer slots"
                    );
                    st.caches[pool_layer_idx] = saved_cache;
                }
                (load_r, Err(gpu_err)) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "expert-hotset prewarm GPU drain failed on layer {pool_layer_idx} (load={load_r:?}, gpu={gpu_err}); rolling back layer slots"
                    );
                    st.caches[pool_layer_idx] = saved_cache;
                    break;
                }
            }
        }

        st.stats_enabled = prev_stats_enabled;
        total_prewarmed
    }

    /// Default per-session maximum context capacity in tokens.
    pub const fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    /// Maximum tokens processed per GPU prefill chunk.
    pub const fn max_batch_tokens(&self) -> usize {
        self.max_batch_tokens
    }

    /// Maximum concurrent decode lanes.
    pub const fn max_lanes(&self) -> usize {
        self.max_lanes
    }

    /// Total GPU-resident weight + MoE slot pool bytes (strictly excluding NVMe Engram tables).
    pub const fn resident_weight_bytes(&self) -> usize {
        self.resident_weight_bytes
    }

    /// Snapshot cumulative host-RAM Engram LRU cache statistics if Engram is active.
    pub fn engram_cache_stats(&self) -> Option<EngramCacheStats> {
        self.engram_rt.as_ref().map(|rt| rt.store.cache_stats())
    }

    /// Allocate a fresh [`Hy4Session`] with the model's default `max_context_tokens`.
    pub fn new_session(&self) -> Result<Hy4Session, Hy4ModelError> {
        self.new_session_with_context(self.max_context_tokens)
    }

    /// Allocate a fresh [`Hy4Session`] with an explicit `max_context_tokens <= self.max_context_tokens`.
    pub fn new_session_with_context(
        &self,
        max_context_tokens: usize,
    ) -> Result<Hy4Session, Hy4ModelError> {
        let capped = max_context_tokens.clamp(16, self.max_context_tokens);
        Hy4Session::allocate(
            &self.device,
            &self.trunk.config,
            capped,
            self.swa_ring_capacity,
        )
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), Hy4ModelError> {
        if tokens.is_empty() {
            return Err(Hy4ModelError::EmptyInput);
        }
        let vocab_size = self.trunk.config.text.vocab_size;
        for &tok in tokens {
            if (tok as usize) >= vocab_size {
                return Err(Hy4ModelError::TokenOutOfVocabulary {
                    token: tok,
                    vocab_size,
                });
            }
        }
        Ok(())
    }

    /// Run prefill or single-lane decode for `tokens`, automatically chunking batches
    /// larger than `self.max_batch_tokens` and updating `session` in place.
    pub fn forward(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        logit_mode: Hy4LogitMode,
    ) -> Result<Vec<f32>, Hy4ModelError> {
        self.forward_with_multimodal(session, tokens, None, logit_mode)
    }

    /// Run multimodal prefill for `tokens` with 4-stream iHC visual embedding injection,
    /// 3D `(t, h, w)` interleaved MRoPE, and Engram vision-token masking.
    pub fn forward_multimodal(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Hy4MultimodalInput<'_>,
        logit_mode: Hy4LogitMode,
    ) -> Result<Vec<f32>, Hy4ModelError> {
        self.forward_with_multimodal(session, tokens, Some(multimodal), logit_mode)
    }

    fn forward_with_multimodal(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Option<Hy4MultimodalInput<'_>>,
        logit_mode: Hy4LogitMode,
    ) -> Result<Vec<f32>, Hy4ModelError> {
        self.validate_tokens(tokens)?;
        let end_pos =
            session
                .pos
                .checked_add(tokens.len())
                .ok_or(Hy4ModelError::ContextExceeded {
                    requested: usize::MAX,
                    limit: session.max_context_tokens,
                })?;
        if end_pos > session.max_context_tokens {
            return Err(Hy4ModelError::ContextExceeded {
                requested: end_pos,
                limit: session.max_context_tokens,
            });
        }

        let vocab_size = self.trunk.config.text.vocab_size;
        let mut all_logits = if logit_mode == Hy4LogitMode::AllTokens {
            Vec::with_capacity(tokens.len() * vocab_size)
        } else {
            Vec::new()
        };

        let chunk_cap = self.max_batch_tokens;
        let total_chunks = tokens.len().div_ceil(chunk_cap);
        for (ci, chunk) in tokens.chunks(chunk_cap).enumerate() {
            let is_last = ci + 1 == total_chunks;
            let chunk_mode = match logit_mode {
                Hy4LogitMode::AllTokens => Some(Hy4LogitMode::AllTokens),
                Hy4LogitMode::LastToken if is_last => Some(Hy4LogitMode::LastToken),
                Hy4LogitMode::LastToken => None,
            };
            let mm_ref = multimodal.as_ref().map(|m| Hy4MultimodalInput {
                mrope: m.mrope,
                visual_embeddings: m.visual_embeddings,
            });
            let chunk_out = self.forward_chunk(
                session,
                chunk,
                mm_ref,
                None,
                chunk_mode,
                |_, _| Ok(()),
                true,
                true,
            )?;
            if logit_mode == Hy4LogitMode::AllTokens {
                all_logits.extend_from_slice(&chunk_out);
            } else if is_last {
                return Ok(chunk_out);
            }
        }
        Ok(all_logits)
    }

    /// Advance `session` through `tokens` without computing final `lm_head` logits
    /// (used for intermediate prefill chunks before checkpoints or final-chunk sampling).
    pub fn forward_prefill_no_logits(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
    ) -> Result<(), Hy4ModelError> {
        self.forward_prefill_no_logits_inner(session, tokens, None)
    }

    /// Advance `session` through multimodal `tokens` without computing final `lm_head` logits.
    pub fn forward_multimodal_prefill_no_logits(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Hy4MultimodalInput<'_>,
    ) -> Result<(), Hy4ModelError> {
        self.forward_prefill_no_logits_inner(session, tokens, Some(multimodal))
    }

    fn forward_prefill_no_logits_inner(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Option<Hy4MultimodalInput<'_>>,
    ) -> Result<(), Hy4ModelError> {
        self.validate_tokens(tokens)?;
        let end_pos =
            session
                .pos
                .checked_add(tokens.len())
                .ok_or(Hy4ModelError::ContextExceeded {
                    requested: usize::MAX,
                    limit: session.max_context_tokens,
                })?;
        if end_pos > session.max_context_tokens {
            return Err(Hy4ModelError::ContextExceeded {
                requested: end_pos,
                limit: session.max_context_tokens,
            });
        }
        let chunk_cap = self.max_batch_tokens;
        for chunk in tokens.chunks(chunk_cap) {
            let mm_ref = multimodal.as_ref().map(|m| Hy4MultimodalInput {
                mrope: m.mrope,
                visual_embeddings: m.visual_embeddings,
            });
            let _ = self.forward_chunk(
                session,
                chunk,
                mm_ref,
                None,
                None,
                |_, _| Ok(()),
                false,
                true,
            )?;
        }
        Ok(())
    }

    /// Run `tokens`, compute last-token logits on GPU, and invoke `epilogue(&encoder, &logits_out)`
    /// inside the same Metal command buffer before `encoder.finish()`, avoiding any host `Vec<f32>`
    /// copy of `[vocab_size]` logits during serving decode and final prefill steps.
    pub fn forward_last_gpu(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    ) -> Result<(), Hy4ModelError> {
        self.forward_last_gpu_inner(session, tokens, None, epilogue)
    }

    /// Multimodal variant of [`Self::forward_last_gpu`], injecting visual embeddings into all
    /// 4 iHC streams and applying 3D `(t, h, w)` interleaved MRoPE.
    pub fn forward_multimodal_last_gpu(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Hy4MultimodalInput<'_>,
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    ) -> Result<(), Hy4ModelError> {
        self.forward_last_gpu_inner(session, tokens, Some(multimodal), epilogue)
    }

    fn forward_last_gpu_inner(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Option<Hy4MultimodalInput<'_>>,
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    ) -> Result<(), Hy4ModelError> {
        self.validate_tokens(tokens)?;
        let end_pos =
            session
                .pos
                .checked_add(tokens.len())
                .ok_or(Hy4ModelError::ContextExceeded {
                    requested: usize::MAX,
                    limit: session.max_context_tokens,
                })?;
        if end_pos > session.max_context_tokens {
            return Err(Hy4ModelError::ContextExceeded {
                requested: end_pos,
                limit: session.max_context_tokens,
            });
        }
        let chunk_cap = self.max_batch_tokens;
        let total_chunks = tokens.len().div_ceil(chunk_cap);
        let mut epilogue_opt = Some(epilogue);
        for (ci, chunk) in tokens.chunks(chunk_cap).enumerate() {
            let is_last = ci + 1 == total_chunks;
            let mm_ref = multimodal.as_ref().map(|m| Hy4MultimodalInput {
                mrope: m.mrope,
                visual_embeddings: m.visual_embeddings,
            });
            if is_last {
                let epi = epilogue_opt.take().expect("last chunk runs once");
                let _ = self.forward_chunk(
                    session,
                    chunk,
                    mm_ref,
                    None,
                    Some(Hy4LogitMode::LastToken),
                    epi,
                    false,
                    true,
                )?;
            } else {
                let _ = self.forward_chunk(
                    session,
                    chunk,
                    mm_ref,
                    None,
                    None,
                    |_, _| Ok(()),
                    false,
                    true,
                )?;
            }
        }
        Ok(())
    }

    /// Run speculative Tree-8 (or linear chain) target verification on `session` without
    /// advancing `session.pos`.
    ///
    /// Computes logits for all `tree_tokens.len()` rows (`[T, vocab_size]` FP32 in `logits_out`)
    /// and invokes `epilogue(&encoder, &logits_out)` inside the same Metal command buffer.
    /// Call [`Self::commit_tree_path`] immediately afterward to compact KV/IndexPool caches and
    /// advance `session` along the winning accepted root-to-node path.
    pub fn forward_tree_verify_gpu(
        &mut self,
        session: &mut Hy4Session,
        tree_tokens: &[u32],
        tree_parents: &[i8],
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    ) -> Result<(), Hy4ModelError> {
        self.validate_tokens(tree_tokens)?;
        let n_nodes = tree_tokens.len();
        if n_nodes > MAX_MLA_TREE_NODES {
            return Err(Hy4ModelError::InvalidState(format!(
                "tree verify node count {n_nodes} exceeds MAX_MLA_TREE_NODES ({MAX_MLA_TREE_NODES})"
            )));
        }
        if tree_parents.len() != n_nodes {
            return Err(Hy4ModelError::InvalidState(format!(
                "tree_parents len ({}) != tree_tokens len ({n_nodes})",
                tree_parents.len()
            )));
        }
        let end_pos = session
            .pos
            .checked_add(n_nodes)
            .ok_or(Hy4ModelError::ContextExceeded {
                requested: usize::MAX,
                limit: session.max_context_tokens,
            })?;
        if end_pos > session.max_context_tokens {
            return Err(Hy4ModelError::ContextExceeded {
                requested: end_pos,
                limit: session.max_context_tokens,
            });
        }

        let tree_spec = MlaTreeSpec::from_parents(tree_parents)?;
        let is_chain = tree_parents
            .iter()
            .enumerate()
            .skip(1)
            .all(|(i, &p)| p == (i - 1) as i8);
        if !is_chain && session.rope_delta != 0 {
            return Err(Hy4ModelError::InvalidState(
                "branched Tree-8 verification is unsupported when multimodal rope_delta != 0; pass a linear chain"
                    .to_string(),
            ));
        }

        let tree_arg = if is_chain {
            None
        } else {
            Some((tree_spec, tree_parents))
        };
        let _ = self.forward_chunk(
            session,
            tree_tokens,
            None,
            tree_arg,
            Some(Hy4LogitMode::AllTokens),
            epilogue,
            false,
            false,
        )?;
        Ok(())
    }

    /// Run speculative tree verification and return all `tree_tokens.len() * vocab_size`
    /// FP32 logits on host. Call [`Self::commit_tree_path`] immediately afterward to
    /// compact KV/IndexPool caches along the accepted path.
    pub fn forward_tree_verify(
        &mut self,
        session: &mut Hy4Session,
        tree_tokens: &[u32],
        tree_parents: &[i8],
    ) -> Result<Vec<f32>, Hy4ModelError> {
        let vocab_size = self.trunk.config.text.vocab_size;
        let n_nodes = tree_tokens.len();
        self.forward_tree_verify_gpu(session, tree_tokens, tree_parents, |_, _| Ok(()))?;
        let byte_len = n_nodes * vocab_size * size_of::<f32>();
        let raw = &self.ws.logits_out.as_bytes()[..byte_len];
        let mut out = vec![0.0f32; n_nodes * vocab_size];
        for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(out)
    }

    /// Commit the accepted root-to-node path `accepted_nodes` (`accepted_nodes[0] == 0`, strictly
    /// increasing) after [`Self::forward_tree_verify_gpu`], compacting SWA/DSA KV & IVG caches
    /// and re-pooling newly completed 4-token DSA groups when `is_branched` is true.
    pub fn commit_tree_path(
        &mut self,
        session: &mut Hy4Session,
        tree_tokens: &[u32],
        accepted_nodes: &[u8],
        is_branched: bool,
    ) -> Result<(), Hy4ModelError> {
        if accepted_nodes.is_empty() || accepted_nodes.len() > MAX_MLA_TREE_NODES {
            return Err(Hy4ModelError::InvalidState(format!(
                "accepted_nodes length {} must be in 1..={MAX_MLA_TREE_NODES}",
                accepted_nodes.len()
            )));
        }
        if accepted_nodes[0] != 0 {
            return Err(Hy4ModelError::InvalidState(format!(
                "accepted_nodes[0] must be 0, got {}",
                accepted_nodes[0]
            )));
        }
        for w in accepted_nodes.windows(2) {
            if w[1] <= w[0] || (w[1] as usize) >= tree_tokens.len() {
                return Err(Hy4ModelError::InvalidState(format!(
                    "accepted_nodes {accepted_nodes:?} must be strictly increasing and < {}",
                    tree_tokens.len()
                )));
            }
        }
        let p0 = session.pos;
        let winning_row = *accepted_nodes.last().expect("non-empty") as usize;
        let h = self.trunk.config.text.hidden_size;

        // Snapshot winning accepted token's target hidden state + DSA key list for DFly2.
        copy_final_hidden_row(
            self.dfly_hidden_source(),
            winning_row,
            h,
            &mut session.last_final_hidden,
        );
        if let Some(cap) = &mut session.dfly_capture {
            cap.commit_staged_row(winning_row);
        }

        if is_branched {
            let enc = self.device.encode()?;
            self.trunk
                .encode_compact_tree_session(&enc, session, p0, accepted_nodes)?;
            enc.finish()?;
        }

        for &node in accepted_nodes {
            let tok = tree_tokens[node as usize];
            if session.rope_delta != 0 {
                let p = session.pos as i32 + session.rope_delta;
                session.mrope_positions.push([p, p, p]);
            }
            session.pos += 1;
            session.token_history.push(tok as i32);
        }
        Ok(())
    }

    /// Execute one batched multi-lane speculative verification step across `lanes`
    /// (`sum_l lanes[l].tokens.len() <= max_batch_tokens`), sharing all trunk projections,
    /// Engram projections, and 512-expert `LatentMoE` GEMVs across concurrent lanes.
    ///
    /// Computes `[total_rows, vocab_size]` FP32 logits into `ws.logits_out` and invokes
    /// `epilogue(&encoder, &logits_out)` inside the same Metal command buffer before `finish()`.
    /// Sessions are NOT advanced until [`Self::commit_multi_lane_tree_paths`] is called.
    pub fn forward_multi_lane_verify_gpu(
        &mut self,
        lanes: &mut [Hy4VerifyLane<'_>],
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    ) -> Result<(), Hy4ModelError> {
        if lanes.is_empty() {
            return Err(Hy4ModelError::EmptyInput);
        }
        if lanes.len() == 1 {
            let lane = &mut lanes[0];
            return self.forward_tree_verify_gpu(lane.session, lane.tokens, lane.parents, epilogue);
        }

        let tc = &self.trunk.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;
        let attn_scale = 1.0f32 / ((tc.qk_nope_head_dim + tc.qk_rope_head_dim) as f32).sqrt();

        let mut total_rows = 0usize;
        let mut flat_tokens = Vec::new();
        let mut lane_specs: Vec<(usize, usize, Option<MlaTreeSpec>)> =
            Vec::with_capacity(lanes.len());

        for lane in lanes.iter() {
            self.validate_tokens(lane.tokens)?;
            let n = lane.tokens.len();
            if n > MAX_MLA_TREE_NODES {
                return Err(Hy4ModelError::InvalidState(format!(
                    "multi-lane verify node count {n} exceeds MAX_MLA_TREE_NODES ({MAX_MLA_TREE_NODES})"
                )));
            }
            if lane.parents.len() != n {
                return Err(Hy4ModelError::InvalidState(format!(
                    "lane parents len ({}) != tokens len ({n})",
                    lane.parents.len()
                )));
            }
            if lane.session.pos + n > lane.session.max_context_tokens {
                return Err(Hy4ModelError::ContextExceeded {
                    requested: lane.session.pos + n,
                    limit: lane.session.max_context_tokens,
                });
            }
            let spec = MlaTreeSpec::from_parents(lane.parents)?;
            let is_chain = lane
                .parents
                .iter()
                .enumerate()
                .skip(1)
                .all(|(i, &p)| p == (i - 1) as i8);
            if !is_chain && lane.session.rope_delta != 0 {
                return Err(Hy4ModelError::InvalidState(
                    "branched multi-lane verify unsupported when rope_delta != 0".to_string(),
                ));
            }
            lane_specs.push((total_rows, n, if is_chain { None } else { Some(spec) }));
            total_rows += n;
            flat_tokens.extend_from_slice(lane.tokens);
        }

        if total_rows > self.max_batch_tokens {
            return Err(Hy4ModelError::InvalidState(format!(
                "multi-lane verify total_rows ({total_rows}) exceeds max_batch_tokens ({})",
                self.max_batch_tokens
            )));
        }

        for lane in lanes.iter_mut() {
            if let Some(cap) = &mut lane.session.dfly_capture {
                cap.clear_staged();
            }
        }

        let engram_batches = if let Some(rt) = &self.engram_rt {
            let tree_inputs: Vec<(&Hy4Session, &[u32], &[i8])> = lanes
                .iter()
                .map(|l| (&*l.session, l.tokens, l.parents))
                .collect();
            Some(rt.prepare_and_prefetch_multi_lane_trees(&tree_inputs)?)
        } else {
            None
        };

        let token_bytes: Vec<u8> = flat_tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.ws.tokens_u32.write_range(0, &token_bytes)?;

        // Prepare per-lane MRoPE coordinates when any lane carries `rope_delta != 0`.
        let any_mrope = lanes.iter().any(|l| l.session.rope_delta != 0);
        let mut lane_mrope_meta: Vec<Option<(usize, usize, usize)>> = vec![None; lanes.len()];
        if any_mrope {
            let mut pos_bytes = Vec::new();
            let mut cursor_rows = 0usize;
            for (li, lane) in lanes.iter().enumerate() {
                if lane.session.rope_delta != 0 {
                    let p0 = lane.session.pos;
                    let n = lane.tokens.len();
                    let pos_base = (p0 / DSA_POOL_RATIO) * DSA_POOL_RATIO;
                    let row_off = p0 - pos_base;
                    let buf_row_start = cursor_rows;
                    for idx in pos_base..(p0 + n) {
                        let coord = if idx < p0 {
                            lane.session
                                .mrope_positions
                                .get(idx)
                                .copied()
                                .unwrap_or([idx as i32, idx as i32, idx as i32])
                        } else {
                            let p = idx as i32 + lane.session.rope_delta;
                            [p, p, p]
                        };
                        pos_bytes.extend_from_slice(&coord[0].to_le_bytes());
                        pos_bytes.extend_from_slice(&coord[1].to_le_bytes());
                        pos_bytes.extend_from_slice(&coord[2].to_le_bytes());
                        cursor_rows += 1;
                    }
                    lane_mrope_meta[li] = Some((buf_row_start, pos_base, row_off));
                }
            }
            if !pos_bytes.is_empty() {
                self.ws.mrope_positions.write_range(0, &pos_bytes)?;
            }
        }

        let mut enc = if self
            .moe_stream
            .as_ref()
            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
        {
            self.device.encode()?
        } else {
            self.device.encode_plain()?
        };
        let encode_res: Result<(), Hy4ModelError> = (|| {
            self.trunk.embed_tokens.encode(
                &enc,
                total_rows,
                &self.ws.tokens_u32,
                &self.ws.embed_out,
            )?;
            if tc.enable_ihc {
                encode_ihc_expand_4stream(
                    &enc,
                    total_rows,
                    h,
                    &self.ws.embed_out,
                    &self.ws.x_4stream,
                )?;
            } else {
                encode_copy_f32(&enc, &self.ws.embed_out, &self.ws.x_4stream, total_rows * h)?;
            }

            let ihc_shape = IhcShape::new(total_rows, h, rms_eps, tc.hc_eps, tc.hc_magnitude)?;

            for l in 0..self.trunk.layers.len() {
                if let Some(eng_mod_idx) =
                    self.trunk.layers[l].engram.as_ref().map(|e| e.module_idx)
                {
                    if !self.disable_async_schedule
                        && total_rows <= MAX_MOE_INDIRECT_GEMV_TOKENS
                        && self
                            .moe_stream
                            .as_ref()
                            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
                        && l > 0
                        && eng_mod_idx <= 1
                    {
                        enc.flush_nonblocking()?;
                    }
                    let rt = self.engram_rt.as_mut().ok_or_else(|| {
                        Hy4ModelError::InvalidState("missing Engram runtime".to_string())
                    })?;
                    self.trunk.encode_engram_step(
                        &enc,
                        &mut self.ws,
                        rt,
                        l,
                        eng_mod_idx,
                        total_rows,
                        engram_batches
                            .as_ref()
                            .and_then(|b| b.get(eng_mod_idx))
                            .ok_or_else(|| {
                                Hy4ModelError::InvalidState(
                                    "missing multi-lane verify Engram batch".to_string(),
                                )
                            })?,
                    )?;
                }

                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, true, total_rows, ihc_shape)?;
                self.trunk.encode_attention_multi_lane_verify(
                    &enc,
                    &self.ws,
                    &self.mrope_selector,
                    lanes,
                    &lane_specs,
                    &lane_mrope_meta,
                    l,
                    total_rows,
                    attn_scale,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, true, total_rows)?;

                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, false, total_rows, ihc_shape)?;
                self.trunk.encode_mlp_sublayer(
                    &self.device,
                    &mut enc,
                    &self.ws,
                    &mut self.moe_stream,
                    l,
                    total_rows,
                    StepPhase::DecodeOrVerify,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, false, total_rows)?;
            }

            if let Some(st) = &mut self.moe_stream {
                st.drain_pending_prefetch()?;
            }

            self.trunk
                .encode_final_head(&enc, &self.ws, total_rows, 0)?;
            epilogue(&enc, &self.ws.logits_out)?;
            Ok(())
        })();
        if let Err(err) = encode_res {
            cleanup_hy4_stream_on_error(enc, &mut self.moe_stream);
            return Err(err);
        }
        finish_hy4_stream_encoder(enc, &mut self.moe_stream, total_rows)?;
        Ok(())
    }

    /// Commit accepted paths across all lanes after [`Self::forward_multi_lane_verify_gpu`].
    pub fn commit_multi_lane_tree_paths(
        &mut self,
        commits: &mut [Hy4VerifyCommit<'_>],
    ) -> Result<(), Hy4ModelError> {
        let h = self.trunk.config.text.hidden_size;
        let mut any_branched = false;

        for c in commits.iter() {
            if c.accepted_nodes.is_empty() || c.accepted_nodes.len() > MAX_MLA_TREE_NODES {
                return Err(Hy4ModelError::InvalidState(format!(
                    "accepted_nodes length {} must be in 1..={MAX_MLA_TREE_NODES}",
                    c.accepted_nodes.len()
                )));
            }
            if c.accepted_nodes[0] != 0 {
                return Err(Hy4ModelError::InvalidState(format!(
                    "accepted_nodes[0] must be 0, got {}",
                    c.accepted_nodes[0]
                )));
            }
            for w in c.accepted_nodes.windows(2) {
                if w[1] <= w[0] || (w[1] as usize) >= c.tree_tokens.len() {
                    return Err(Hy4ModelError::InvalidState(format!(
                        "accepted_nodes {:?} invalid for tree len {}",
                        c.accepted_nodes,
                        c.tree_tokens.len()
                    )));
                }
            }
            if c.is_branched {
                any_branched = true;
            }
        }

        if any_branched {
            let enc = self.device.encode()?;
            for c in commits.iter() {
                if c.is_branched {
                    self.trunk.encode_compact_tree_session(
                        &enc,
                        c.session,
                        c.session.pos,
                        c.accepted_nodes,
                    )?;
                }
            }
            enc.finish()?;
        }

        for c in commits.iter_mut() {
            let winning_local = *c.accepted_nodes.last().expect("non-empty") as usize;
            copy_final_hidden_row(
                self.dfly_hidden_source(),
                c.row_offset + winning_local,
                h,
                &mut c.session.last_final_hidden,
            );
            if let Some(cap) = &mut c.session.dfly_capture {
                cap.commit_staged_row(winning_local);
            }
            for &node in c.accepted_nodes {
                let tok = c.tree_tokens[node as usize];
                if c.session.rope_delta != 0 {
                    let p = c.session.pos as i32 + c.session.rope_delta;
                    c.session.mrope_positions.push([p, p, p]);
                }
                c.session.pos += 1;
                c.session.token_history.push(tok as i32);
            }
        }
        Ok(())
    }

    fn dfly_hidden_source(&self) -> &Buffer {
        &self.ws.final_norm_out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        multimodal: Option<Hy4MultimodalInput<'_>>,
        tree: Option<(MlaTreeSpec, &[i8])>,
        logit_mode: Option<Hy4LogitMode>,
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
        read_logits_to_host: bool,
        commit_session: bool,
    ) -> Result<Vec<f32>, Hy4ModelError> {
        let batch = tokens.len();
        let p0 = session.pos;
        let tc = &self.trunk.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;
        let attn_scale = 1.0f32 / ((tc.qk_nope_head_dim + tc.qk_rope_head_dim) as f32).sqrt();

        if let Some(cap) = &mut session.dfly_capture {
            cap.clear_staged();
        }

        // Prepare token sequence `[committed..., chunk...]` and async-prefetch all 4 Engram tables
        // BEFORE encoding Layer 0 so NVMe `pread` overlaps with Layer 0 GPU compute!
        let mut full_history = Vec::new();
        let engram_batches = if let Some((_, tree_parents)) = tree {
            match &self.engram_rt {
                Some(rt) => Some(rt.prepare_and_prefetch_tree(
                    &session.token_history,
                    p0,
                    tokens,
                    tree_parents,
                )?),
                None => None,
            }
        } else {
            full_history = session.token_history.clone();
            full_history.extend(tokens.iter().map(|&t| t as i32));
            match &self.engram_rt {
                Some(rt) => {
                    Some(rt.prepare_and_prefetch_contiguous(&full_history, p0, p0 + batch)?)
                }
                None => None,
            }
        };

        // Prepare 3D MRoPE positions when multimodal prefill is active OR session carries `rope_delta != 0`.
        let use_mrope = tree.is_none() && (multimodal.is_some() || session.rope_delta != 0);
        let mut chunk_mrope_coords = Vec::new();
        let mrope_ctx = if use_mrope {
            let pos_base_token = (p0 / DSA_POOL_RATIO) * DSA_POOL_RATIO;
            let pos_row_offset = p0 - pos_base_token;
            let total_pos_rows = (p0 + batch) - pos_base_token;
            let mut pos_bytes = Vec::with_capacity(total_pos_rows * 12);
            chunk_mrope_coords.reserve(batch);
            for idx in pos_base_token..(p0 + batch) {
                let coord = if idx < p0 {
                    session
                        .mrope_positions
                        .get(idx)
                        .copied()
                        .unwrap_or([idx as i32, idx as i32, idx as i32])
                } else if let Some(mm) = &multimodal {
                    mm.mrope.position_at(idx)
                } else {
                    let p = idx as i32 + session.rope_delta;
                    [p, p, p]
                };
                if idx >= p0 {
                    chunk_mrope_coords.push(coord);
                }
                pos_bytes.extend_from_slice(&coord[0].to_le_bytes());
                pos_bytes.extend_from_slice(&coord[1].to_le_bytes());
                pos_bytes.extend_from_slice(&coord[2].to_le_bytes());
            }
            self.ws.mrope_positions.write_range(0, &pos_bytes)?;
            Some((pos_base_token, pos_row_offset))
        } else {
            None
        };

        self.ws.tokens_u32.write_range(
            0,
            &tokens
                .iter()
                .flat_map(|&t| t.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;

        let mut enc = if self
            .moe_stream
            .as_ref()
            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
        {
            self.device.encode()?
        } else {
            self.device.encode_plain()?
        };
        let encode_res: Result<Option<usize>, Hy4ModelError> = (|| {
            self.trunk
                .embed_tokens
                .encode(&enc, batch, &self.ws.tokens_u32, &self.ws.embed_out)?;

            // Overwrite image-body token embeddings in `embed_out` BEFORE 4-stream iHC expansion
            // so all 4 iHC streams receive the exact `[oh * (ow + 1), hidden_size]` visual vectors.
            if let Some(mm) = &multimodal {
                let chunk_start = p0;
                let chunk_end = p0 + batch;
                for span in &mm.mrope.spans {
                    let span_end = span.start + span.len;
                    let ov_start = span.start.max(chunk_start);
                    let ov_end = span_end.min(chunk_end);
                    if ov_start < ov_end {
                        let count_rows = ov_end - ov_start;
                        let src_row = span.visual_row_offset + (ov_start - span.start);
                        let dst_row = ov_start - chunk_start;
                        encode_gdn_copy_f32_offsets(
                            &enc,
                            mm.visual_embeddings,
                            src_row * h * size_of::<f32>(),
                            &self.ws.embed_out,
                            dst_row * h * size_of::<f32>(),
                            count_rows * h,
                        )?;
                    }
                }
            }

            if tc.enable_ihc {
                encode_ihc_expand_4stream(&enc, batch, h, &self.ws.embed_out, &self.ws.x_4stream)?;
            } else {
                encode_copy_f32(&enc, &self.ws.embed_out, &self.ws.x_4stream, batch * h)?;
            }

            let ihc_shape = IhcShape::new(batch, h, rms_eps, tc.hc_eps, tc.hc_magnitude)?;
            let tree_spec = tree.map(|(spec, _)| spec);
            let capture_last_only = commit_session;

            for l in 0..self.trunk.layers.len() {
                // 1. Optional Engram at layer start (`layers.{1, 11, 21, 31}`):
                if let Some(eng_mod_idx) =
                    self.trunk.layers[l].engram.as_ref().map(|e| e.module_idx)
                {
                    if !self.disable_async_schedule
                        && batch <= MAX_MOE_INDIRECT_GEMV_TOKENS
                        && self
                            .moe_stream
                            .as_ref()
                            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
                        && l > 0
                        && eng_mod_idx <= 1
                    {
                        enc.flush_nonblocking()?;
                    }
                    let rt = self.engram_rt.as_mut().ok_or_else(|| {
                        Hy4ModelError::InvalidState("missing Engram runtime".to_string())
                    })?;
                    self.trunk.encode_engram_step(
                        &enc,
                        &mut self.ws,
                        rt,
                        l,
                        eng_mod_idx,
                        batch,
                        engram_batches
                            .as_ref()
                            .and_then(|b| b.get(eng_mod_idx))
                            .ok_or_else(|| {
                                Hy4ModelError::InvalidState(
                                    "missing prepared Engram batch".to_string(),
                                )
                            })?,
                    )?;
                }

                // 2. Attention sublayer:
                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, true, batch, ihc_shape)?;
                let mrope_arg =
                    mrope_ctx.map(|(pos_base_token, pos_row_offset)| MropeAttentionContext {
                        positions: &self.ws.mrope_positions,
                        selector: &self.mrope_selector,
                        pos_base_token,
                        pos_row_offset,
                    });
                self.trunk.encode_attention_contiguous(
                    &enc,
                    &self.ws,
                    session,
                    l,
                    p0,
                    batch,
                    attn_scale,
                    mrope_arg,
                    tree_spec,
                    capture_last_only,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, true, batch)?;

                // 3. Dense MLP / 512-Expert LatentMoE sublayer:
                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, false, batch, ihc_shape)?;
                let step_phase = if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                    StepPhase::DecodeOrVerify
                } else if logit_mode.is_some() {
                    StepPhase::FinalPrefillChunk
                } else {
                    StepPhase::IntermediatePrefillScan
                };
                self.trunk.encode_mlp_sublayer(
                    &self.device,
                    &mut enc,
                    &self.ws,
                    &mut self.moe_stream,
                    l,
                    batch,
                    step_phase,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, false, batch)?;
            }

            if let Some(st) = &mut self.moe_stream {
                st.drain_pending_prefetch()?;
            }

            if let Some(mode) = logit_mode {
                let (head_rows, row_offset) = match mode {
                    Hy4LogitMode::LastToken => (1usize, batch - 1),
                    Hy4LogitMode::AllTokens => (batch, 0usize),
                };
                self.trunk
                    .encode_final_head(&enc, &self.ws, head_rows, row_offset)?;
                epilogue(&enc, &self.ws.logits_out)?;
                Ok(Some(head_rows))
            } else {
                Ok(None)
            }
        })();
        let head_rows_opt = match encode_res {
            Ok(hr) => hr,
            Err(err) => {
                cleanup_hy4_stream_on_error(enc, &mut self.moe_stream);
                return Err(err);
            }
        };
        finish_hy4_stream_encoder(enc, &mut self.moe_stream, batch)?;

        let (logits, captured_hidden_row) = if let Some(head_rows) = head_rows_opt {
            let out = if read_logits_to_host {
                let raw = &self.ws.logits_out.as_bytes()[..head_rows * tc.vocab_size * 4];
                let mut out = Vec::with_capacity(head_rows * tc.vocab_size);
                for c in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*c));
                }
                out
            } else {
                Vec::new()
            };
            (out, Some(head_rows - 1))
        } else {
            (Vec::new(), None)
        };

        if commit_session {
            if let Some(hidden_row) = captured_hidden_row {
                if session.dfly_capture.is_some() {
                    copy_final_hidden_row(
                        self.dfly_hidden_source(),
                        hidden_row,
                        h,
                        &mut session.last_final_hidden,
                    );
                }
            }
            if let Some(cap) = &mut session.dfly_capture {
                if cap.staged_rows > 0 {
                    cap.commit_staged_row(0);
                }
            }
            if let Some(mm) = &multimodal {
                session.rope_delta = mm.mrope.rope_delta;
            }
            if use_mrope {
                if session.mrope_positions.len() < p0 {
                    for idx in session.mrope_positions.len()..p0 {
                        let p = idx as i32;
                        session.mrope_positions.push([p, p, p]);
                    }
                }
                session
                    .mrope_positions
                    .extend_from_slice(&chunk_mrope_coords);
            }
            session.pos = p0 + batch;
            session.token_history = full_history;
        }
        Ok(logits)
    }

    /// Execute one batched decode step (`1` token per active lane, `1..=self.max_lanes` lanes),
    /// sharing all trunk projections, Engram projections, and 512-expert `LatentMoE` GEMVs across
    /// concurrent requests. Returns `[lanes.len() * vocab_size]` FP32 logits.
    pub fn forward_decode_lanes(
        &mut self,
        lanes: &mut [(&mut Hy4Session, u32)],
    ) -> Result<Vec<f32>, Hy4ModelError> {
        self.forward_decode_lanes_inner(lanes, |_, _| Ok(()), true)
    }

    /// Execute one batched decode step across `lanes` and encode `epilogue(&encoder, &logits_out)`
    /// (`[lanes.len(), vocab_size]` FP32) inside the same Metal command buffer before `finish()`,
    /// avoiding host `Vec<f32>` copies when GPU [`Sampler`](metal) draws tokens directly.
    pub fn forward_decode_lanes_gpu(
        &mut self,
        lanes: &mut [(&mut Hy4Session, u32)],
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    ) -> Result<(), Hy4ModelError> {
        let _ = self.forward_decode_lanes_inner(lanes, epilogue, false)?;
        Ok(())
    }

    fn forward_decode_lanes_inner(
        &mut self,
        lanes: &mut [(&mut Hy4Session, u32)],
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
        read_logits_to_host: bool,
    ) -> Result<Vec<f32>, Hy4ModelError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 {
            return Err(Hy4ModelError::EmptyInput);
        }
        let lane_limit = self.max_lanes.min(MAX_MOE_INDIRECT_GEMV_TOKENS);
        if num_lanes > lane_limit {
            return Err(Hy4ModelError::TooManyLanes {
                requested: num_lanes,
                limit: lane_limit,
            });
        }
        let vocab_size = self.trunk.config.text.vocab_size;
        for (sess, tok) in lanes.iter() {
            if (*tok as usize) >= vocab_size {
                return Err(Hy4ModelError::TokenOutOfVocabulary {
                    token: *tok,
                    vocab_size,
                });
            }
            if sess.pos + 1 > sess.max_context_tokens {
                return Err(Hy4ModelError::ContextExceeded {
                    requested: sess.pos + 1,
                    limit: sess.max_context_tokens,
                });
            }
        }
        if num_lanes == 1 {
            let (ref mut sess, tok) = lanes[0];
            if read_logits_to_host {
                return self.forward(sess, &[tok], Hy4LogitMode::LastToken);
            }
            self.forward_last_gpu(sess, &[tok], epilogue)?;
            return Ok(Vec::new());
        }

        let tc = &self.trunk.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;
        let attn_scale = 1.0f32 / ((tc.qk_nope_head_dim + tc.qk_rope_head_dim) as f32).sqrt();

        for (sess, _) in lanes.iter_mut() {
            if let Some(cap) = &mut sess.dfly_capture {
                cap.clear_staged();
            }
        }

        let engram_batches = if let Some(rt) = &self.engram_rt {
            let mut trigrams = Vec::with_capacity(num_lanes);
            for (sess, tok) in lanes.iter() {
                let hist = &sess.token_history;
                let prev2 = if hist.len() >= 2 {
                    hist[hist.len() - 2]
                } else {
                    -1
                };
                let prev1 = if !hist.is_empty() {
                    hist[hist.len() - 1]
                } else {
                    -1
                };
                trigrams.push([prev2, prev1, *tok as i32]);
            }
            Some(rt.prepare_and_prefetch_lanes(&trigrams)?)
        } else {
            None
        };

        let any_mrope = lanes.iter().any(|(s, _)| s.rope_delta != 0);
        let mut lane_mrope_meta: Vec<Option<(usize, usize, usize)>> = vec![None; num_lanes];
        if any_mrope {
            let mut pos_bytes = Vec::new();
            let mut cursor_rows = 0usize;
            for (li, (sess, _)) in lanes.iter().enumerate() {
                if sess.rope_delta != 0 {
                    let p0 = sess.pos;
                    let pos_base = (p0 / DSA_POOL_RATIO) * DSA_POOL_RATIO;
                    let row_off = p0 - pos_base;
                    let buf_row_start = cursor_rows;
                    for idx in pos_base..=p0 {
                        let coord = if idx < p0 {
                            sess.mrope_positions
                                .get(idx)
                                .copied()
                                .unwrap_or([idx as i32, idx as i32, idx as i32])
                        } else {
                            let p = idx as i32 + sess.rope_delta;
                            [p, p, p]
                        };
                        pos_bytes.extend_from_slice(&coord[0].to_le_bytes());
                        pos_bytes.extend_from_slice(&coord[1].to_le_bytes());
                        pos_bytes.extend_from_slice(&coord[2].to_le_bytes());
                        cursor_rows += 1;
                    }
                    lane_mrope_meta[li] = Some((buf_row_start, pos_base, row_off));
                }
            }
            if !pos_bytes.is_empty() {
                self.ws.mrope_positions.write_range(0, &pos_bytes)?;
            }
        }

        let token_bytes: Vec<u8> = lanes
            .iter()
            .flat_map(|(_, tok)| tok.to_le_bytes())
            .collect();
        self.ws.tokens_u32.write_range(0, &token_bytes)?;

        let mut enc = if self
            .moe_stream
            .as_ref()
            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
        {
            self.device.encode()?
        } else {
            self.device.encode_plain()?
        };
        let encode_res: Result<(), Hy4ModelError> = (|| {
            self.trunk.embed_tokens.encode(
                &enc,
                num_lanes,
                &self.ws.tokens_u32,
                &self.ws.embed_out,
            )?;
            if tc.enable_ihc {
                encode_ihc_expand_4stream(
                    &enc,
                    num_lanes,
                    h,
                    &self.ws.embed_out,
                    &self.ws.x_4stream,
                )?;
            } else {
                encode_copy_f32(&enc, &self.ws.embed_out, &self.ws.x_4stream, num_lanes * h)?;
            }

            let ihc_shape = IhcShape::new(num_lanes, h, rms_eps, tc.hc_eps, tc.hc_magnitude)?;

            for l in 0..self.trunk.layers.len() {
                if let Some(eng_mod_idx) =
                    self.trunk.layers[l].engram.as_ref().map(|e| e.module_idx)
                {
                    if !self.disable_async_schedule
                        && num_lanes <= MAX_MOE_INDIRECT_GEMV_TOKENS
                        && self
                            .moe_stream
                            .as_ref()
                            .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
                        && l > 0
                        && eng_mod_idx <= 1
                    {
                        enc.flush_nonblocking()?;
                    }
                    let rt = self.engram_rt.as_mut().ok_or_else(|| {
                        Hy4ModelError::InvalidState("missing Engram runtime".to_string())
                    })?;
                    self.trunk.encode_engram_step(
                        &enc,
                        &mut self.ws,
                        rt,
                        l,
                        eng_mod_idx,
                        num_lanes,
                        engram_batches
                            .as_ref()
                            .and_then(|b| b.get(eng_mod_idx))
                            .ok_or_else(|| {
                                Hy4ModelError::InvalidState("missing lane Engram batch".to_string())
                            })?,
                    )?;
                }

                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, true, num_lanes, ihc_shape)?;
                self.trunk.encode_attention_multi_lane(
                    &enc,
                    &self.ws,
                    &self.mrope_selector,
                    lanes,
                    &lane_mrope_meta,
                    l,
                    attn_scale,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, true, num_lanes)?;

                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, false, num_lanes, ihc_shape)?;
                self.trunk.encode_mlp_sublayer(
                    &self.device,
                    &mut enc,
                    &self.ws,
                    &mut self.moe_stream,
                    l,
                    num_lanes,
                    StepPhase::DecodeOrVerify,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, false, num_lanes)?;
            }

            if let Some(st) = &mut self.moe_stream {
                st.drain_pending_prefetch()?;
            }

            self.trunk.encode_final_head(&enc, &self.ws, num_lanes, 0)?;
            epilogue(&enc, &self.ws.logits_out)?;
            Ok(())
        })();
        if let Err(err) = encode_res {
            cleanup_hy4_stream_on_error(enc, &mut self.moe_stream);
            return Err(err);
        }
        finish_hy4_stream_encoder(enc, &mut self.moe_stream, num_lanes)?;

        for (b, (sess, tok)) in lanes.iter_mut().enumerate() {
            if sess.dfly_capture.is_some() {
                copy_final_hidden_row(self.dfly_hidden_source(), b, h, &mut sess.last_final_hidden);
            }
            if let Some(cap) = &mut sess.dfly_capture {
                if cap.staged_rows > 0 {
                    cap.commit_staged_row(0);
                }
            }
            if sess.rope_delta != 0 {
                let p = sess.pos as i32 + sess.rope_delta;
                sess.mrope_positions.push([p, p, p]);
            }
            sess.pos += 1;
            sess.token_history.push(*tok as i32);
        }

        if read_logits_to_host {
            let raw = &self.ws.logits_out.as_bytes()[..num_lanes * vocab_size * 4];
            let mut out = Vec::with_capacity(num_lanes * vocab_size);
            for c in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*c));
            }
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    }

    /// Run `tokens` (`<= max_batch_tokens`) with per-layer synchronization to capture exact
    /// intermediate hidden states and router top-k decisions for parity verification.
    pub fn forward_inspect(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
    ) -> Result<Hy4ForwardInspection, Hy4ModelError> {
        self.validate_tokens(tokens)?;
        let batch = tokens.len();
        if batch > self.max_batch_tokens {
            return Err(Hy4ModelError::InvalidState(format!(
                "forward_inspect batch ({batch}) exceeds max_batch_tokens ({})",
                self.max_batch_tokens
            )));
        }
        let end_pos = session.pos + batch;
        if end_pos > session.max_context_tokens {
            return Err(Hy4ModelError::ContextExceeded {
                requested: end_pos,
                limit: session.max_context_tokens,
            });
        }
        if session.rope_delta != 0 {
            return Err(Hy4ModelError::InvalidState(format!(
                "forward_inspect does not support multimodal MRoPE sessions (rope_delta={})",
                session.rope_delta
            )));
        }

        let p0 = session.pos;
        let tc = &self.trunk.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;
        let attn_scale = 1.0f32 / ((tc.qk_nope_head_dim + tc.qk_rope_head_dim) as f32).sqrt();
        let state_floats = if tc.enable_ihc {
            batch * IHC_NUM_STREAMS * h
        } else {
            batch * h
        };

        let mut full_history = session.token_history.clone();
        full_history.extend(tokens.iter().map(|&t| t as i32));
        let engram_batches = match &self.engram_rt {
            Some(rt) => Some(rt.prepare_and_prefetch_contiguous(&full_history, p0, p0 + batch)?),
            None => None,
        };

        self.ws.tokens_u32.write_range(
            0,
            &tokens
                .iter()
                .flat_map(|&t| t.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;

        {
            let enc = self.device.encode()?;
            self.trunk
                .embed_tokens
                .encode(&enc, batch, &self.ws.tokens_u32, &self.ws.embed_out)?;
            if tc.enable_ihc {
                encode_ihc_expand_4stream(&enc, batch, h, &self.ws.embed_out, &self.ws.x_4stream)?;
            } else {
                encode_copy_f32(&enc, &self.ws.embed_out, &self.ws.x_4stream, batch * h)?;
            }
            enc.finish()?;
        }

        let read_f32_prefix = |buf: &Buffer, count: usize| -> Vec<f32> {
            buf.as_bytes()[..count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        let ihc_shape = IhcShape::new(batch, h, rms_eps, tc.hc_eps, tc.hc_magnitude)?;
        let mut traces = Vec::with_capacity(self.trunk.layers.len());

        for l in 0..self.trunk.layers.len() {
            let post_engram_4stream = if let Some(eng_mod_idx) =
                self.trunk.layers[l].engram.as_ref().map(|e| e.module_idx)
            {
                let enc = self.device.encode()?;
                let rt = self.engram_rt.as_mut().ok_or_else(|| {
                    Hy4ModelError::InvalidState("missing Engram runtime".to_string())
                })?;
                self.trunk.encode_engram_step(
                    &enc,
                    &mut self.ws,
                    rt,
                    l,
                    eng_mod_idx,
                    batch,
                    engram_batches
                        .as_ref()
                        .and_then(|b| b.get(eng_mod_idx))
                        .unwrap(),
                )?;
                enc.finish()?;
                Some(read_f32_prefix(&self.ws.x_4stream, state_floats))
            } else {
                None
            };

            {
                let enc = self.device.encode()?;
                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, true, batch, ihc_shape)?;
                self.trunk.encode_attention_contiguous(
                    &enc, &self.ws, session, l, p0, batch, attn_scale, None, None, false,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, true, batch)?;
                enc.finish()?;
            }
            let post_attn_state = read_f32_prefix(&self.ws.x_4stream, state_floats);

            let is_moe = matches!(self.trunk.layers[l].mlp, GpuMlp::LatentMoe(_));
            {
                let mut enc = if self
                    .moe_stream
                    .as_ref()
                    .is_none_or(Hy4MoeStreamState::is_fully_promoted_resident)
                {
                    self.device.encode()?
                } else {
                    self.device.encode_plain()?
                };
                let encode_res: Result<(), Hy4ModelError> = (|| {
                    self.trunk
                        .encode_pre_branch(&enc, &self.ws, l, false, batch, ihc_shape)?;
                    let step_phase = if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                        StepPhase::DecodeOrVerify
                    } else {
                        StepPhase::FinalPrefillChunk
                    };
                    self.trunk.encode_mlp_sublayer(
                        &self.device,
                        &mut enc,
                        &self.ws,
                        &mut self.moe_stream,
                        l,
                        batch,
                        step_phase,
                    )?;
                    self.trunk
                        .encode_post_branch(&enc, &self.ws, l, false, batch)?;
                    if let Some(st) = &mut self.moe_stream {
                        st.drain_pending_prefetch()?;
                    }
                    Ok(())
                })();
                if let Err(err) = encode_res {
                    cleanup_hy4_stream_on_error(enc, &mut self.moe_stream);
                    return Err(err);
                }
                finish_hy4_stream_encoder(enc, &mut self.moe_stream, batch)?;
            }
            let post_mlp_state = read_f32_prefix(&self.ws.x_4stream, state_floats);
            let (router_topk_ids, router_topk_weights) = if is_moe {
                let assign = batch * tc.num_experts_per_tok;
                let use_stream_scratch = match (&self.trunk.layers[l].mlp, &self.moe_stream) {
                    (GpuMlp::LatentMoe(moe), Some(st)) => match moe.experts {
                        GpuExpertsBackend::Streamed { pool_layer_idx }
                        | GpuExpertsBackend::GgmlStreamed { pool_layer_idx, .. } => {
                            !st.promoted_resident[pool_layer_idx] && st.topk_scratch.len() >= assign
                        }
                        GpuExpertsBackend::Resident { .. }
                        | GpuExpertsBackend::GgmlResident { .. } => false,
                    },
                    _ => false,
                };
                let ids: Vec<u32> = if use_stream_scratch {
                    self.moe_stream.as_ref().unwrap().topk_scratch[..assign].to_vec()
                } else {
                    self.ws.moe_ws.topk_ids.as_bytes()[..assign * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| u32::from_le_bytes(*c))
                        .collect()
                };
                let wts = read_f32_prefix(&self.ws.moe_ws.topk_weights, assign);
                (Some(ids), Some(wts))
            } else {
                (None, None)
            };

            traces.push(Hy4LayerTrace {
                layer_idx: l,
                post_engram_4stream,
                post_attn_state,
                post_mlp_state,
                router_topk_ids,
                router_topk_weights,
            });
        }

        {
            let enc = self.device.encode()?;
            self.trunk.encode_final_head(&enc, &self.ws, batch, 0)?;
            enc.finish()?;
        }
        let final_hidden = read_f32_prefix(&self.ws.final_norm_out, batch * h);
        let all_logits = read_f32_prefix(&self.ws.logits_out, batch * tc.vocab_size);
        let last_logits = all_logits[(batch - 1) * tc.vocab_size..].to_vec();

        session.pos = p0 + batch;
        session.token_history = full_history;

        Ok(Hy4ForwardInspection {
            layers: traces,
            final_hidden,
            last_logits,
        })
    }
}

/// Borrowed 3D `(t, h, w)` MRoPE inputs for one contiguous or per-lane attention step.
#[derive(Clone, Copy)]
struct MropeAttentionContext<'a> {
    positions: &'a Buffer,
    selector: &'a Buffer,
    pos_base_token: usize,
    pos_row_offset: usize,
}

fn copy_final_hidden_row(buf: &Buffer, row: usize, hidden_size: usize, dst: &mut Vec<f32>) {
    let start = row * hidden_size * size_of::<f32>();
    let end = start + hidden_size * size_of::<f32>();
    let raw = &buf.as_bytes()[start..end];
    dst.clear();
    dst.reserve(hidden_size);
    for c in raw.as_chunks::<4>().0 {
        dst.push(f32::from_le_bytes(*c));
    }
}

impl Hy4GpuTrunk {
    #[allow(clippy::too_many_arguments)]
    fn encode_engram_step(
        &self,
        enc: &Encoder<'_>,
        ws: &mut Hy4ForwardWorkspace,
        rt: &mut Hy4EngramRuntime,
        layer_idx: usize,
        eng_mod_idx: usize,
        batch: usize,
        prepared: &PreparedEngramModuleBatch,
    ) -> Result<(), Hy4ModelError> {
        let eng = self.layers[layer_idx]
            .engram
            .as_ref()
            .expect("checked Engram layer");
        let row_bytes = rt.store.layer_row_bytes(prepared.resolved_layer_idx)?;
        let needed_bytes = prepared.row_ids.len() * row_bytes;
        if rt.raw_bf16_scratch.len() < needed_bytes {
            rt.raw_bf16_scratch.resize(needed_bytes, 0);
        }
        if let Some(ticket) = &prepared.prefetch_ticket {
            ticket.scatter_into(&prepared.row_ids, &mut rt.raw_bf16_scratch[..needed_bytes])?;
        } else {
            rt.store.fetch_rows_into(
                prepared.resolved_layer_idx,
                &prepared.row_ids,
                &mut rt.raw_bf16_scratch[..needed_bytes],
            )?;
        }

        ws.engram_raw_slots[eng_mod_idx].write_range(0, &rt.raw_bf16_scratch[..needed_bytes])?;
        ws.engram_valid_slots[eng_mod_idx].write_range(0, &prepared.valid_u8)?;

        let norm_shape = NgramNormShape::new(batch, eng.num_heads, eng.head_dim, ENGRAM_EPS)?;
        encode_ngram_per_head_norm(
            enc,
            norm_shape,
            NgramRowDtype::Bf16,
            &ws.engram_raw_slots[eng_mod_idx],
            &eng.lookup_per_head_norms,
            &ws.engram_valid_slots[eng_mod_idx],
            &ws.engram_normed,
        )?;

        let used_apple8_engram = if use_apple8_q8_skinny_f16(enc, batch) {
            if let (
                Some((p0, s0, b0, o0, k0)),
                Some((p1, s1, b1, o1, k1)),
                Some((p2, s2, b2, o2, k2)),
                Some((p3, s3, b3, o3, k3)),
                Some((pv, sv, bv, ov, kv)),
            ) = (
                eng.key_projs[0].as_q8_skinny_f16_parts(),
                eng.key_projs[1].as_q8_skinny_f16_parts(),
                eng.key_projs[2].as_q8_skinny_f16_parts(),
                eng.key_projs[3].as_q8_skinny_f16_parts(),
                eng.value_proj.as_q8_skinny_f16_parts(),
            ) {
                if k0 == k1
                    && k0 == k2
                    && k0 == k3
                    && k0 == kv
                    && o0 <= 4096
                    && o1 <= 4096
                    && o2 <= 4096
                    && o3 <= 4096
                    && ov <= 4096
                {
                    encode_skinny_f32_to_f16_rowsums(
                        enc,
                        batch,
                        k0,
                        &ws.engram_normed,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                    )?;
                    encode_q8_matmul_skinny_f16_fused3(
                        enc,
                        batch,
                        o0,
                        o1,
                        o2,
                        k0,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                        p0,
                        s0,
                        b0,
                        &ws.engram_keys[0],
                        p1,
                        s1,
                        b1,
                        &ws.engram_keys[1],
                        p2,
                        s2,
                        b2,
                        &ws.engram_keys[2],
                    )?;
                    encode_q8_matmul_skinny_f16_fused2(
                        enc,
                        batch,
                        o3,
                        ov,
                        k0,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                        p3,
                        s3,
                        b3,
                        &ws.engram_keys[3],
                        pv,
                        sv,
                        bv,
                        &ws.engram_val,
                    )?;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_apple8_engram {
            for s in 0..IHC_NUM_STREAMS {
                eng.key_projs[s].encode_with_ws(
                    enc,
                    batch,
                    &ws.engram_normed,
                    &ws.engram_keys[s],
                    ws,
                )?;
            }
            eng.value_proj
                .encode_with_ws(enc, batch, &ws.engram_normed, &ws.engram_val, ws)?;
        }

        let gate_shape = NgramGateShape::new(
            batch,
            self.config.text.hidden_size,
            eng.num_heads,
            ENGRAM_EPS,
        )?;
        encode_ngram_gate_apply_4stream(
            enc,
            gate_shape,
            &ws.x_4stream,
            [
                &ws.engram_keys[0],
                &ws.engram_keys[1],
                &ws.engram_keys[2],
                &ws.engram_keys[3],
            ],
            &ws.engram_val,
            eng.kv_biases.as_ref(),
            &eng.norm_key,
            &eng.norm_query,
            &eng.unified_pre_gamma,
            &eng.unified_per_hc_scales,
            &ws.engram_valid_slots[eng_mod_idx],
        )?;
        Ok(())
    }

    fn encode_pre_branch(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        layer_idx: usize,
        is_attn: bool,
        batch: usize,
        ihc_shape: IhcShape,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let h = tc.hidden_size;
        let layer = &self.layers[layer_idx];
        let ihc = if is_attn {
            layer.hc_attn.as_ref()
        } else {
            layer.hc_mlp.as_ref()
        };
        if let Some(hc) = ihc {
            encode_ihc_pre_reduce(
                enc,
                ihc_shape,
                &ws.x_4stream,
                &hc.hc_fn,
                &hc.hc_scale,
                &hc.hc_base,
                &ws.cur,
                &ws.post,
            )?;
            let ln = if is_attn {
                &layer.input_layernorm
            } else {
                &layer.post_attention_layernorm
            };
            encode_rmsnorm(enc, &ws.cur, ln, &ws.normed, h, batch, tc.rms_norm_eps)?;
        } else {
            let ln = if is_attn {
                &layer.input_layernorm
            } else {
                &layer.post_attention_layernorm
            };
            encode_rmsnorm(
                enc,
                &ws.x_4stream,
                ln,
                &ws.normed,
                h,
                batch,
                tc.rms_norm_eps,
            )?;
        }
        Ok(())
    }

    fn encode_post_branch(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        layer_idx: usize,
        is_attn: bool,
        batch: usize,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let h = tc.hidden_size;
        let layer = &self.layers[layer_idx];
        let has_ihc = if is_attn {
            layer.hc_attn.is_some()
        } else {
            layer.hc_mlp.is_some()
        };
        if has_ihc {
            encode_ihc_post_scatter(enc, batch, h, &ws.x_4stream, &ws.sub_out, &ws.post)?;
        } else {
            encode_add_f32(enc, &ws.x_4stream, &ws.sub_out, &ws.x_4stream, batch * h)?;
        }
        Ok(())
    }

    /// Encode the shared `ws.normed` and `ws.qr` projections of an attention sublayer.
    ///
    /// Returns `(normed_fused_done, qr_fused_done)`: when `true` (Apple8 `2 <= rows <= 8`
    /// `Q8G64`), `q_a_proj`, `kv_a_proj_with_mqa`, `linear_gate` (and `token_key_projection`
    /// when `dsa_idx_active`) were already computed from a single `ws.normed -> (act_half,
    /// skinny_row_sums)` conversion, and `q_b_proj` (plus `query_projection` when
    /// `dsa_sparse_active`) was computed from a single `ws.qr` conversion. When `false`,
    /// callers execute the original projection sequence unchanged.
    fn try_encode_apple8_attention_pre(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        layer_idx: usize,
        rows: usize,
        dsa_idx_active: bool,
        dsa_sparse_active: bool,
    ) -> Result<(bool, bool), Hy4ModelError> {
        if !use_apple8_q8_skinny_f16(enc, rows) {
            return Ok((false, false));
        }
        let tc = &self.config.text;
        let attn = &self.layers[layer_idx].self_attn;
        let rms_eps = tc.rms_norm_eps;

        let normed_done = match (
            attn.q_a_proj.as_q8_skinny_f16_parts(),
            attn.kv_a_proj_with_mqa.as_q8_skinny_f16_parts(),
            attn.linear_gate.as_q8_skinny_f16_parts(),
        ) {
            (
                Some((p_qa, s_qa, b_qa, o_qa, k_qa)),
                Some((p_kv, s_kv, b_kv, o_kv, k_kv)),
                Some((p_lg, s_lg, b_lg, o_lg, k_lg)),
            ) if k_qa == k_kv && k_qa == k_lg && o_qa <= 4096 && o_kv <= 4096 => {
                if dsa_idx_active {
                    if let Some((p_tk, s_tk, b_tk, o_tk, k_tk)) = attn
                        .indexer
                        .as_ref()
                        .and_then(|idxr| idxr.token_key_projection.as_q8_skinny_f16_parts())
                    {
                        if k_tk == k_qa && o_tk <= 4096 {
                            encode_skinny_f32_to_f16_rowsums(
                                enc,
                                rows,
                                k_qa,
                                &ws.normed,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                            )?;
                            encode_q8_matmul_skinny_f16_fused3(
                                enc,
                                rows,
                                o_qa,
                                o_kv,
                                o_tk,
                                k_qa,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                p_qa,
                                s_qa,
                                b_qa,
                                &ws.q_a,
                                p_kv,
                                s_kv,
                                b_kv,
                                &ws.kv_a,
                                p_tk,
                                s_tk,
                                b_tk,
                                &ws.dsa_ik_raw,
                            )?;
                            encode_q8_matmul_skinny_f16(
                                enc,
                                rows,
                                o_lg,
                                k_lg,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                p_lg,
                                s_lg,
                                b_lg,
                                Some(&ws.q8_ks4_partials),
                                &ws.attn_gate,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    encode_skinny_f32_to_f16_rowsums(
                        enc,
                        rows,
                        k_qa,
                        &ws.normed,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                    )?;
                    if o_lg <= 4096 {
                        encode_q8_matmul_skinny_f16_fused3(
                            enc,
                            rows,
                            o_qa,
                            o_kv,
                            o_lg,
                            k_qa,
                            &ws.act_half,
                            &ws.skinny_row_sums,
                            p_qa,
                            s_qa,
                            b_qa,
                            &ws.q_a,
                            p_kv,
                            s_kv,
                            b_kv,
                            &ws.kv_a,
                            p_lg,
                            s_lg,
                            b_lg,
                            &ws.attn_gate,
                        )?;
                    } else {
                        encode_q8_matmul_skinny_f16_fused2(
                            enc,
                            rows,
                            o_qa,
                            o_kv,
                            k_qa,
                            &ws.act_half,
                            &ws.skinny_row_sums,
                            p_qa,
                            s_qa,
                            b_qa,
                            &ws.q_a,
                            p_kv,
                            s_kv,
                            b_kv,
                            &ws.kv_a,
                        )?;
                        encode_q8_matmul_skinny_f16(
                            enc,
                            rows,
                            o_lg,
                            k_lg,
                            &ws.act_half,
                            &ws.skinny_row_sums,
                            p_lg,
                            s_lg,
                            b_lg,
                            Some(&ws.q8_ks4_partials),
                            &ws.attn_gate,
                        )?;
                    }
                    true
                }
            }
            _ => false,
        };

        if !normed_done {
            return Ok((false, false));
        }

        encode_rmsnorm(
            enc,
            &ws.q_a,
            &attn.q_a_layernorm,
            &ws.qr,
            tc.q_lora_rank,
            rows,
            rms_eps,
        )?;

        let qr_done =
            if let Some((p_qb, s_qb, b_qb, o_qb, k_qb)) = attn.q_b_proj.as_q8_skinny_f16_parts() {
                encode_skinny_f32_to_f16_rowsums(
                    enc,
                    rows,
                    k_qb,
                    &ws.qr,
                    &ws.act_half,
                    &ws.skinny_row_sums,
                )?;
                if dsa_sparse_active {
                    if let Some((p_iq, s_iq, b_iq, o_iq, k_iq)) = attn
                        .indexer
                        .as_ref()
                        .and_then(|idxr| idxr.query_projection.as_q8_skinny_f16_parts())
                    {
                        if k_iq == k_qb && (k_qb < 2048 || (o_qb <= 4096 && o_iq <= 4096)) {
                            encode_q8_matmul_skinny_f16_fused2(
                                enc,
                                rows,
                                o_qb,
                                o_iq,
                                k_qb,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                p_qb,
                                s_qb,
                                b_qb,
                                &ws.q_b,
                                p_iq,
                                s_iq,
                                b_iq,
                                &ws.dsa_iq_f32,
                            )?;
                            true
                        } else if k_iq == k_qb {
                            encode_q8_matmul_skinny_f16(
                                enc,
                                rows,
                                o_qb,
                                k_qb,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                p_qb,
                                s_qb,
                                b_qb,
                                Some(&ws.q8_ks4_partials),
                                &ws.q_b,
                            )?;
                            encode_q8_matmul_skinny_f16(
                                enc,
                                rows,
                                o_iq,
                                k_iq,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                p_iq,
                                s_iq,
                                b_iq,
                                Some(&ws.q8_ks4_partials),
                                &ws.dsa_iq_f32,
                            )?;
                            true
                        } else {
                            encode_q8_matmul_skinny_f16(
                                enc,
                                rows,
                                o_qb,
                                k_qb,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                p_qb,
                                s_qb,
                                b_qb,
                                Some(&ws.q8_ks4_partials),
                                &ws.q_b,
                            )?;
                            false
                        }
                    } else {
                        encode_q8_matmul_skinny_f16(
                            enc,
                            rows,
                            o_qb,
                            k_qb,
                            &ws.act_half,
                            &ws.skinny_row_sums,
                            p_qb,
                            s_qb,
                            b_qb,
                            Some(&ws.q8_ks4_partials),
                            &ws.q_b,
                        )?;
                        false
                    }
                } else {
                    encode_q8_matmul_skinny_f16(
                        enc,
                        rows,
                        o_qb,
                        k_qb,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                        p_qb,
                        s_qb,
                        b_qb,
                        Some(&ws.q8_ks4_partials),
                        &ws.q_b,
                    )?;
                    true
                }
            } else {
                attn.q_b_proj
                    .encode(enc, rows, &ws.qr, &ws.q_b, Some(&ws.act_half))?;
                false
            };

        Ok((true, qr_done))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attention_contiguous(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        session: &mut Hy4Session,
        layer_idx: usize,
        p0: usize,
        batch: usize,
        attn_scale: f32,
        mrope: Option<MropeAttentionContext<'_>>,
        tree: Option<MlaTreeSpec>,
        capture_last_only: bool,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let attn = &self.layers[layer_idx].self_attn;
        let nh = attn.num_heads;
        let theta = attn.theta;
        let rms_eps = tc.rms_norm_eps;
        let kv_lora = tc.kv_lora_rank;
        let qk_nope = tc.qk_nope_head_dim;
        let qk_rope = tc.qk_rope_head_dim;
        let v_head_dim = tc.v_head_dim;

        let (dsa_idx_active, dsa_sparse_active) = match (&session.layers[layer_idx], &attn.indexer)
        {
            (
                SessionLayerCache::Dsa {
                    ivg_cache: Some(_),
                    pooled_cache: Some(_),
                    ..
                },
                Some(idxr),
            ) => {
                let max_grp = if let Some(tree_spec) = tree {
                    (p0 + tree_spec.max_depth()) / DSA_POOL_RATIO
                } else {
                    (p0 + batch - 1) / DSA_POOL_RATIO
                };
                (true, max_grp > idxr.top_pools)
            }
            _ => (false, false),
        };

        let (normed_fused, qr_fused) = self.try_encode_apple8_attention_pre(
            enc,
            ws,
            layer_idx,
            batch,
            dsa_idx_active,
            dsa_sparse_active,
        )?;
        if !normed_fused {
            attn.q_a_proj
                .encode_with_ws(enc, batch, &ws.normed, &ws.q_a, ws)?;
            encode_rmsnorm(
                enc,
                &ws.q_a,
                &attn.q_a_layernorm,
                &ws.qr,
                tc.q_lora_rank,
                batch,
                rms_eps,
            )?;
            attn.q_b_proj
                .encode_with_ws(enc, batch, &ws.qr, &ws.q_b, ws)?;
            attn.kv_a_proj_with_mqa
                .encode_with_ws(enc, batch, &ws.normed, &ws.kv_a, ws)?;
        }

        let splitk_ws = (batch <= 8).then_some(&ws.mla_splitk);

        match &session.layers[layer_idx] {
            SessionLayerCache::Swa {
                kv_ring,
                ring_capacity,
                window_size,
                ..
            } => {
                let write_shape = MlaWriteKvShape::new(
                    batch,
                    kv_lora,
                    qk_rope,
                    p0,
                    *ring_capacity,
                    theta,
                    rms_eps,
                )?;
                let prep_shape = MlaPrepQShape::from_interleaved_q_b(
                    batch, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                )?;
                if let Some(tree_spec) = tree {
                    encode_mla_write_kv_tree(
                        enc,
                        write_shape,
                        tree_spec,
                        &ws.kv_a,
                        &attn.kv_a_layernorm,
                        kv_ring,
                    )?;
                    encode_mla_prep_q_tree(
                        enc,
                        prep_shape,
                        tree_spec,
                        &ws.q_b,
                        0,
                        &ws.q_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &ws.qa_f16,
                    )?;
                    encode_mla_attend_tree(
                        enc,
                        MlaAttendShape::new(batch, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        MlaAttendMode::SwaRing {
                            window_size: *window_size,
                            ring_capacity: *ring_capacity,
                        },
                        tree_spec,
                        &ws.qa_f16,
                        kv_ring,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ws.attn_ctx_f16,
                    )?;
                } else {
                    if let Some(mr) = mrope {
                        encode_mla_write_kv_mrope(
                            enc,
                            write_shape.with_pos_row_offset(mr.pos_row_offset),
                            &ws.kv_a,
                            &attn.kv_a_layernorm,
                            mr.positions,
                            mr.selector,
                            kv_ring,
                        )?;
                        encode_mla_prep_q_mrope(
                            enc,
                            prep_shape.with_pos_row_offset(mr.pos_row_offset),
                            &ws.q_b,
                            0,
                            &ws.q_b,
                            qk_nope * 4,
                            mr.positions,
                            mr.selector,
                            attn.embed_q.as_view(),
                            &ws.qa_f16,
                        )?;
                    } else {
                        encode_mla_write_kv(
                            enc,
                            write_shape,
                            &ws.kv_a,
                            &attn.kv_a_layernorm,
                            kv_ring,
                        )?;
                        encode_mla_prep_q(
                            enc,
                            prep_shape,
                            &ws.q_b,
                            0,
                            &ws.q_b,
                            qk_nope * 4,
                            attn.embed_q.as_view(),
                            &ws.qa_f16,
                        )?;
                    }
                    encode_mla_attend(
                        enc,
                        MlaAttendShape::new(batch, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        MlaAttendMode::SwaRing {
                            window_size: *window_size,
                            ring_capacity: *ring_capacity,
                        },
                        &ws.qa_f16,
                        kv_ring,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ws.attn_ctx_f16,
                    )?;
                }
            }
            SessionLayerCache::Dsa {
                kv_cache,
                ivg_cache,
                pooled_cache,
                ..
            } => {
                let write_shape =
                    MlaWriteKvShape::new(batch, kv_lora, qk_rope, p0, 0, theta, rms_eps)?;
                let prep_shape = MlaPrepQShape::from_interleaved_q_b(
                    batch, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                )?;
                if let Some(tree_spec) = tree {
                    encode_mla_write_kv_tree(
                        enc,
                        write_shape,
                        tree_spec,
                        &ws.kv_a,
                        &attn.kv_a_layernorm,
                        kv_cache,
                    )?;
                    encode_mla_prep_q_tree(
                        enc,
                        prep_shape,
                        tree_spec,
                        &ws.q_b,
                        0,
                        &ws.q_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &ws.qa_f16,
                    )?;
                } else if let Some(mr) = mrope {
                    encode_mla_write_kv_mrope(
                        enc,
                        write_shape.with_pos_row_offset(mr.pos_row_offset),
                        &ws.kv_a,
                        &attn.kv_a_layernorm,
                        mr.positions,
                        mr.selector,
                        kv_cache,
                    )?;
                    encode_mla_prep_q_mrope(
                        enc,
                        prep_shape.with_pos_row_offset(mr.pos_row_offset),
                        &ws.q_b,
                        0,
                        &ws.q_b,
                        qk_nope * 4,
                        mr.positions,
                        mr.selector,
                        attn.embed_q.as_view(),
                        &ws.qa_f16,
                    )?;
                } else {
                    encode_mla_write_kv(
                        enc,
                        write_shape,
                        &ws.kv_a,
                        &attn.kv_a_layernorm,
                        kv_cache,
                    )?;
                    encode_mla_prep_q(
                        enc,
                        prep_shape,
                        &ws.q_b,
                        0,
                        &ws.q_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &ws.qa_f16,
                    )?;
                }

                let use_sparse = if let (Some(idxr), Some(ivg), Some(pooled)) =
                    (&attn.indexer, ivg_cache.as_ref(), pooled_cache.as_ref())
                {
                    if !normed_fused {
                        idxr.token_key_projection.encode_with_ws(
                            enc,
                            batch,
                            &ws.normed,
                            &ws.dsa_ik_raw,
                            ws,
                        )?;
                    }
                    encode_rmsnorm(
                        enc,
                        &ws.dsa_ik_raw,
                        &idxr.token_key_norm,
                        &ws.dsa_ik,
                        DSA_IDX_DIM,
                        batch,
                        rms_eps,
                    )?;
                    idxr.key_value_projection
                        .encode_with_ws(enc, batch, &ws.dsa_ik, &ws.dsa_iv, ws)?;
                    idxr.key_gate_projection
                        .encode_with_ws(enc, batch, &ws.dsa_ik, &ws.dsa_ig, ws)?;
                    encode_dsa_idx_store(
                        enc,
                        DsaStoreShape::contiguous(batch, p0, 0)?,
                        &ws.dsa_iv,
                        0,
                        &ws.dsa_ig,
                        0,
                        ivg,
                    )?;
                    let pool_shape = DsaPoolShape::for_token_span(p0, batch, 0, theta, rms_eps)?;
                    if let Some(tree_spec) = tree {
                        encode_dsa_idx_pool_tree(
                            enc,
                            pool_shape,
                            tree_spec,
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            &ws.dsa_tmp_pooled,
                        )?;
                    } else if let Some(mr) = mrope {
                        encode_dsa_idx_pool_mrope(
                            enc,
                            pool_shape.with_pos_base_token(mr.pos_base_token),
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            mr.positions,
                            mr.selector,
                            pooled,
                        )?;
                    } else {
                        encode_dsa_idx_pool(
                            enc,
                            pool_shape,
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            pooled,
                        )?;
                    }

                    let max_grp = if let Some(tree_spec) = tree {
                        (p0 + tree_spec.max_depth()) / DSA_POOL_RATIO
                    } else {
                        (p0 + batch - 1) / DSA_POOL_RATIO
                    };
                    if max_grp > idxr.top_pools {
                        if !qr_fused {
                            idxr.query_projection.encode_with_ws(
                                enc,
                                batch,
                                &ws.qr,
                                &ws.dsa_iq_f32,
                                ws,
                            )?;
                        }
                        idxr.head_weight_projection.encode(
                            enc,
                            batch,
                            &ws.normed,
                            &ws.dsa_hw_f32,
                            Some(&ws.act_half),
                        )?;
                        let q_rope_shape = DsaQRopeShape::new(batch, idxr.num_heads, p0, theta)?;
                        let score_shape = DsaScoreShape::new(
                            batch,
                            idxr.num_heads,
                            p0,
                            max_grp,
                            ws.max_score_stride,
                        )?;
                        let select_shape = DsaSelectShape::new(
                            batch,
                            p0,
                            idxr.top_pools,
                            idxr.index_topk,
                            ws.max_score_stride,
                        )?;
                        if let Some(tree_spec) = tree {
                            encode_dsa_idx_q_rope_tree(
                                enc,
                                q_rope_shape,
                                tree_spec,
                                &ws.dsa_iq_f32,
                                &ws.dsa_iq_f16,
                            )?;
                            encode_dsa_idx_score_tree(
                                enc,
                                score_shape,
                                tree_spec,
                                &ws.dsa_iq_f16,
                                &ws.dsa_hw_f32,
                                pooled,
                                &ws.dsa_tmp_pooled,
                                &ws.dsa_scores,
                            )?;
                            encode_dsa_idx_select_tree(
                                enc,
                                select_shape,
                                tree_spec,
                                &ws.dsa_scores,
                                &ws.dsa_key_indices,
                                &ws.dsa_key_counts,
                            )?;
                        } else {
                            if let Some(mr) = mrope {
                                encode_dsa_idx_q_mrope(
                                    enc,
                                    q_rope_shape.with_pos_row_offset(mr.pos_row_offset),
                                    &ws.dsa_iq_f32,
                                    mr.positions,
                                    mr.selector,
                                    &ws.dsa_iq_f16,
                                )?;
                            } else {
                                encode_dsa_idx_q_rope(
                                    enc,
                                    q_rope_shape,
                                    &ws.dsa_iq_f32,
                                    &ws.dsa_iq_f16,
                                )?;
                            }
                            encode_dsa_idx_score(
                                enc,
                                score_shape,
                                &ws.dsa_iq_f16,
                                &ws.dsa_hw_f32,
                                pooled,
                                &ws.dsa_scores,
                            )?;
                            encode_dsa_idx_select(
                                enc,
                                select_shape,
                                &ws.dsa_scores,
                                &ws.dsa_key_indices,
                                &ws.dsa_key_counts,
                            )?;
                        }
                        Some(idxr.index_topk)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let mode = match use_sparse {
                    Some(max_keys) => MlaAttendMode::SparseKeyList {
                        key_indices: &ws.dsa_key_indices,
                        key_counts: &ws.dsa_key_counts,
                        max_keys,
                        ring_capacity: 0,
                    },
                    None => MlaAttendMode::Causal { ring_capacity: 0 },
                };
                if let Some(tree_spec) = tree {
                    encode_mla_attend_tree(
                        enc,
                        MlaAttendShape::new(batch, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        mode,
                        tree_spec,
                        &ws.qa_f16,
                        kv_cache,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ws.attn_ctx_f16,
                    )?;
                } else {
                    encode_mla_attend(
                        enc,
                        MlaAttendShape::new(batch, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        mode,
                        &ws.qa_f16,
                        kv_cache,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ws.attn_ctx_f16,
                    )?;
                }

                // Stage sparse DSA key list for DFly2 drafter reuse if this layer is tracked.
                if let (Some(max_keys), Some(cap)) = (use_sparse, session.dfly_capture.as_mut()) {
                    if let Some(slot) = cap.layer_slot(layer_idx) {
                        if capture_last_only {
                            let row = batch - 1;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &ws.dsa_key_indices,
                                row * max_keys * size_of::<i32>(),
                                &cap.staged_indices[slot],
                                0,
                                max_keys,
                            )?;
                            let aligned_start = (row / 4) * 4;
                            let count_off = row - aligned_start;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &ws.dsa_key_counts,
                                aligned_start * size_of::<i32>(),
                                &cap.staged_counts[slot],
                                0,
                                count_off + 1,
                            )?;
                            cap.staged_count_offset = count_off;
                            cap.staged_rows = 1;
                            cap.staged_active[slot] = true;
                        } else {
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &ws.dsa_key_indices,
                                0,
                                &cap.staged_indices[slot],
                                0,
                                batch * max_keys,
                            )?;
                            encode_gdn_copy_f32_offsets(
                                enc,
                                &ws.dsa_key_counts,
                                0,
                                &cap.staged_counts[slot],
                                0,
                                batch,
                            )?;
                            cap.staged_count_offset = 0;
                            cap.staged_rows = batch;
                            cap.staged_active[slot] = true;
                        }
                    }
                }
            }
        }

        if !normed_fused {
            attn.linear_gate
                .encode_with_ws(enc, batch, &ws.normed, &ws.attn_gate, ws)?;
        }
        encode_mla_vup_gate(
            enc,
            MlaVupGateShape::contiguous(batch, nh, kv_lora, v_head_dim)?,
            &ws.attn_ctx_f16,
            attn.unembed_out.as_view(),
            &ws.attn_gate,
            &ws.attn_vup,
        )?;
        attn.o_proj
            .encode_with_ws(enc, batch, &ws.attn_vup, &ws.sub_raw, ws)?;
        if let Some(ppn) = &attn.post_proj_norm {
            encode_rmsnorm(
                enc,
                &ws.sub_raw,
                ppn,
                &ws.sub_out,
                tc.hidden_size,
                batch,
                rms_eps,
            )?;
        } else {
            encode_copy_f32(enc, &ws.sub_raw, &ws.sub_out, batch * tc.hidden_size)?;
        }
        Ok(())
    }

    /// Compact Tree-8 accepted KV/IVG slots across all layers of `session` and re-pool any
    /// newly completed 4-token DSA groups along the accepted path.
    fn encode_compact_tree_session(
        &self,
        enc: &Encoder<'_>,
        session: &Hy4Session,
        p0: usize,
        accepted_nodes: &[u8],
    ) -> Result<(), Hy4ModelError> {
        let rms_eps = self.config.text.rms_norm_eps;
        for (l, cache) in session.layers.iter().enumerate() {
            match cache {
                SessionLayerCache::Swa {
                    kv_ring,
                    ring_capacity,
                    kv_row_dim,
                    ..
                } => {
                    encode_mla_compact_kv_tree(
                        enc,
                        kv_ring,
                        p0,
                        *ring_capacity,
                        *kv_row_dim,
                        accepted_nodes,
                    )?;
                }
                SessionLayerCache::Dsa {
                    kv_cache,
                    ivg_cache,
                    pooled_cache,
                    kv_row_dim,
                } => {
                    if let (Some(idxr), Some(ivg), Some(pooled)) = (
                        &self.layers[l].self_attn.indexer,
                        ivg_cache.as_ref(),
                        pooled_cache.as_ref(),
                    ) {
                        encode_dsa_idx_compact_kv_ivg(
                            enc,
                            kv_cache,
                            ivg,
                            p0,
                            0,
                            0,
                            *kv_row_dim,
                            accepted_nodes,
                        )?;
                        encode_dsa_idx_pool(
                            enc,
                            DsaPoolShape::for_token_span(
                                p0,
                                accepted_nodes.len(),
                                0,
                                self.layers[l].self_attn.theta,
                                rms_eps,
                            )?,
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            pooled,
                        )?;
                    } else {
                        encode_mla_compact_kv_tree(
                            enc,
                            kv_cache,
                            p0,
                            0,
                            *kv_row_dim,
                            accepted_nodes,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Shared per-lane slice attention dispatch used by both 1-token multi-lane decode and
    /// multi-lane Tree-8 speculative verification.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_per_lane_slice(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        mrope_selector: &Buffer,
        sess: &mut Hy4Session,
        layer_idx: usize,
        row_off: usize,
        n: usize,
        mrope_meta: Option<(usize, usize, usize)>,
        tree: Option<MlaTreeSpec>,
        attn_scale: f32,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let attn = &self.layers[layer_idx].self_attn;
        let nh = attn.num_heads;
        let theta = attn.theta;
        let rms_eps = tc.rms_norm_eps;
        let kv_lora = tc.kv_lora_rank;
        let qk_nope = tc.qk_nope_head_dim;
        let qk_rope = tc.qk_rope_head_dim;
        let qk_dim = qk_nope + qk_rope;
        let kv_row = kv_lora + qk_rope;
        let p0 = sess.pos;

        let qb_row_bytes = nh * qk_dim * 4;
        let kva_row_bytes = kv_row * 4;
        let qa_row_bytes = nh * kv_row * 2;
        let ctx_row_bytes = nh * kv_lora * 2;

        let kv_a_b = ws
            .kv_a
            .byte_slice(row_off * kva_row_bytes, n * kva_row_bytes)?;
        let q_b_b = ws
            .q_b
            .byte_slice(row_off * qb_row_bytes, n * qb_row_bytes)?;
        let qa_b = ws
            .qa_f16
            .byte_slice(row_off * qa_row_bytes, n * qa_row_bytes)?;
        let ctx_b = ws
            .attn_ctx_f16
            .byte_slice(row_off * ctx_row_bytes, n * ctx_row_bytes)?;

        let mrope_buf = match mrope_meta {
            Some((buf_row_start, pos_base_token, pos_row_offset)) => {
                let positions_b = ws
                    .mrope_positions
                    .byte_slice(buf_row_start * 12, (pos_row_offset + n) * 12)?;
                Some((positions_b, pos_base_token, pos_row_offset))
            }
            None => None,
        };
        let splitk_ws = (n <= 8).then_some(&ws.mla_splitk);

        match &sess.layers[layer_idx] {
            SessionLayerCache::Swa {
                kv_ring,
                ring_capacity,
                window_size,
                ..
            } => {
                let write_shape =
                    MlaWriteKvShape::new(n, kv_lora, qk_rope, p0, *ring_capacity, theta, rms_eps)?;
                let prep_shape = MlaPrepQShape::from_interleaved_q_b(
                    n, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                )?;
                if let Some(tree_spec) = tree {
                    encode_mla_write_kv_tree(
                        enc,
                        write_shape,
                        tree_spec,
                        &kv_a_b,
                        &attn.kv_a_layernorm,
                        kv_ring,
                    )?;
                    encode_mla_prep_q_tree(
                        enc,
                        prep_shape,
                        tree_spec,
                        &q_b_b,
                        0,
                        &q_b_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &qa_b,
                    )?;
                    encode_mla_attend_tree(
                        enc,
                        MlaAttendShape::new(n, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        MlaAttendMode::SwaRing {
                            window_size: *window_size,
                            ring_capacity: *ring_capacity,
                        },
                        tree_spec,
                        &qa_b,
                        kv_ring,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ctx_b,
                    )?;
                } else {
                    if let Some((ref positions_b, _, pos_row_offset)) = mrope_buf {
                        encode_mla_write_kv_mrope(
                            enc,
                            write_shape.with_pos_row_offset(pos_row_offset),
                            &kv_a_b,
                            &attn.kv_a_layernorm,
                            positions_b,
                            mrope_selector,
                            kv_ring,
                        )?;
                        encode_mla_prep_q_mrope(
                            enc,
                            prep_shape.with_pos_row_offset(pos_row_offset),
                            &q_b_b,
                            0,
                            &q_b_b,
                            qk_nope * 4,
                            positions_b,
                            mrope_selector,
                            attn.embed_q.as_view(),
                            &qa_b,
                        )?;
                    } else {
                        encode_mla_write_kv(
                            enc,
                            write_shape,
                            &kv_a_b,
                            &attn.kv_a_layernorm,
                            kv_ring,
                        )?;
                        encode_mla_prep_q(
                            enc,
                            prep_shape,
                            &q_b_b,
                            0,
                            &q_b_b,
                            qk_nope * 4,
                            attn.embed_q.as_view(),
                            &qa_b,
                        )?;
                    }
                    encode_mla_attend(
                        enc,
                        MlaAttendShape::new(n, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        MlaAttendMode::SwaRing {
                            window_size: *window_size,
                            ring_capacity: *ring_capacity,
                        },
                        &qa_b,
                        kv_ring,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ctx_b,
                    )?;
                }
            }
            SessionLayerCache::Dsa {
                kv_cache,
                ivg_cache,
                pooled_cache,
                ..
            } => {
                let write_shape = MlaWriteKvShape::new(n, kv_lora, qk_rope, p0, 0, theta, rms_eps)?;
                let prep_shape = MlaPrepQShape::from_interleaved_q_b(
                    n, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                )?;
                if let Some(tree_spec) = tree {
                    encode_mla_write_kv_tree(
                        enc,
                        write_shape,
                        tree_spec,
                        &kv_a_b,
                        &attn.kv_a_layernorm,
                        kv_cache,
                    )?;
                    encode_mla_prep_q_tree(
                        enc,
                        prep_shape,
                        tree_spec,
                        &q_b_b,
                        0,
                        &q_b_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &qa_b,
                    )?;
                } else if let Some((ref positions_b, _, pos_row_offset)) = mrope_buf {
                    encode_mla_write_kv_mrope(
                        enc,
                        write_shape.with_pos_row_offset(pos_row_offset),
                        &kv_a_b,
                        &attn.kv_a_layernorm,
                        positions_b,
                        mrope_selector,
                        kv_cache,
                    )?;
                    encode_mla_prep_q_mrope(
                        enc,
                        prep_shape.with_pos_row_offset(pos_row_offset),
                        &q_b_b,
                        0,
                        &q_b_b,
                        qk_nope * 4,
                        positions_b,
                        mrope_selector,
                        attn.embed_q.as_view(),
                        &qa_b,
                    )?;
                } else {
                    encode_mla_write_kv(enc, write_shape, &kv_a_b, &attn.kv_a_layernorm, kv_cache)?;
                    encode_mla_prep_q(
                        enc,
                        prep_shape,
                        &q_b_b,
                        0,
                        &q_b_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &qa_b,
                    )?;
                }

                let use_sparse = if let (Some(idxr), Some(ivg), Some(pooled)) =
                    (&attn.indexer, ivg_cache.as_ref(), pooled_cache.as_ref())
                {
                    let iv_off = row_off * DSA_IDX_DIM * 4;
                    encode_dsa_idx_store(
                        enc,
                        DsaStoreShape::contiguous(n, p0, 0)?,
                        &ws.dsa_iv,
                        iv_off,
                        &ws.dsa_ig,
                        iv_off,
                        ivg,
                    )?;
                    let pool_shape = DsaPoolShape::for_token_span(p0, n, 0, theta, rms_eps)?;
                    if let Some(tree_spec) = tree {
                        encode_dsa_idx_pool_tree(
                            enc,
                            pool_shape,
                            tree_spec,
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            &ws.dsa_tmp_pooled,
                        )?;
                    } else if let Some((ref positions_b, pos_base_token, _)) = mrope_buf {
                        encode_dsa_idx_pool_mrope(
                            enc,
                            pool_shape.with_pos_base_token(pos_base_token),
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            positions_b,
                            mrope_selector,
                            pooled,
                        )?;
                    } else {
                        encode_dsa_idx_pool(
                            enc,
                            pool_shape,
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            pooled,
                        )?;
                    }

                    let max_grp = if let Some(tree_spec) = tree {
                        (p0 + tree_spec.max_depth()) / DSA_POOL_RATIO
                    } else {
                        (p0 + n - 1) / DSA_POOL_RATIO
                    };
                    if max_grp > idxr.top_pools {
                        let iq_f32_row = idxr.num_heads * DSA_IDX_DIM * 4;
                        let hw_row = idxr.num_heads * 4;
                        let iq_f32_b = ws
                            .dsa_iq_f32
                            .byte_slice(row_off * iq_f32_row, n * iq_f32_row)?;
                        let hw_b = ws.dsa_hw_f32.byte_slice(row_off * hw_row, n * hw_row)?;

                        let q_rope_shape = DsaQRopeShape::new(n, idxr.num_heads, p0, theta)?;
                        let score_shape = DsaScoreShape::new(
                            n,
                            idxr.num_heads,
                            p0,
                            max_grp,
                            ws.max_score_stride,
                        )?;
                        let select_shape = DsaSelectShape::new(
                            n,
                            p0,
                            idxr.top_pools,
                            idxr.index_topk,
                            ws.max_score_stride,
                        )?;
                        if let Some(tree_spec) = tree {
                            encode_dsa_idx_q_rope_tree(
                                enc,
                                q_rope_shape,
                                tree_spec,
                                &iq_f32_b,
                                &ws.dsa_iq_f16,
                            )?;
                            encode_dsa_idx_score_tree(
                                enc,
                                score_shape,
                                tree_spec,
                                &ws.dsa_iq_f16,
                                &hw_b,
                                pooled,
                                &ws.dsa_tmp_pooled,
                                &ws.dsa_scores,
                            )?;
                            encode_dsa_idx_select_tree(
                                enc,
                                select_shape,
                                tree_spec,
                                &ws.dsa_scores,
                                &ws.dsa_key_indices,
                                &ws.dsa_key_counts,
                            )?;
                        } else {
                            if let Some((ref positions_b, _, pos_row_offset)) = mrope_buf {
                                encode_dsa_idx_q_mrope(
                                    enc,
                                    q_rope_shape.with_pos_row_offset(pos_row_offset),
                                    &iq_f32_b,
                                    positions_b,
                                    mrope_selector,
                                    &ws.dsa_iq_f16,
                                )?;
                            } else {
                                encode_dsa_idx_q_rope(
                                    enc,
                                    q_rope_shape,
                                    &iq_f32_b,
                                    &ws.dsa_iq_f16,
                                )?;
                            }
                            encode_dsa_idx_score(
                                enc,
                                score_shape,
                                &ws.dsa_iq_f16,
                                &hw_b,
                                pooled,
                                &ws.dsa_scores,
                            )?;
                            encode_dsa_idx_select(
                                enc,
                                select_shape,
                                &ws.dsa_scores,
                                &ws.dsa_key_indices,
                                &ws.dsa_key_counts,
                            )?;
                        }
                        Some(idxr.index_topk)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let mode = match use_sparse {
                    Some(max_keys) => MlaAttendMode::SparseKeyList {
                        key_indices: &ws.dsa_key_indices,
                        key_counts: &ws.dsa_key_counts,
                        max_keys,
                        ring_capacity: 0,
                    },
                    None => MlaAttendMode::Causal { ring_capacity: 0 },
                };
                if let Some(tree_spec) = tree {
                    encode_mla_attend_tree(
                        enc,
                        MlaAttendShape::new(n, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        mode,
                        tree_spec,
                        &qa_b,
                        kv_cache,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ctx_b,
                    )?;
                } else {
                    encode_mla_attend(
                        enc,
                        MlaAttendShape::new(n, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        mode,
                        &qa_b,
                        kv_cache,
                        &attn.learnable_sink,
                        splitk_ws,
                        &ctx_b,
                    )?;
                }

                if let (Some(max_keys), Some(cap)) = (use_sparse, sess.dfly_capture.as_mut()) {
                    if let Some(slot) = cap.layer_slot(layer_idx) {
                        encode_gdn_copy_f32_offsets(
                            enc,
                            &ws.dsa_key_indices,
                            0,
                            &cap.staged_indices[slot],
                            0,
                            n * max_keys,
                        )?;
                        encode_gdn_copy_f32_offsets(
                            enc,
                            &ws.dsa_key_counts,
                            0,
                            &cap.staged_counts[slot],
                            0,
                            n,
                        )?;
                        cap.staged_count_offset = 0;
                        cap.staged_rows = n;
                        cap.staged_active[slot] = true;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attention_batched_pre(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        layer_idx: usize,
        total_rows: usize,
        any_sparse: bool,
    ) -> Result<bool, Hy4ModelError> {
        let tc = &self.config.text;
        let attn = &self.layers[layer_idx].self_attn;
        let rms_eps = tc.rms_norm_eps;

        let (normed_fused, qr_fused) = self.try_encode_apple8_attention_pre(
            enc,
            ws,
            layer_idx,
            total_rows,
            attn.indexer.is_some(),
            any_sparse,
        )?;
        if !normed_fused {
            attn.q_a_proj
                .encode_with_ws(enc, total_rows, &ws.normed, &ws.q_a, ws)?;
            encode_rmsnorm(
                enc,
                &ws.q_a,
                &attn.q_a_layernorm,
                &ws.qr,
                tc.q_lora_rank,
                total_rows,
                rms_eps,
            )?;
            attn.q_b_proj
                .encode_with_ws(enc, total_rows, &ws.qr, &ws.q_b, ws)?;
            attn.kv_a_proj_with_mqa
                .encode_with_ws(enc, total_rows, &ws.normed, &ws.kv_a, ws)?;
        }

        if let Some(idxr) = &attn.indexer {
            if !normed_fused {
                idxr.token_key_projection.encode_with_ws(
                    enc,
                    total_rows,
                    &ws.normed,
                    &ws.dsa_ik_raw,
                    ws,
                )?;
            }
            encode_rmsnorm(
                enc,
                &ws.dsa_ik_raw,
                &idxr.token_key_norm,
                &ws.dsa_ik,
                DSA_IDX_DIM,
                total_rows,
                rms_eps,
            )?;
            idxr.key_value_projection
                .encode_with_ws(enc, total_rows, &ws.dsa_ik, &ws.dsa_iv, ws)?;
            idxr.key_gate_projection
                .encode_with_ws(enc, total_rows, &ws.dsa_ik, &ws.dsa_ig, ws)?;
            if any_sparse {
                if !qr_fused {
                    idxr.query_projection.encode_with_ws(
                        enc,
                        total_rows,
                        &ws.qr,
                        &ws.dsa_iq_f32,
                        ws,
                    )?;
                }
                idxr.head_weight_projection.encode(
                    enc,
                    total_rows,
                    &ws.normed,
                    &ws.dsa_hw_f32,
                    Some(&ws.act_half),
                )?;
            }
        }
        Ok(normed_fused)
    }

    fn encode_attention_batched_post(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        layer_idx: usize,
        total_rows: usize,
        normed_fused: bool,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let attn = &self.layers[layer_idx].self_attn;
        let nh = attn.num_heads;
        let rms_eps = tc.rms_norm_eps;
        let kv_lora = tc.kv_lora_rank;
        let v_head_dim = tc.v_head_dim;

        if !normed_fused {
            attn.linear_gate
                .encode_with_ws(enc, total_rows, &ws.normed, &ws.attn_gate, ws)?;
        }
        encode_mla_vup_gate(
            enc,
            MlaVupGateShape::contiguous(total_rows, nh, kv_lora, v_head_dim)?,
            &ws.attn_ctx_f16,
            attn.unembed_out.as_view(),
            &ws.attn_gate,
            &ws.attn_vup,
        )?;
        attn.o_proj
            .encode_with_ws(enc, total_rows, &ws.attn_vup, &ws.sub_raw, ws)?;
        if let Some(ppn) = &attn.post_proj_norm {
            encode_rmsnorm(
                enc,
                &ws.sub_raw,
                ppn,
                &ws.sub_out,
                tc.hidden_size,
                total_rows,
                rms_eps,
            )?;
        } else {
            encode_copy_f32(enc, &ws.sub_raw, &ws.sub_out, total_rows * tc.hidden_size)?;
        }
        Ok(())
    }

    /// Multi-lane (`B` concurrent sessions, 1 token each) attention: batches all heavy
    /// projections (`q_a`, `q_b`, `kv_a`, `linear_gate`, `vup_gate`, `o_proj`) across `B` rows
    /// while dispatching each lane's position-indexed RoPE / KV update / `mla_attend` on a
    /// zero-copy 1-row buffer slice.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_multi_lane(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        mrope_selector: &Buffer,
        lanes: &mut [(&mut Hy4Session, u32)],
        lane_mrope_meta: &[Option<(usize, usize, usize)>],
        layer_idx: usize,
        attn_scale: f32,
    ) -> Result<(), Hy4ModelError> {
        let num_lanes = lanes.len();
        let any_sparse = self.layers[layer_idx]
            .self_attn
            .indexer
            .as_ref()
            .is_some_and(|idxr| {
                lanes
                    .iter()
                    .any(|(s, _)| (s.pos / DSA_POOL_RATIO) > idxr.top_pools)
            });
        let normed_fused =
            self.encode_attention_batched_pre(enc, ws, layer_idx, num_lanes, any_sparse)?;
        for (b, (sess, _)) in lanes.iter_mut().enumerate() {
            self.encode_attention_per_lane_slice(
                enc,
                ws,
                mrope_selector,
                sess,
                layer_idx,
                b,
                1,
                lane_mrope_meta[b],
                None,
                attn_scale,
            )?;
        }
        self.encode_attention_batched_post(enc, ws, layer_idx, num_lanes, normed_fused)
    }

    /// Multi-lane speculative Tree-8 verification attention across `lanes` (`total_rows` batched
    /// trunk projections + per-lane Tree-8 / chain slice attention).
    #[allow(clippy::too_many_arguments)]
    fn encode_attention_multi_lane_verify(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        mrope_selector: &Buffer,
        lanes: &mut [Hy4VerifyLane<'_>],
        lane_specs: &[(usize, usize, Option<MlaTreeSpec>)],
        lane_mrope_meta: &[Option<(usize, usize, usize)>],
        layer_idx: usize,
        total_rows: usize,
        attn_scale: f32,
    ) -> Result<(), Hy4ModelError> {
        let any_sparse = self.layers[layer_idx]
            .self_attn
            .indexer
            .as_ref()
            .is_some_and(|idxr| {
                lanes
                    .iter()
                    .zip(lane_specs.iter())
                    .any(|(l, &(_, n, tree))| {
                        let max_grp = match tree {
                            Some(ts) => (l.session.pos + ts.max_depth()) / DSA_POOL_RATIO,
                            None => (l.session.pos + n - 1) / DSA_POOL_RATIO,
                        };
                        max_grp > idxr.top_pools
                    })
            });
        let normed_fused =
            self.encode_attention_batched_pre(enc, ws, layer_idx, total_rows, any_sparse)?;
        for (li, lane) in lanes.iter_mut().enumerate() {
            let (row_off, n, tree) = lane_specs[li];
            self.encode_attention_per_lane_slice(
                enc,
                ws,
                mrope_selector,
                lane.session,
                layer_idx,
                row_off,
                n,
                lane_mrope_meta[li],
                tree,
                attn_scale,
            )?;
        }
        self.encode_attention_batched_post(enc, ws, layer_idx, total_rows, normed_fused)
    }

    fn encode_swiglu_mul(
        enc: &Encoder<'_>,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        elements: usize,
    ) -> Result<(), GpuError> {
        enc.bind(0, gate);
        enc.bind(1, up);
        enc.bind(2, out);
        enc.dispatch_1d(SWIGLU_MUL_KERNEL, elements)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mlp_sublayer<'a>(
        &self,
        device: &'a Device,
        enc: &mut Encoder<'a>,
        ws: &Hy4ForwardWorkspace,
        moe_stream: &mut Option<Hy4MoeStreamState>,
        layer_idx: usize,
        batch: usize,
        step_phase: StepPhase,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;

        let mut shared_gate_up_done = false;
        let streamed_pool_idx = match &self.layers[layer_idx].mlp {
            GpuMlp::Dense(dense) => {
                let mut dense_gu_done = false;
                if use_apple8_q8_skinny_f16(enc, batch) {
                    if let (Some((pg, sg, bg, og, kg)), Some((pu, su, bu, ou, ku))) = (
                        dense.gate_proj.as_q8_skinny_f16_parts(),
                        dense.up_proj.as_q8_skinny_f16_parts(),
                    ) {
                        if kg == ku {
                            encode_skinny_f32_to_f16_rowsums(
                                enc,
                                batch,
                                kg,
                                &ws.normed,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                            )?;
                            if og <= 4096 && ou <= 4096 {
                                encode_q8_matmul_skinny_f16_fused2(
                                    enc,
                                    batch,
                                    og,
                                    ou,
                                    kg,
                                    &ws.act_half,
                                    &ws.skinny_row_sums,
                                    pg,
                                    sg,
                                    bg,
                                    &ws.dense_gate,
                                    pu,
                                    su,
                                    bu,
                                    &ws.dense_up,
                                )?;
                            } else {
                                encode_q8_matmul_skinny_f16(
                                    enc,
                                    batch,
                                    og,
                                    kg,
                                    &ws.act_half,
                                    &ws.skinny_row_sums,
                                    pg,
                                    sg,
                                    bg,
                                    Some(&ws.q8_ks4_partials),
                                    &ws.dense_gate,
                                )?;
                                encode_q8_matmul_skinny_f16(
                                    enc,
                                    batch,
                                    ou,
                                    ku,
                                    &ws.act_half,
                                    &ws.skinny_row_sums,
                                    pu,
                                    su,
                                    bu,
                                    Some(&ws.q8_ks4_partials),
                                    &ws.dense_up,
                                )?;
                            }
                            dense_gu_done = true;
                        }
                    }
                }
                if !dense_gu_done {
                    dense
                        .gate_proj
                        .encode_with_ws(enc, batch, &ws.normed, &ws.dense_gate, ws)?;
                    dense
                        .up_proj
                        .encode_with_ws(enc, batch, &ws.normed, &ws.dense_up, ws)?;
                }
                if use_apple8_q8_skinny_f16(enc, batch) {
                    if let Some((pd, sd, bd, od, kd)) = dense.down_proj.as_q8_skinny_f16_parts() {
                        encode_swiglu_f32_to_f16_rowsums(
                            enc,
                            batch,
                            kd,
                            &ws.dense_gate,
                            &ws.dense_up,
                            &ws.act_half,
                            &ws.skinny_row_sums,
                        )?;
                        encode_q8_matmul_skinny_f16(
                            enc,
                            batch,
                            od,
                            kd,
                            &ws.act_half,
                            &ws.skinny_row_sums,
                            pd,
                            sd,
                            bd,
                            Some(&ws.q8_ks4_partials),
                            &ws.sub_raw,
                        )?;
                    } else {
                        Self::encode_swiglu_mul(
                            enc,
                            &ws.dense_gate,
                            &ws.dense_up,
                            &ws.dense_act,
                            batch * dense.intermediate_size,
                        )?;
                        dense.down_proj.encode_with_ws(
                            enc,
                            batch,
                            &ws.dense_act,
                            &ws.sub_raw,
                            ws,
                        )?;
                    }
                } else {
                    Self::encode_swiglu_mul(
                        enc,
                        &ws.dense_gate,
                        &ws.dense_up,
                        &ws.dense_act,
                        batch * dense.intermediate_size,
                    )?;
                    dense
                        .down_proj
                        .encode_with_ws(enc, batch, &ws.dense_act, &ws.sub_raw, ws)?;
                }
                if let Some(pn) = &dense.post_norm {
                    encode_rmsnorm(enc, &ws.sub_raw, pn, &ws.sub_out, h, batch, rms_eps)?;
                } else {
                    encode_copy_f32(enc, &ws.sub_raw, &ws.sub_out, batch * h)?;
                }
                return Ok(());
            }
            GpuMlp::LatentMoe(moe) => {
                let is_layer_promoted = match &moe.experts {
                    GpuExpertsBackend::Streamed { pool_layer_idx }
                    | GpuExpertsBackend::GgmlStreamed { pool_layer_idx, .. } => moe_stream
                        .as_ref()
                        .is_some_and(|st| st.promoted_resident[*pool_layer_idx]),
                    GpuExpertsBackend::Resident { .. } | GpuExpertsBackend::GgmlResident { .. } => {
                        false
                    }
                };
                moe.gate
                    .encode_router_f32(enc, batch, &ws.normed, &ws.router_logits)?;
                let is_ggml_moe = matches!(
                    moe.experts,
                    GpuExpertsBackend::GgmlResident { .. } | GpuExpertsBackend::GgmlStreamed { .. }
                );
                let use_fused_indirect = !is_ggml_moe
                    && (matches!(moe.experts, GpuExpertsBackend::Resident { .. })
                        || is_layer_promoted)
                    && batch <= MAX_MOE_INDIRECT_GEMV_TOKENS;
                if !use_fused_indirect {
                    encode_moe_route_topk(
                        enc,
                        &ws.router_logits,
                        moe.bias.as_ref(),
                        &ws.moe_ws.topk_ids,
                        &ws.moe_ws.topk_weights,
                        batch,
                        tc.n_routed_experts,
                        tc.num_experts_per_tok,
                        self.moe_scoring,
                        tc.routed_scaling_factor,
                        tc.norm_topk_prob,
                    )?;
                }
                let mut routed_down_done = false;
                if use_apple8_q8_skinny_f16(enc, batch) {
                    if let (
                        Some((prd, srd, brd, ord, krd)),
                        Some((psg, ssg, bsg, osg, ksg)),
                        Some((psu, ssu, bsu, osu, ksu)),
                    ) = (
                        moe.routed_down.as_q8_skinny_f16_parts(),
                        moe.shared_experts
                            .as_ref()
                            .and_then(|sh| sh.gate_proj.as_q8_skinny_f16_parts()),
                        moe.shared_experts
                            .as_ref()
                            .and_then(|sh| sh.up_proj.as_q8_skinny_f16_parts()),
                    ) {
                        if krd == ksg && krd == ksu && ord <= 4096 && osg <= 4096 && osu <= 4096 {
                            encode_skinny_f32_to_f16_rowsums(
                                enc,
                                batch,
                                krd,
                                &ws.normed,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                            )?;
                            encode_q8_matmul_skinny_f16_fused3(
                                enc,
                                batch,
                                ord,
                                osg,
                                osu,
                                krd,
                                &ws.act_half,
                                &ws.skinny_row_sums,
                                prd,
                                srd,
                                brd,
                                &ws.latent_z,
                                psg,
                                ssg,
                                bsg,
                                &ws.shared_gate,
                                psu,
                                ssu,
                                bsu,
                                &ws.shared_up,
                            )?;
                            routed_down_done = true;
                            shared_gate_up_done = true;
                        }
                    }
                }
                if !routed_down_done {
                    moe.routed_down
                        .encode_with_ws(enc, batch, &ws.normed, &ws.latent_z, ws)?;
                }

                let latent_dim = tc.latent_expert_dim();
                let moe_inter = tc.moe_intermediate_size;
                match &moe.experts {
                    GpuExpertsBackend::GgmlResident { gate, up, down } => {
                        encode_ggml_moe(
                            enc,
                            None,
                            &ws.latent_z,
                            gate.as_slice(),
                            up.as_slice(),
                            down.as_slice(),
                            &ws.moe_ws,
                            batch,
                            tc.n_routed_experts,
                            tc.num_experts_per_tok,
                            latent_dim,
                            moe_inter,
                            self.moe_activation,
                            MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                        )?;
                        None
                    }
                    GpuExpertsBackend::GgmlStreamed {
                        pool_layer_idx,
                        gate_up_format,
                        down_format,
                        gate_slot_stride,
                        up_slot_stride,
                        down_slot_stride,
                        gate_row_stride,
                        down_row_stride,
                    } if is_layer_promoted => {
                        let st = moe_stream.as_ref().expect("promoted layer has moe_stream");
                        let lp = st.pool.layer(*pool_layer_idx).ok_or_else(|| {
                            Hy4ModelError::InvalidState("missing MoE layer pool".to_string())
                        })?;
                        let (gate_buf, up_buf, down_buf) = lp.raw_split_buffers()?;
                        let gate_slice = GgmlMoeWeightSlice {
                            buffer: gate_buf,
                            format: *gate_up_format,
                            base_byte_offset: 0,
                            expert_stride_bytes: *gate_slot_stride,
                            row_stride_bytes: *gate_row_stride,
                        };
                        let up_slice = GgmlMoeWeightSlice {
                            buffer: up_buf,
                            format: *gate_up_format,
                            base_byte_offset: 0,
                            expert_stride_bytes: *up_slot_stride,
                            row_stride_bytes: *gate_row_stride,
                        };
                        let down_slice = GgmlMoeWeightSlice {
                            buffer: down_buf,
                            format: *down_format,
                            base_byte_offset: 0,
                            expert_stride_bytes: *down_slot_stride,
                            row_stride_bytes: *down_row_stride,
                        };
                        encode_ggml_moe(
                            enc,
                            None,
                            &ws.latent_z,
                            gate_slice,
                            up_slice,
                            down_slice,
                            &ws.moe_ws,
                            batch,
                            tc.n_routed_experts,
                            tc.num_experts_per_tok,
                            latent_dim,
                            moe_inter,
                            self.moe_activation,
                            MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                        )?;
                        None
                    }
                    GpuExpertsBackend::GgmlStreamed { pool_layer_idx, .. } => Some(*pool_layer_idx),
                    GpuExpertsBackend::Resident { .. } | GpuExpertsBackend::Streamed { .. } => {
                        let direct_views = match &moe.experts {
                            GpuExpertsBackend::Resident { w13, w2 } => {
                                Some((w13.as_view(), w2.as_view()))
                            }
                            GpuExpertsBackend::Streamed { pool_layer_idx } if is_layer_promoted => {
                                moe_stream.as_ref().and_then(|st| {
                                    let lp = st.pool.layer(*pool_layer_idx)?;
                                    Some((lp.w13_view(), lp.w2_view()))
                                })
                            }
                            GpuExpertsBackend::Streamed { .. } => None,
                            _ => unreachable!(),
                        };
                        match (&moe.experts, direct_views) {
                            (_, Some((w13_view, w2_view))) => {
                                if use_fused_indirect {
                                    encode_moe_route_and_indirect_gemv_with_epilogue(
                                        enc,
                                        &ws.router_logits,
                                        moe.bias.as_ref(),
                                        self.moe_scoring,
                                        tc.routed_scaling_factor,
                                        tc.norm_topk_prob,
                                        &ws.latent_z,
                                        w13_view,
                                        w2_view,
                                        &ws.moe_ws,
                                        batch,
                                        tc.n_routed_experts,
                                        tc.num_experts_per_tok,
                                        latent_dim,
                                        moe_inter,
                                        self.moe_activation,
                                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                                    )?;
                                } else if let Some(ts) = &ws.moe_tensor_scratch {
                                    encode_moe_bucketed_gemm_tensor_with_epilogue(
                                        enc,
                                        &ws.latent_z,
                                        w13_view,
                                        w2_view,
                                        &ws.moe_ws,
                                        ts,
                                        batch,
                                        tc.n_routed_experts,
                                        tc.num_experts_per_tok,
                                        latent_dim,
                                        moe_inter,
                                        self.moe_activation,
                                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                                    )?;
                                } else {
                                    encode_moe_bucketed_gemm_with_epilogue(
                                        enc,
                                        &ws.latent_z,
                                        w13_view,
                                        w2_view,
                                        &ws.moe_ws,
                                        batch,
                                        tc.n_routed_experts,
                                        tc.num_experts_per_tok,
                                        latent_dim,
                                        moe_inter,
                                        self.moe_activation,
                                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                                    )?;
                                }
                                None
                            }
                            (GpuExpertsBackend::Streamed { pool_layer_idx }, None) => {
                                Some(*pool_layer_idx)
                            }
                            _ => unreachable!("resident backend always yields direct views"),
                        }
                    }
                }
            }
        };

        if let Some(pool_layer_idx) = streamed_pool_idx {
            self.encode_streamed_moe_waves(
                device,
                enc,
                ws,
                moe_stream,
                layer_idx,
                pool_layer_idx,
                batch,
                step_phase,
            )?;
        }

        let GpuMlp::LatentMoe(moe) = &self.layers[layer_idx].mlp else {
            unreachable!()
        };
        moe.routed_up
            .encode_with_ws(enc, batch, &ws.latent_z_out, &ws.moe_up_out, ws)?;

        if let Some(sh) = &moe.shared_experts {
            if !shared_gate_up_done {
                sh.gate_proj
                    .encode_with_ws(enc, batch, &ws.normed, &ws.shared_gate, ws)?;
                sh.up_proj
                    .encode_with_ws(enc, batch, &ws.normed, &ws.shared_up, ws)?;
            }
            if use_apple8_q8_skinny_f16(enc, batch) {
                if let Some((pd, sd, bd, od, kd)) = sh.down_proj.as_q8_skinny_f16_parts() {
                    encode_swiglu_f32_to_f16_rowsums(
                        enc,
                        batch,
                        kd,
                        &ws.shared_gate,
                        &ws.shared_up,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                    )?;
                    encode_q8_matmul_skinny_f16(
                        enc,
                        batch,
                        od,
                        kd,
                        &ws.act_half,
                        &ws.skinny_row_sums,
                        pd,
                        sd,
                        bd,
                        Some(&ws.q8_ks4_partials),
                        &ws.shared_out,
                    )?;
                } else {
                    Self::encode_swiglu_mul(
                        enc,
                        &ws.shared_gate,
                        &ws.shared_up,
                        &ws.shared_act,
                        batch * sh.intermediate_size,
                    )?;
                    sh.down_proj
                        .encode_with_ws(enc, batch, &ws.shared_act, &ws.shared_out, ws)?;
                }
            } else {
                Self::encode_swiglu_mul(
                    enc,
                    &ws.shared_gate,
                    &ws.shared_up,
                    &ws.shared_act,
                    batch * sh.intermediate_size,
                )?;
                sh.down_proj
                    .encode_with_ws(enc, batch, &ws.shared_act, &ws.shared_out, ws)?;
            }
            encode_add_f32(enc, &ws.moe_up_out, &ws.shared_out, &ws.sub_raw, batch * h)?;
        } else {
            encode_copy_f32(enc, &ws.moe_up_out, &ws.sub_raw, batch * h)?;
        }

        if let Some(cn) = &moe.combine_output_norm {
            encode_rmsnorm(enc, &ws.sub_raw, cn, &ws.sub_out, h, batch, rms_eps)?;
        } else {
            encode_copy_f32(enc, &ws.sub_raw, &ws.sub_out, batch * h)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_streamed_moe_waves<'a>(
        &self,
        device: &'a Device,
        enc: &mut Encoder<'a>,
        ws: &Hy4ForwardWorkspace,
        moe_stream: &mut Option<Hy4MoeStreamState>,
        layer_idx: usize,
        pool_layer_idx: usize,
        batch: usize,
        step_phase: StepPhase,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let num_experts = tc.n_routed_experts;
        let top_k = tc.num_experts_per_tok;
        let latent_dim = tc.latent_expert_dim();
        let moe_inter = tc.moe_intermediate_size;
        let total_assign = batch * top_k;

        let st = moe_stream
            .as_mut()
            .ok_or_else(|| Hy4ModelError::InvalidState("missing Hy4MoeStreamState".to_string()))?;
        if st.poisoned {
            return Err(Hy4ModelError::Gpu(GpuError::Encode(
                "streamed MoE slot pool is poisoned after a failed GPU drain".to_string(),
            )));
        }

        // Optional L -> L+1 prefill router lookahead onto the same router flush
        // (zero extra GPU syncs) using dedicated `MoeStreamWorkspace` lookahead scratch.
        let is_prefill_scan = matches!(
            step_phase,
            StepPhase::IntermediatePrefillScan | StepPhase::FinalPrefillChunk
        );
        let lookahead_next = if is_prefill_scan
            && batch > MAX_MOE_INDIRECT_GEMV_TOKENS
            && !st.is_pread
            && st.pending_prefetch.is_none()
            && st.lookahead_enabled
        {
            self.layers[(layer_idx + 1)..]
                .iter()
                .enumerate()
                .find_map(|(offset, lyr)| match &lyr.mlp {
                    GpuMlp::LatentMoe(next_moe) => match next_moe.experts {
                        GpuExpertsBackend::Streamed {
                            pool_layer_idx: next_pool_idx,
                        } if next_pool_idx != pool_layer_idx
                            && !st.promoted_resident[next_pool_idx]
                            && !st.caches[next_pool_idx].is_fully_resident()
                            && !st.disk_index[next_pool_idx].w13_is_split =>
                        {
                            Some((layer_idx + 1 + offset, next_pool_idx, next_moe))
                        }
                        _ => None,
                    },
                    _ => None,
                })
        } else {
            None
        };
        let lookahead_ids_buf = if let Some((_, next_pool_idx, next_moe)) = lookahead_next {
            let (la_logits, la_ids, la_weights) =
                st.stream_ws.ensure_lookahead_scratch(device, num_experts)?;
            let la_logits = la_logits.clone();
            let la_ids = la_ids.clone();
            let la_weights = la_weights.clone();
            next_moe
                .gate
                .encode_router_f32(enc, batch, &ws.normed, &la_logits)?;
            encode_moe_route_topk(
                enc,
                &la_logits,
                next_moe.bias.as_ref(),
                &la_ids,
                &la_weights,
                batch,
                num_experts,
                top_k,
                self.moe_scoring,
                tc.routed_scaling_factor,
                tc.norm_topk_prob,
            )?;
            Some((next_pool_idx, la_ids))
        } else {
            None
        };

        let stats_enabled = st.stats_enabled;
        let t_router_drain = stats_enabled.then(Instant::now);

        // Commit router + latent_down (+ optional L+1 lookahead router) so
        // `topk_ids` can be read on host for LRU wave planning.
        let flush_start = Instant::now();
        enc.flush_and_wait()?;
        let flush_elapsed = flush_start.elapsed().as_secs_f64();
        if let Some(t0) = t_router_drain {
            st.step_stats.router_drain_ns += t0.elapsed().as_nanos() as u64;
        }
        if batch > MAX_MOE_INDIRECT_GEMV_TOKENS
            && layer_idx > 0
            && flush_elapsed.is_finite()
            && flush_elapsed > 0.0
        {
            st.gpu_wave_ewma_secs = 0.8 * st.gpu_wave_ewma_secs + 0.2 * flush_elapsed;
        }

        // Drain any pending prefetch before planning waves for this layer.
        if let Err(err) = st.drain_pending_prefetch() {
            st.release_all_pins_after_drain();
            return Err(err);
        }

        // Issue async L -> L+1 lookahead DMA while current layer computes.
        if let Some((next_pool_idx, ref la_ids)) = lookahead_ids_buf {
            st.lookahead_topk_scratch.clear();
            st.lookahead_topk_scratch.reserve(total_assign);
            let raw_la = &la_ids.as_bytes()[..total_assign * 4];
            for c in raw_la.as_chunks::<4>().0 {
                st.lookahead_topk_scratch.push(u32::from_le_bytes(*c));
            }
            let done_ep = st.pool.fence().completed_epoch();
            st.caches[next_pool_idx].advance_completed_epoch(done_ep);
            let bytes_per_exp = st.disk_index[next_pool_idx].bytes_per_expert.max(1) as f64;
            const NVME_SHADOW_BW_BYTES_PER_SEC: f64 = 4.0 * 1024.0 * 1024.0 * 1024.0;
            let k_shadow = ((st.gpu_wave_ewma_secs * NVME_SHADOW_BW_BYTES_PER_SEC) / bytes_per_exp)
                .floor() as usize;
            let k_prefetch =
                k_shadow.clamp(1, st.caches[next_pool_idx].slot_count().min(total_assign));
            let claim = {
                let Hy4MoeStreamState {
                    ref mut caches,
                    ref lookahead_topk_scratch,
                    ..
                } = *st;
                caches[next_pool_idx].claim_lookahead_probation(lookahead_topk_scratch, k_prefetch)
            };
            if !claim.is_empty() {
                let prefetch_res: Result<IoSubmission, Hy4ModelError> = (|| {
                    #[cfg(test)]
                    st.maybe_inject_io_fault()?;
                    let layer_meta = &st.disk_index[next_pool_idx];
                    let next_pool = st.pool.layer(next_pool_idx).ok_or_else(|| {
                        Hy4ModelError::InvalidState(format!(
                            "missing MoE layer pool for lookahead layer {next_pool_idx}"
                        ))
                    })?;
                    let mut ops = Vec::with_capacity(claim.len() * 6);
                    for &(eid, dst_slot) in claim.loads() {
                        if let ExpertW13Spans::Fused(w13_sp) =
                            layer_meta.expert_w13(eid as usize)?
                        {
                            push_weight_span_ops(
                                &mut ops,
                                w13_sp,
                                next_pool.w13_slot_target(dst_slot as usize)?,
                            )?;
                        }
                        let w2_sp = layer_meta.expert_w2(eid as usize)?;
                        push_weight_span_ops(
                            &mut ops,
                            w2_sp,
                            next_pool.w2_slot_target(dst_slot as usize)?,
                        )?;
                    }
                    Ok(st.transport.submit_batch(&ops, None, None)?)
                })();
                match prefetch_res {
                    Ok(submission) => {
                        st.pending_prefetch = Some(Hy4PendingPrefetch {
                            layer_idx: next_pool_idx,
                            submission,
                            loads: claim.loads,
                        });
                    }
                    Err(err) => {
                        st.caches[next_pool_idx].rollback_unverified_pairs(claim.loads());
                        st.release_all_pins_after_drain();
                        return Err(err);
                    }
                }
            }
        }

        st.topk_scratch.clear();
        let raw_ids = &ws.moe_ws.topk_ids.as_bytes()[..total_assign * 4];
        for c in raw_ids.as_chunks::<4>().0 {
            st.topk_scratch.push(u32::from_le_bytes(*c));
        }

        let slot_count = st.caches[pool_layer_idx].slot_count();
        let done_epoch = st.pool.fence().completed_epoch();
        st.caches[pool_layer_idx].advance_completed_epoch(done_epoch);
        let start_epoch = st.pool.fence_mut().next_epoch();
        let waves = {
            let Hy4MoeStreamState {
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
        let is_100pct_hit = waves.len() == 1
            && waves[0].loads.iter().all(|&(load_eid, _)| {
                waves[0]
                    .active_pairs
                    .binary_search_by_key(&load_eid, |&(act_eid, _)| act_eid)
                    .is_err()
            });
        if st.stats_enabled {
            st.step_stats.layer_calls += 1;
            st.step_stats.waves_total += waves.len() as u64;
            if is_prefill_scan {
                st.step_stats.prefill_scan_layers += 1;
            }
            if is_100pct_hit {
                st.step_stats.full_hit_layers += 1;
                st.step_stats.hit_experts += waves[0].active_pairs.len() as u64;
            } else {
                for w in &waves {
                    if w.loads.is_empty() {
                        st.step_stats.hit_experts += w.active_pairs.len() as u64;
                    } else {
                        st.step_stats.miss_experts += w.loads.len() as u64;
                        if w.requires_fence_before_load {
                            st.step_stats.fence_waits += 1;
                        }
                    }
                }
            }
        }

        let is_gguf_raw_split = !st.gguf_disk_index.is_empty();
        let w13_is_split = !is_gguf_raw_split && st.disk_index[pool_layer_idx].w13_is_split;

        // Fast 100%-hit single-wave path: every active expert in `waves[0]` is
        // already resident; any entries in `waves[0].loads` are strictly unused
        // piggybacked Identity-Slot tail experts overlapped with the GPU wave.
        if is_100pct_hit {
            let tail_loads = &waves[0].loads;
            let tail_wait_epoch = if waves[0].requires_fence_before_load {
                waves[0].wait_epoch
            } else {
                0
            };
            let staging_cap = st
                .pool
                .staging()
                .map_or(0, MoeSplitStagingBuffer::capacity_experts);
            let first_split_n = if w13_is_split {
                tail_loads.len().min(staging_cap)
            } else {
                0
            };
            let mut split_geom = (0usize, 0usize, 0usize);
            let mut tail_io_sub: Option<IoSubmission> = None;

            if !tail_loads.is_empty() && !st.is_pread {
                let submit_res = (|| -> Result<IoSubmission, Hy4ModelError> {
                    #[cfg(test)]
                    st.maybe_inject_io_fault()?;
                    let layer_pool = st.pool.layer(pool_layer_idx).ok_or_else(|| {
                        Hy4ModelError::InvalidState("missing MoE layer pool".to_string())
                    })?;
                    let wait = st.pool.fence().io_wait_fence(tail_wait_epoch);
                    if is_gguf_raw_split {
                        let gidx = &st.gguf_disk_index[pool_layer_idx];
                        let mut ops = Vec::with_capacity(tail_loads.len() * 3);
                        for &(eid, dst_slot) in tail_loads {
                            push_gguf_raw_split_ops(
                                &mut ops,
                                gidx,
                                eid as usize,
                                layer_pool,
                                dst_slot as usize,
                            )?;
                        }
                        return Ok(st.transport.submit_batch(&ops, wait, None)?);
                    }
                    let layer_meta = &st.disk_index[pool_layer_idx];
                    let staging_opt = st.pool.staging();
                    let mut ops = Vec::with_capacity(tail_loads.len() * 9);
                    for (i, &(eid, dst_slot)) in tail_loads.iter().enumerate() {
                        let w2_sp = layer_meta.expert_w2(eid as usize)?;
                        push_weight_span_ops(
                            &mut ops,
                            w2_sp,
                            layer_pool.w2_slot_target(dst_slot as usize)?,
                        )?;
                        match layer_meta.expert_w13(eid as usize)? {
                            ExpertW13Spans::Fused(w13_sp) => {
                                push_weight_span_ops(
                                    &mut ops,
                                    w13_sp,
                                    layer_pool.w13_slot_target(dst_slot as usize)?,
                                )?;
                            }
                            ExpertW13Spans::Split {
                                gate,
                                up,
                                half_rows,
                                packed_row_bytes,
                                sb_row_bytes,
                            } => {
                                split_geom = (half_rows, packed_row_bytes, sb_row_bytes);
                                if i < first_split_n {
                                    let staging = staging_opt.ok_or_else(|| {
                                        GpuError::Encode("missing MoeSplitStagingBuffer".into())
                                    })?;
                                    let offsets = staging.expert_staging_offsets(
                                        first_split_n,
                                        i,
                                        half_rows,
                                        packed_row_bytes,
                                        sb_row_bytes,
                                    )?;
                                    push_split_staging_ops(
                                        &mut ops,
                                        staging.staging_buffer(),
                                        gate,
                                        up,
                                        offsets,
                                    )?;
                                }
                            }
                        }
                    }
                    Ok(st.transport.submit_batch(&ops, wait, None)?)
                })();
                match submit_res {
                    Ok(sub) => tail_io_sub = Some(sub),
                    Err(err) => {
                        st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                        return Err(err);
                    }
                }
            }

            let wave0_res: Result<(), Hy4ModelError> = (|| {
                let (slot_ids, _wave_assign) =
                    waves[0].remap_topk_ids(&st.topk_scratch, num_experts);
                let mut topk_buf = ws.moe_ws.topk_ids.clone();
                topk_buf.write_u32(&slot_ids)?;

                let layer_pool = st.pool.layer(pool_layer_idx).ok_or_else(|| {
                    Hy4ModelError::InvalidState("missing MoE layer pool".to_string())
                })?;
                if is_gguf_raw_split {
                    let gidx = &st.gguf_disk_index[pool_layer_idx];
                    let (gate_buf, up_buf, down_buf) = layer_pool.raw_split_buffers()?;
                    encode_ggml_moe(
                        enc,
                        None,
                        &ws.latent_z,
                        GgmlMoeWeightSlice {
                            buffer: gate_buf,
                            format: gidx.gate_up_format,
                            base_byte_offset: 0,
                            expert_stride_bytes: gidx.gate_slot_stride as u64,
                            row_stride_bytes: gidx.gate_row_stride_bytes,
                        },
                        GgmlMoeWeightSlice {
                            buffer: up_buf,
                            format: gidx.gate_up_format,
                            base_byte_offset: 0,
                            expert_stride_bytes: gidx.up_slot_stride as u64,
                            row_stride_bytes: gidx.up_row_stride_bytes,
                        },
                        GgmlMoeWeightSlice {
                            buffer: down_buf,
                            format: gidx.down_format,
                            base_byte_offset: 0,
                            expert_stride_bytes: gidx.down_slot_stride as u64,
                            row_stride_bytes: gidx.down_row_stride_bytes,
                        },
                        &ws.moe_ws,
                        batch,
                        slot_count,
                        top_k,
                        latent_dim,
                        moe_inter,
                        self.moe_activation,
                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                    )?;
                } else if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                    encode_moe_indirect_gemv_with_epilogue(
                        enc,
                        &ws.latent_z,
                        layer_pool.w13_view(),
                        layer_pool.w2_view(),
                        &ws.moe_ws,
                        batch,
                        slot_count,
                        top_k,
                        latent_dim,
                        moe_inter,
                        self.moe_activation,
                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                    )?;
                } else if let Some(ts) = &ws.moe_tensor_scratch {
                    encode_moe_bucketed_gemm_tensor_with_options(
                        enc,
                        &ws.latent_z,
                        None,
                        layer_pool.w13_view(),
                        layer_pool.w2_view(),
                        &ws.moe_ws,
                        ts,
                        batch,
                        slot_count,
                        top_k,
                        latent_dim,
                        moe_inter,
                        self.moe_activation,
                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                        MoeTensorDispatchOptions {
                            logical_num_experts: Some(num_experts),
                            allow_only_m16_up_to_63: false,
                            chained_counters: None,
                        },
                    )?;
                } else {
                    encode_moe_bucketed_gemm_with_epilogue(
                        enc,
                        &ws.latent_z,
                        layer_pool.w13_view(),
                        layer_pool.w2_view(),
                        &ws.moe_ws,
                        batch,
                        slot_count,
                        top_k,
                        latent_dim,
                        moe_inter,
                        self.moe_activation,
                        MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
                    )?;
                }
                st.pool.fence().signal_gpu_epoch(enc, waves[0].wave_epoch)?;
                Ok(())
            })();

            if let Err(err) = wave0_res {
                if let Some(sub) = tail_io_sub.take() {
                    if let Err(io_err) = sub.wait_until_completed() {
                        metal::log_warn!(
                            metal::log::LogDomain::Metal,
                            model = crate::MODEL_TYPE,
                            "tail-expert DMA wait failed during wave-0 error cleanup (layer {layer_idx}): {io_err}"
                        );
                    }
                }
                if !tail_loads.is_empty() {
                    st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                }
                return Err(err);
            }

            if !tail_loads.is_empty() {
                let tail_res: Result<(), Hy4ModelError> = if let Some(sub) = tail_io_sub.take() {
                    sub.wait_until_completed()
                        .map_err(Hy4ModelError::from)
                        .and_then(|()| {
                            if w13_is_split && first_split_n > 0 {
                                let (half_rows, packed_row_bytes, sb_row_bytes) = split_geom;
                                let first_slots: Vec<u32> = tail_loads[..first_split_n]
                                    .iter()
                                    .map(|&(_, s)| s)
                                    .collect();
                                st.pool
                                    .staging_mut()
                                    .expect("checked above")
                                    .write_dst_slots(&first_slots)?;
                                {
                                    let layer_pool =
                                        st.pool.layer(pool_layer_idx).expect("checked above");
                                    let staging = st.pool.staging().expect("checked above");
                                    staging.encode_interleave_into_pool(
                                        enc,
                                        layer_pool,
                                        first_split_n,
                                        half_rows,
                                        packed_row_bytes,
                                        sb_row_bytes,
                                    )?;
                                }
                                if tail_loads.len() > first_split_n {
                                    for chunk in
                                        tail_loads[first_split_n..].chunks(staging_cap.max(1))
                                    {
                                        enc.flush_and_wait()?;
                                        #[cfg(test)]
                                        st.maybe_inject_io_fault()?;
                                        let layer_meta = &st.disk_index[pool_layer_idx];
                                        let staging = st.pool.staging().expect("checked above");
                                        let mut ops = Vec::with_capacity(chunk.len() * 6);
                                        for (ci, &(eid, _)) in chunk.iter().enumerate() {
                                            let ExpertW13Spans::Split { gate, up, .. } =
                                                layer_meta.expert_w13(eid as usize)?
                                            else {
                                                unreachable!("split checkpoint")
                                            };
                                            let offsets = staging.expert_staging_offsets(
                                                chunk.len(),
                                                ci,
                                                half_rows,
                                                packed_row_bytes,
                                                sb_row_bytes,
                                            )?;
                                            push_split_staging_ops(
                                                &mut ops,
                                                staging.staging_buffer(),
                                                gate,
                                                up,
                                                offsets,
                                            )?;
                                        }
                                        st.transport
                                            .submit_batch(&ops, None, None)?
                                            .wait_until_completed()?;
                                        let chunk_slots: Vec<u32> =
                                            chunk.iter().map(|&(_, s)| s).collect();
                                        st.pool
                                            .staging_mut()
                                            .expect("checked above")
                                            .write_dst_slots(&chunk_slots)?;
                                        let layer_pool =
                                            st.pool.layer(pool_layer_idx).expect("checked above");
                                        let staging = st.pool.staging().expect("checked above");
                                        staging.encode_interleave_into_pool(
                                            enc,
                                            layer_pool,
                                            chunk.len(),
                                            half_rows,
                                            packed_row_bytes,
                                            sb_row_bytes,
                                        )?;
                                    }
                                }
                            }
                            Ok(())
                        })
                } else {
                    if tail_wait_epoch > 0 && st.pool.fence().completed_epoch() < tail_wait_epoch {
                        enc.flush_and_wait()?;
                    }
                    let mut split_in_flight = false;
                    let mut last_interleave = 0u64;
                    load_hy4_wave_misses(
                        enc,
                        st,
                        pool_layer_idx,
                        tail_loads,
                        0,
                        waves[0].wave_epoch,
                        &mut split_in_flight,
                        &mut last_interleave,
                    )
                };
                if let Err(err) = tail_res {
                    st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                    return Err(err);
                }
            }

            st.try_promote_layer(device, pool_layer_idx);
            return Ok(());
        }

        let mut split_staging_in_flight = false;
        let mut last_interleave_epoch = 0u64;
        let mut expert_y_bf16 = false;

        for (wave_idx, wave) in waves.iter().enumerate() {
            let mut required_gpu_epoch = 0u64;
            if wave.requires_fence_before_load {
                required_gpu_epoch = required_gpu_epoch.max(wave.wait_epoch);
            }
            if wave_idx >= 2 {
                required_gpu_epoch = required_gpu_epoch.max(waves[wave_idx - 2].wave_epoch);
            }
            if !wave.loads.is_empty() && w13_is_split && !st.is_pread && split_staging_in_flight {
                required_gpu_epoch = required_gpu_epoch.max(last_interleave_epoch);
            }
            if required_gpu_epoch > 0 && st.pool.fence().completed_epoch() < required_gpu_epoch {
                if st.is_pread || split_staging_in_flight || wave_idx >= 2 {
                    enc.flush_and_wait()?;
                    let done = st.pool.fence().completed_epoch().max(required_gpu_epoch);
                    st.caches[pool_layer_idx].advance_completed_epoch(done);
                    split_staging_in_flight = false;
                } else {
                    // Non-pread hardware-fenced pipelining: commit GPU commands so
                    // `MetalIoTransport::submit_batch` waits directly on `IoWaitFence`.
                    enc.flush_command_buffer()?;
                }
            }

            if !wave.loads.is_empty() {
                let wait_ep = if !st.is_pread && wave.requires_fence_before_load {
                    wave.wait_epoch
                } else {
                    0
                };
                if let Err(err) = load_hy4_wave_misses(
                    enc,
                    st,
                    pool_layer_idx,
                    &wave.loads,
                    wait_ep,
                    wave.wave_epoch,
                    &mut split_staging_in_flight,
                    &mut last_interleave_epoch,
                ) {
                    let _ = enc.flush_and_wait();
                    st.reset_layer_cache_on_io_error(pool_layer_idx);
                    st.release_all_pins_after_drain();
                    return Err(err);
                }
            }

            let (w_slots, w_assign) = wave.remap_topk_ids(&st.topk_scratch, num_experts);
            st.stream_ws.write_wave_topk_ids(wave_idx, &w_slots)?;
            let layer_pool = st
                .pool
                .layer(pool_layer_idx)
                .ok_or_else(|| Hy4ModelError::InvalidState("missing MoE layer pool".to_string()))?;
            let ey = if is_gguf_raw_split {
                let gidx = &st.gguf_disk_index[pool_layer_idx];
                let (gate_buf, up_buf, down_buf) = layer_pool.raw_split_buffers()?;
                encode_ggml_moe_wave(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.latent_z,
                    GgmlMoeWeightSlice {
                        buffer: gate_buf,
                        format: gidx.gate_up_format,
                        base_byte_offset: 0,
                        expert_stride_bytes: gidx.gate_slot_stride as u64,
                        row_stride_bytes: gidx.gate_row_stride_bytes,
                    },
                    GgmlMoeWeightSlice {
                        buffer: up_buf,
                        format: gidx.gate_up_format,
                        base_byte_offset: 0,
                        expert_stride_bytes: gidx.up_slot_stride as u64,
                        row_stride_bytes: gidx.up_row_stride_bytes,
                    },
                    GgmlMoeWeightSlice {
                        buffer: down_buf,
                        format: gidx.down_format,
                        base_byte_offset: 0,
                        expert_stride_bytes: gidx.down_slot_stride as u64,
                        row_stride_bytes: gidx.down_row_stride_bytes,
                    },
                    &ws.moe_ws,
                    batch,
                    slot_count,
                    top_k,
                    w_assign,
                    latent_dim,
                    moe_inter,
                    self.moe_activation,
                )?;
                false
            } else if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                encode_moe_indirect_gemv_wave(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.latent_z,
                    layer_pool.w13_view(),
                    layer_pool.w2_view(),
                    &ws.moe_ws,
                    batch,
                    slot_count,
                    top_k,
                    w_assign,
                    latent_dim,
                    moe_inter,
                    self.moe_activation,
                )?
            } else if let Some(ts) = &ws.moe_tensor_scratch {
                encode_moe_bucketed_gemm_tensor_wave_with_options(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.latent_z,
                    None,
                    layer_pool.w13_view(),
                    layer_pool.w2_view(),
                    &ws.moe_ws,
                    ts,
                    batch,
                    slot_count,
                    top_k,
                    w_assign,
                    latent_dim,
                    moe_inter,
                    self.moe_activation,
                    MoeTensorDispatchOptions {
                        logical_num_experts: Some(num_experts),
                        allow_only_m16_up_to_63: false,
                        chained_counters: None,
                    },
                )?
            } else {
                encode_moe_bucketed_gemm_wave(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.latent_z,
                    layer_pool.w13_view(),
                    layer_pool.w2_view(),
                    &ws.moe_ws,
                    batch,
                    slot_count,
                    top_k,
                    w_assign,
                    latent_dim,
                    moe_inter,
                    self.moe_activation,
                )?
            };
            expert_y_bf16 = ey;
            if w_assign > 0 {
                st.stream_ws.encode_scatter_wave_y(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.moe_ws.assign_to_grouped,
                    &ws.moe_ws.expert_y,
                    total_assign,
                    latent_dim,
                    ey,
                )?;
            }
            st.pool.fence().signal_gpu_epoch(enc, wave.wave_epoch)?;
        }

        encode_moe_combine_canonical(
            enc,
            &st.stream_ws.wave_expert_y,
            &st.stream_ws.identity_assign_to_grouped,
            batch,
            latent_dim,
            top_k,
            expert_y_bf16,
            MoeCombineEpilogue::PlainOut(&ws.latent_z_out),
        )?;
        st.try_promote_layer(device, pool_layer_idx);
        Ok(())
    }

    fn encode_final_head(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        rows: usize,
        row_offset: usize,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let h = tc.hidden_size;
        if let Some(head) = &self.hc_head {
            let stream_row_bytes = IHC_NUM_STREAMS * h * 4;
            let src_view = ws
                .x_4stream
                .byte_slice(row_offset * stream_row_bytes, rows * stream_row_bytes)?;
            let shape = IhcShape::new(rows, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_magnitude)?;
            encode_ihc_head_reduce(
                enc,
                shape,
                &src_view,
                &head.hc_head_fn,
                &head.hc_head_scale,
                &head.hc_head_base,
                &ws.head_out,
            )?;
            encode_rmsnorm(
                enc,
                &ws.head_out,
                &self.final_norm,
                &ws.final_norm_out,
                h,
                rows,
                tc.rms_norm_eps,
            )?;
        } else {
            let src_view = ws.x_4stream.byte_slice(row_offset * h * 4, rows * h * 4)?;
            encode_rmsnorm(
                enc,
                &src_view,
                &self.final_norm,
                &ws.final_norm_out,
                h,
                rows,
                tc.rms_norm_eps,
            )?;
        }
        self.lm_head
            .encode_with_ws(enc, rows, &ws.final_norm_out, &ws.logits_out, ws)?;
        Ok(())
    }
}

fn cleanup_hy4_stream_on_error(enc: Encoder<'_>, moe_stream: &mut Option<Hy4MoeStreamState>) {
    let gpu_ok = enc.flush_and_wait().is_ok();
    if let Some(st) = moe_stream.as_mut() {
        st.drain_and_rollback_pending_prefetch_on_error();
        if gpu_ok {
            st.release_all_pins_after_drain();
        } else {
            st.poisoned = true;
        }
    }
}

fn finish_hy4_stream_encoder(
    enc: Encoder<'_>,
    moe_stream: &mut Option<Hy4MoeStreamState>,
    batch_rows: usize,
) -> Result<(), Hy4ModelError> {
    if let Err(err) = enc.finish() {
        if let Some(st) = moe_stream.as_mut() {
            st.drain_and_rollback_pending_prefetch_on_error();
            st.poisoned = true;
        }
        return Err(err.into());
    }
    if let Some(st) = moe_stream.as_mut() {
        st.finish_forward_and_release_pins(batch_rows);
    }
    Ok(())
}

fn push_gguf_raw_split_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    gidx: &GgufLayerExpertDiskIndex,
    eid: usize,
    layer_pool: &'a MoeLayerSlotPool,
    dst_slot: usize,
) -> Result<(), Hy4ModelError> {
    let push_raw = |ops: &mut Vec<IoBatchOp<'a>>,
                    span: DiskByteSpan,
                    target: MoeSlotWriteTarget<'a>|
     -> Result<(), Hy4ModelError> {
        let MoeSlotWriteTarget::Dense {
            weight,
            weight_offset,
            weight_bytes,
        } = target
        else {
            return Err(
                GpuError::Encode("GGUF RawSplit expected Dense slot write target".into()).into(),
            );
        };
        if span.byte_len > weight_bytes {
            return Err(GpuError::Encode(format!(
                "GGUF RawSplit span byte_len ({}) > slot stride ({weight_bytes})",
                span.byte_len
            ))
            .into());
        }
        ops.push(IoBatchOp {
            span: ShardReadSpan {
                shard_index: span.shard_index,
                file_offset: span.file_offset,
                byte_len: span.byte_len,
                dst_offset: weight_offset,
            },
            dst: weight,
        });
        Ok(())
    };
    push_raw(
        ops,
        gidx.gate_span(eid)?,
        layer_pool.w13_gate_slot_target(dst_slot)?,
    )?;
    push_raw(
        ops,
        gidx.up_span(eid)?,
        layer_pool.w13_up_slot_target(dst_slot)?,
    )?;
    push_raw(
        ops,
        gidx.down_span(eid)?,
        layer_pool.w2_slot_target(dst_slot)?,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn load_hy4_wave_misses<'a>(
    enc: &mut Encoder<'a>,
    st: &mut Hy4MoeStreamState,
    pool_layer_idx: usize,
    loads: &[(u32, u32)],
    wait_epoch: u64,
    wave_epoch: u64,
    split_staging_in_flight: &mut bool,
    last_interleave_epoch: &mut u64,
) -> Result<(), Hy4ModelError> {
    if loads.is_empty() {
        return Ok(());
    }
    #[cfg(test)]
    st.maybe_inject_io_fault()?;
    let stats_enabled = st.stats_enabled;
    let t_io = stats_enabled.then(Instant::now);
    if !st.gguf_disk_index.is_empty() {
        if stats_enabled {
            let bpe = st.gguf_disk_index[pool_layer_idx].bytes_per_expert as u64;
            st.step_stats.load_bytes += (loads.len() as u64).saturating_mul(bpe);
        }
        let sub = {
            let gidx = &st.gguf_disk_index[pool_layer_idx];
            let layer_pool = st
                .pool
                .layer(pool_layer_idx)
                .ok_or_else(|| Hy4ModelError::InvalidState("missing MoE layer pool".to_string()))?;
            let wait = st.pool.fence().io_wait_fence(wait_epoch);
            let mut ops = Vec::with_capacity(loads.len() * 3);
            for &(eid, dst_slot) in loads {
                push_gguf_raw_split_ops(
                    &mut ops,
                    gidx,
                    eid as usize,
                    layer_pool,
                    dst_slot as usize,
                )?;
            }
            st.transport.submit_batch(&ops, wait, None)?
        };
        sub.wait_until_completed()?;
        if let Some(t0) = t_io {
            st.step_stats.io_ns += t0.elapsed().as_nanos() as u64;
        }
        return Ok(());
    }
    if stats_enabled {
        let bpe = st.disk_index[pool_layer_idx].bytes_per_expert as u64;
        st.step_stats.load_bytes += (loads.len() as u64).saturating_mul(bpe);
    }
    let w13_is_split = st.disk_index[pool_layer_idx].w13_is_split;

    if !w13_is_split {
        let sub = {
            let layer_meta = &st.disk_index[pool_layer_idx];
            let layer_pool = st
                .pool
                .layer(pool_layer_idx)
                .ok_or_else(|| Hy4ModelError::InvalidState("missing MoE layer pool".to_string()))?;
            let wait = st.pool.fence().io_wait_fence(wait_epoch);
            let mut ops = Vec::with_capacity(loads.len() * 6);
            for &(eid, dst_slot) in loads {
                let ExpertW13Spans::Fused(w13_sp) = layer_meta.expert_w13(eid as usize)? else {
                    unreachable!("non-split checkpoint")
                };
                let w2_sp = layer_meta.expert_w2(eid as usize)?;
                push_weight_span_ops(
                    &mut ops,
                    w13_sp,
                    layer_pool.w13_slot_target(dst_slot as usize)?,
                )?;
                push_weight_span_ops(
                    &mut ops,
                    w2_sp,
                    layer_pool.w2_slot_target(dst_slot as usize)?,
                )?;
            }
            st.transport.submit_batch(&ops, wait, None)?
        };
        sub.wait_until_completed()?;
        if let Some(t0) = t_io {
            st.step_stats.io_ns += t0.elapsed().as_nanos() as u64;
        }
        return Ok(());
    }

    if st.is_pread {
        {
            let layer_meta = &st.disk_index[pool_layer_idx];
            let layer_pool = st
                .pool
                .layer(pool_layer_idx)
                .ok_or_else(|| Hy4ModelError::InvalidState("missing MoE layer pool".to_string()))?;
            let wait = st.pool.fence().io_wait_fence(wait_epoch);
            let mut ops = Vec::with_capacity(loads.len() * 3);
            for &(eid, dst_slot) in loads {
                let w2_sp = layer_meta.expert_w2(eid as usize)?;
                push_weight_span_ops(
                    &mut ops,
                    w2_sp,
                    layer_pool.w2_slot_target(dst_slot as usize)?,
                )?;
            }
            st.transport
                .submit_batch(&ops, wait, None)?
                .wait_until_completed()?;
        }

        for &(eid, dst_slot) in loads {
            let (offsets, half_rows, packed_row_bytes, sb_row_bytes) = {
                let layer_meta = &st.disk_index[pool_layer_idx];
                let ExpertW13Spans::Split {
                    gate,
                    up,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                } = layer_meta.expert_w13(eid as usize)?
                else {
                    unreachable!("split checkpoint")
                };
                let staging = st.pool.staging().ok_or_else(|| {
                    GpuError::Encode("missing MoeSplitStagingBuffer for Pread split MoE".into())
                })?;
                let offsets = staging.expert_staging_offsets(
                    1,
                    0,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                )?;
                let mut ops = Vec::with_capacity(6);
                push_split_staging_ops(&mut ops, staging.staging_buffer(), gate, up, offsets)?;
                st.transport
                    .submit_batch(&ops, None, None)?
                    .wait_until_completed()?;
                (offsets, half_rows, packed_row_bytes, sb_row_bytes)
            };

            let staging_bytes = st
                .pool
                .staging()
                .expect("checked above")
                .staging_buffer()
                .as_bytes();
            let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
            let w13_target = layer_pool.w13_slot_target(dst_slot as usize)?;
            match (offsets, w13_target) {
                (
                    MoeSplitExpertOffsets::Affine {
                        gate_packed_offset,
                        up_packed_offset,
                        packed_bytes,
                        gate_scales_offset,
                        up_scales_offset,
                        gate_biases_offset,
                        up_biases_offset,
                        sb_bytes,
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
                    interleave_single_expert_rows(
                        &staging_bytes[gate_packed_offset..gate_packed_offset + packed_bytes],
                        &staging_bytes[up_packed_offset..up_packed_offset + packed_bytes],
                        half_rows,
                        packed_row_bytes,
                        &mut st.pread_interleave_scratch[..2 * packed_bytes],
                    );
                    dst_p.clone().write_range(
                        packed_offset,
                        &st.pread_interleave_scratch[..2 * packed_bytes],
                    )?;

                    interleave_single_expert_rows(
                        &staging_bytes[gate_scales_offset..gate_scales_offset + sb_bytes],
                        &staging_bytes[up_scales_offset..up_scales_offset + sb_bytes],
                        half_rows,
                        sb_row_bytes,
                        &mut st.pread_interleave_scratch[..2 * sb_bytes],
                    );
                    dst_s
                        .clone()
                        .write_range(scales_offset, &st.pread_interleave_scratch[..2 * sb_bytes])?;

                    interleave_single_expert_rows(
                        &staging_bytes[gate_biases_offset..gate_biases_offset + sb_bytes],
                        &staging_bytes[up_biases_offset..up_biases_offset + sb_bytes],
                        half_rows,
                        sb_row_bytes,
                        &mut st.pread_interleave_scratch[..2 * sb_bytes],
                    );
                    dst_b
                        .clone()
                        .write_range(biases_offset, &st.pread_interleave_scratch[..2 * sb_bytes])?;
                }
                (
                    MoeSplitExpertOffsets::Dense {
                        gate_weight_offset,
                        up_weight_offset,
                        weight_bytes,
                    },
                    MoeSlotWriteTarget::Dense {
                        weight: dst_w,
                        weight_offset,
                        ..
                    },
                ) => {
                    interleave_single_expert_rows(
                        &staging_bytes[gate_weight_offset..gate_weight_offset + weight_bytes],
                        &staging_bytes[up_weight_offset..up_weight_offset + weight_bytes],
                        half_rows,
                        packed_row_bytes,
                        &mut st.pread_interleave_scratch[..2 * weight_bytes],
                    );
                    dst_w.clone().write_range(
                        weight_offset,
                        &st.pread_interleave_scratch[..2 * weight_bytes],
                    )?;
                }
                _ => {
                    return Err(GpuError::Encode(
                        "Pread split staging/slot target mismatch".into(),
                    )
                    .into());
                }
            }
        }
        if let Some(t0) = t_io {
            st.step_stats.io_ns += t0.elapsed().as_nanos() as u64;
        }
        return Ok(());
    }

    let staging_cap = st
        .pool
        .staging()
        .ok_or_else(|| GpuError::Encode("missing MoeSplitStagingBuffer".into()))?
        .capacity_experts();

    for (chunk_idx, chunk) in loads.chunks(staging_cap.max(1)).enumerate() {
        if stats_enabled {
            st.step_stats.staging_chunks += 1;
        }
        if chunk_idx > 0 {
            if stats_enabled {
                st.step_stats.staging_drains += 1;
            }
            enc.flush_and_wait()?;
        }
        let mut split_geom = (0usize, 0usize, 0usize);
        let sub = {
            let layer_meta = &st.disk_index[pool_layer_idx];
            let layer_pool = st
                .pool
                .layer(pool_layer_idx)
                .ok_or_else(|| Hy4ModelError::InvalidState("missing MoE layer pool".to_string()))?;
            let staging = st.pool.staging().expect("checked above");
            let wait = if chunk_idx == 0 {
                st.pool.fence().io_wait_fence(wait_epoch)
            } else {
                None
            };
            let mut ops = Vec::with_capacity(
                if chunk_idx == 0 { loads.len() * 3 } else { 0 } + chunk.len() * 6,
            );
            if chunk_idx == 0 {
                for &(eid, dst_slot) in loads {
                    let w2_sp = layer_meta.expert_w2(eid as usize)?;
                    push_weight_span_ops(
                        &mut ops,
                        w2_sp,
                        layer_pool.w2_slot_target(dst_slot as usize)?,
                    )?;
                }
            }
            for (ci, &(eid, _)) in chunk.iter().enumerate() {
                let ExpertW13Spans::Split {
                    gate,
                    up,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                } = layer_meta.expert_w13(eid as usize)?
                else {
                    unreachable!("split checkpoint")
                };
                split_geom = (half_rows, packed_row_bytes, sb_row_bytes);
                let offsets = staging.expert_staging_offsets(
                    chunk.len(),
                    ci,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                )?;
                push_split_staging_ops(&mut ops, staging.staging_buffer(), gate, up, offsets)?;
            }
            st.transport.submit_batch(&ops, wait, None)?
        };
        sub.wait_until_completed()?;

        let chunk_slots: Vec<u32> = chunk.iter().map(|&(_, s)| s).collect();
        st.pool
            .staging_mut()
            .expect("checked above")
            .write_dst_slots(&chunk_slots)?;
        let (half_rows, packed_row_bytes, sb_row_bytes) = split_geom;
        let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
        let staging = st.pool.staging().expect("checked above");
        staging.encode_interleave_into_pool(
            enc,
            layer_pool,
            chunk.len(),
            half_rows,
            packed_row_bytes,
            sb_row_bytes,
        )?;
        *split_staging_in_flight = true;
        *last_interleave_epoch = wave_epoch;
    }
    if let Some(t0) = t_io {
        st.step_stats.io_ns += t0.elapsed().as_nanos() as u64;
    }
    Ok(())
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_f32_vec(seed: u64, count: usize, scale: f32) -> Vec<f32> {
        let mut st = seed;
        (0..count)
            .map(|_| {
                let u = ((splitmix64(&mut st) >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect()
    }

    fn bf16_round(v: f32) -> f32 {
        f32::from_bits(u32::from(f32_to_bf16_rne(v)) << 16)
    }

    /// Pack `[rows, cols]` (`cols % 64 == 0`) into affine Q4G64 (`U32` codes + `BF16` scales/biases)
    /// and return `(packed_u8, scales_u8, biases_u8, exact_dequant_f32)`.
    fn pack_q4g64_exact(
        vals: &[f32],
        rows: usize,
        cols: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
        assert_eq!(vals.len(), rows * cols);
        assert_eq!(cols % 64, 0);
        let groups = cols / 64;
        let mut packed = Vec::with_capacity(rows * groups * 32);
        let mut scales = Vec::with_capacity(rows * groups * 2);
        let mut biases = Vec::with_capacity(rows * groups * 2);
        let mut deq = vec![0.0f32; rows * cols];

        for r in 0..rows {
            for g in 0..groups {
                let base = r * cols + g * 64;
                let slice = &vals[base..base + 64];
                let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let raw_scale = ((max_v - min_v) / 15.0).max(1e-5);
                let s = bf16_round(raw_scale);
                let b = bf16_round(min_v);
                scales.extend_from_slice(&f32_to_bf16_rne(s).to_le_bytes());
                biases.extend_from_slice(&f32_to_bf16_rne(b).to_le_bytes());

                let mut q = [0u8; 64];
                for i in 0..64 {
                    let code = ((slice[i] - b) / s).round().clamp(0.0, 15.0) as u8;
                    q[i] = code;
                    deq[base + i] = (code as f32) * s + b;
                }
                for w in 0..8 {
                    let mut word = 0u32;
                    for nib in 0..8 {
                        word |= u32::from(q[w * 8 + nib]) << (nib * 4);
                    }
                    packed.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
        (packed, scales, biases, deq)
    }

    struct SafetensorsWriter {
        entries: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    }

    impl SafetensorsWriter {
        fn new() -> Self {
            Self {
                entries: BTreeMap::new(),
            }
        }

        fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
            self.entries
                .insert(name.to_string(), (dtype.to_string(), shape.to_vec(), bytes));
        }

        fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            self.add(name, "F32", shape, f32_slice_to_bytes(vals));
        }

        fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
            let deq: Vec<f32> = vals.iter().copied().map(bf16_round).collect();
            self.add(name, "BF16", shape, f32_to_bf16_bytes(&deq));
            deq
        }

        fn add_q4_2d(&mut self, base: &str, rows: usize, cols: usize, vals: &[f32]) -> Vec<f32> {
            let (p, s, b, deq) = pack_q4g64_exact(vals, rows, cols);
            let groups = cols / 64;
            self.add(&format!("{base}.weight"), "U32", &[rows, cols / 8], p);
            self.add(&format!("{base}.scales"), "BF16", &[rows, groups], s);
            self.add(&format!("{base}.biases"), "BF16", &[rows, groups], b);
            deq
        }

        fn add_q4_3d(
            &mut self,
            base: &str,
            d0: usize,
            rows: usize,
            cols: usize,
            vals: &[f32],
        ) -> Vec<f32> {
            let (p, s, b, deq) = pack_q4g64_exact(vals, d0 * rows, cols);
            let groups = cols / 64;
            self.add(&format!("{base}.weight"), "U32", &[d0, rows, cols / 8], p);
            self.add(&format!("{base}.scales"), "BF16", &[d0, rows, groups], s);
            self.add(&format!("{base}.biases"), "BF16", &[d0, rows, groups], b);
            deq
        }

        fn write(&self, path: &Path) {
            let mut header = serde_json::Map::new();
            let mut cursor = 0usize;
            for (k, (dtype, shape, bytes)) in &self.entries {
                let start = cursor;
                cursor += bytes.len();
                header.insert(
                    k.clone(),
                    json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, cursor],
                    }),
                );
            }
            let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
            while !hdr_bytes.len().is_multiple_of(16) {
                hdr_bytes.push(b' ');
            }
            let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + cursor);
            file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(&hdr_bytes);
            for (_, _, bytes) in self.entries.values() {
                file_bytes.extend_from_slice(bytes);
            }
            std::fs::write(path, file_bytes).unwrap();
        }
    }

    fn rms_norm_cpu(x: &[f32], w: Option<&[f32]>, rows: usize, dim: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let xr = &x[r * dim..(r + 1) * dim];
            let ss: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0f32 / (((ss / (dim as f64)) as f32) + eps).sqrt();
            for c in 0..dim {
                let ww = w.map_or(1.0, |wv| wv[c]);
                out[r * dim + c] = xr[c] * inv * ww;
            }
        }
        out
    }

    fn matmul_cpu(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += (x[r * k + i] as f64) * (w[c * k + i] as f64);
                }
                y[r * n + c] = acc as f32;
            }
        }
        y
    }

    fn rope_interleaved_trailing_cpu(vec: &mut [f32], rotary_dim: usize, pos: usize, theta: f32) {
        let off = vec.len() - rotary_dim;
        let slice = &mut vec[off..];
        for i in 0..(rotary_dim / 2) {
            let freq = (theta as f64).powf(-((2 * i) as f64) / (rotary_dim as f64));
            let ang = (pos as f64) * freq;
            let (s, c) = ang.sin_cos();
            let x0 = slice[2 * i] as f64;
            let x1 = slice[2 * i + 1] as f64;
            slice[2 * i] = (x0 * c - x1 * s) as f32;
            slice[2 * i + 1] = (x0 * s + x1 * c) as f32;
        }
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let da = va as f64;
            let db = vb as f64;
            dot += da * db;
            na += da * da;
            nb += db * db;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    pub(super) struct MiniCpuOracle {
        cfg: Hy4Config,
        embed: Vec<f32>,
        hc_head_base: Vec<f32>,
        hc_head_fn: Vec<f32>,
        hc_head_scale: Vec<f32>,
        final_norm: Vec<f32>,
        lm_head: Vec<f32>,
        engram_rows_bf16: Vec<f32>,
        engram_ln_w: Vec<f32>,
        engram_kp: [Vec<f32>; 4],
        engram_vp: Vec<f32>,
        engram_kv_b: Vec<f32>,
        engram_nk: Vec<f32>,
        engram_nq: Vec<f32>,
        engram_hs: Vec<f32>,
        engram_pre_gamma: Vec<f32>,
        hasher: EngramHasher,
        layers: Vec<MiniCpuLayer>,
    }

    struct MiniCpuLayer {
        in_ln: Vec<f32>,
        post_attn_ln: Vec<f32>,
        hc_attn_base: Vec<f32>,
        hc_attn_fn: Vec<f32>,
        hc_attn_scale: Vec<f32>,
        hc_mlp_base: Vec<f32>,
        hc_mlp_fn: Vec<f32>,
        hc_mlp_scale: Vec<f32>,
        is_swa: bool,
        nh: usize,
        theta: f32,
        q_a: Vec<f32>,
        q_a_ln: Vec<f32>,
        q_b: Vec<f32>,
        kv_a: Vec<f32>,
        kv_a_ln: Vec<f32>,
        embed_q: Vec<f32>,
        unembed_out: Vec<f32>,
        lin_gate: Vec<f32>,
        o_proj: Vec<f32>,
        post_proj_norm: Vec<f32>,
        sinks: Vec<f32>,
        idx_q: Option<Vec<f32>>,
        idx_hw: Option<Vec<f32>>,
        idx_tk: Option<Vec<f32>>,
        idx_tk_ln: Option<Vec<f32>>,
        idx_kg: Option<Vec<f32>>,
        idx_kv: Option<Vec<f32>>,
        idx_kn: Option<Vec<f32>>,
        idx_ape: Option<Vec<f32>>,
        mlp: MiniCpuMlp,
    }

    enum MiniCpuMlp {
        Dense {
            gate: Vec<f32>,
            up: Vec<f32>,
            down: Vec<f32>,
            post_norm: Vec<f32>,
        },
        Moe {
            router_w: Vec<f32>,
            router_b: Vec<f32>,
            r_down: Vec<f32>,
            r_up: Vec<f32>,
            gu_split_halves: Vec<f32>,
            dn: Vec<f32>,
            sh_gate: Vec<f32>,
            sh_up: Vec<f32>,
            sh_down: Vec<f32>,
            comb_norm: Vec<f32>,
        },
    }

    impl MiniCpuOracle {
        pub(super) fn build_fixture(dir: &Path) -> Self {
            let _ = std::fs::remove_dir_all(dir);
            std::fs::create_dir_all(dir.join("engrams")).unwrap();

            // 3 layers:
            // L0: DSA + Dense MLP
            // L1: DSA + Engram (`engram_layer_ids = [2]`) + 16-expert top-4 LatentMoE (`SplitHalves`!)
            // L2: SWA (`sliding_window = 8`) + 16-expert top-4 LatentMoE (`SplitHalves`!)
            // `index_topk = 16` (`top_pools = 3`) so `T = 24` exercises sparse DSA IndexPool!
            let cfg_str = r#"{
                "architectures": ["HYV4FlashForCausalLM"],
                "model_type": "hy_v4_flash",
                "tie_word_embeddings": false,
                "eos_token_id": [1],
                "quantization": {
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "mlp.gate": false
                },
                "text_config": {
                    "model_type": "hy_v4_flash",
                    "vocab_size": 64,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "moe_intermediate_size": 64,
                    "routed_expert_hidden_size": 64,
                    "num_hidden_layers": 3,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "swa_num_attention_heads": 4,
                    "head_dim": 64,
                    "qk_nope_head_dim": 64,
                    "qk_rope_head_dim": 64,
                    "qk_head_dim": 128,
                    "v_head_dim": 64,
                    "q_lora_rank": 64,
                    "kv_lora_rank": 64,
                    "sliding_window": 8,
                    "max_position_embeddings": 512,
                    "rms_norm_eps": 1e-5,
                    "swa_pattern": [0, 0, 1],
                    "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
                    "mlp_layer_types": ["dense", "sparse", "sparse"],
                    "rope_parameters": {
                        "deepseek_sparse_attention": {
                            "rope_theta": 1000000.0,
                            "rope_type": "default",
                            "mrope_interleaved": true,
                            "mrope_section": [12, 10, 10]
                        },
                        "sliding_attention": {
                            "rope_theta": 10000.0,
                            "rope_type": "default",
                            "mrope_interleaved": true,
                            "mrope_section": [12, 10, 10]
                        }
                    },
                    "use_mla": true,
                    "use_dsa": true,
                    "gated_mla": true,
                    "learnable_sink": true,
                    "sandwich_norm": true,
                    "use_compressed_indexer": true,
                    "compressed_indexer_num_attention_heads": 4,
                    "compressed_indexer_head_dim": 128,
                    "compressed_indexer_compress_ratio": 4,
                    "compressed_indexer_candidate_topk": 16,
                    "index_topk": 16,
                    "enable_ihc": true,
                    "hc_mult": 4,
                    "hc_eps": 1e-6,
                    "hc_magnitude": 2.0,
                    "engram_layer_ids": [2],
                    "engram_max_ngram_size": 3,
                    "engram_n_embed_per_ngram": 64,
                    "engram_n_head_per_ngram": 4,
                    "engram_pad_id": 2,
                    "engram_seed": 7,
                    "engram_layer_head_vocab_sizes": {
                        "2": [[17, 19, 23, 29], [31, 37, 41, 43]]
                    },
                    "engram_storage": {
                        "manifest": "engram-store.json",
                        "cache_rows": 64
                    },
                    "n_routed_experts": 16,
                    "num_experts_per_tok": 4,
                    "n_shared_experts": 1,
                    "swiglu_limit": 10.0,
                    "routed_scaling_factor": 3.998,
                    "norm_topk_prob": true,
                    "moe_router_use_sigmoid": true,
                    "moe_router_enable_expert_bias": true
                }
            }"#;
            std::fs::write(dir.join("config.json"), cfg_str).unwrap();
            let cfg = Hy4Config::from_json(cfg_str).unwrap();

            // Engram table: 8 heads * dim 16 -> sum(primes) = 240 rows of dim 16 BF16!
            let total_eng_rows = 17 + 19 + 23 + 29 + 31 + 37 + 41 + 43;
            let raw_eng_vals = rand_f32_vec(0xE001, total_eng_rows * 16, 0.8);
            let eng_deq: Vec<f32> = raw_eng_vals.iter().copied().map(bf16_round).collect();
            std::fs::write(dir.join("engrams/eng_l1.bin"), f32_to_bf16_bytes(&eng_deq)).unwrap();
            std::fs::write(
                dir.join("engram-store.json"),
                json!({
                    "version": 1,
                    "source_root": "engrams",
                    "cache_rows": 32,
                    "tables": [{
                        "layer": 1,
                        "dim": 16,
                        "weight": {
                            "file": "eng_l1.bin",
                            "offset": 0,
                            "dtype": "BF16",
                            "shape": [total_eng_rows, 16]
                        }
                    }]
                })
                .to_string(),
            )
            .unwrap();

            let mut sw = SafetensorsWriter::new();
            let embed = sw.add_q4_2d(
                "language_model.model.embed_tokens",
                64,
                64,
                &rand_f32_vec(10, 64 * 64, 0.5),
            );
            let final_norm = sw.add_bf16(
                "language_model.model.norm.weight",
                &[64],
                &rand_f32_vec(11, 64, 0.3)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect::<Vec<_>>(),
            );
            let lm_head = sw.add_q4_2d(
                "language_model.lm_head",
                64,
                64,
                &rand_f32_vec(12, 64 * 64, 0.4),
            );
            let hc_head_base = rand_f32_vec(13, 4, 0.2);
            let hc_head_fn = rand_f32_vec(14, 4 * 256, 0.15);
            let hc_head_scale = vec![0.75f32];
            sw.add_f32(
                "language_model.model.hc_head.hc_head_base",
                &[4],
                &hc_head_base,
            );
            sw.add_f32(
                "language_model.model.hc_head.hc_head_fn",
                &[4, 256],
                &hc_head_fn,
            );
            sw.add_f32(
                "language_model.model.hc_head.hc_head_scale",
                &[1],
                &hc_head_scale,
            );

            let lookup_i32: Vec<i32> = (0..60).map(|i| i % 30).collect();
            sw.add(
                "language_model.model.engram_lookup_table",
                "I32",
                &[60],
                lookup_i32.iter().flat_map(|v| v.to_le_bytes()).collect(),
            );
            let mut token_map = lookup_i32;
            token_map.extend(60..64);
            let spec = EngramModuleSpec::from_head_primes(
                7,
                2,
                30,
                vec![17, 19, 23, 29, 31, 37, 41, 43],
                0,
            )
            .unwrap();
            let hasher = EngramHasher::new(token_map, 2, 4, vec![spec]).unwrap();

            let ep = "language_model.model.layers.1.engram_layer";
            let mut engram_kp = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut engram_kv_b = Vec::new();
            let mut engram_nk = Vec::new();
            let mut engram_nq = Vec::new();
            let mut engram_hs = Vec::new();
            for (s, kp_slot) in engram_kp.iter_mut().enumerate() {
                *kp_slot = sw.add_q4_2d(
                    &format!("{ep}.key_projs.{s}"),
                    64,
                    128,
                    &rand_f32_vec(100 + s as u64, 64 * 128, 0.3),
                );
                let b = sw.add_bf16(
                    &format!("{ep}.key_projs.{s}.bias"),
                    &[64],
                    &rand_f32_vec(110 + s as u64, 64, 0.1),
                );
                engram_kv_b.extend_from_slice(&b);
                engram_nk.extend_from_slice(
                    &sw.add_bf16(
                        &format!("{ep}.norm_key.{s}.weight"),
                        &[64],
                        &rand_f32_vec(120 + s as u64, 64, 0.2)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    ),
                );
                engram_nq.extend_from_slice(
                    &sw.add_bf16(
                        &format!("{ep}.norm_query.{s}.weight"),
                        &[64],
                        &rand_f32_vec(130 + s as u64, 64, 0.2)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    ),
                );
                engram_hs.extend_from_slice(&sw.add_bf16(
                    &format!("{ep}.unified_per_hc_scales.{s}"),
                    &[64],
                    &rand_f32_vec(140 + s as u64, 64, 0.15),
                ));
            }
            let engram_vp = sw.add_q4_2d(
                &format!("{ep}.value_proj"),
                64,
                128,
                &rand_f32_vec(150, 64 * 128, 0.3),
            );
            engram_kv_b.extend_from_slice(&sw.add_bf16(
                &format!("{ep}.value_proj.bias"),
                &[64],
                &rand_f32_vec(151, 64, 0.1),
            ));
            let mut engram_ln_w = Vec::new();
            for head in 0..8 {
                engram_ln_w.extend_from_slice(
                    &sw.add_bf16(
                        &format!("{ep}.lookup_per_head_norms.{head}.weight"),
                        &[16],
                        &rand_f32_vec(160 + head as u64, 16, 0.2)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    ),
                );
            }
            let engram_pre_gamma = sw.add_bf16(
                &format!("{ep}.unified_pre_gamma"),
                &[64],
                &rand_f32_vec(180, 64, 0.2)
                    .into_iter()
                    .map(|v| 0.5 + v)
                    .collect::<Vec<_>>(),
            );

            let mut layers = Vec::new();
            for l in 0..3usize {
                let p = format!("language_model.model.layers.{l}");
                let seed_base = (l as u64 + 1) * 1000;
                let in_ln = sw.add_bf16(
                    &format!("{p}.input_layernorm.weight"),
                    &[64],
                    &rand_f32_vec(seed_base + 1, 64, 0.2)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect::<Vec<_>>(),
                );
                let post_attn_ln = sw.add_bf16(
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[64],
                    &rand_f32_vec(seed_base + 2, 64, 0.2)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect::<Vec<_>>(),
                );
                let hc_attn_base = rand_f32_vec(seed_base + 3, 8, 0.2);
                let hc_attn_fn = rand_f32_vec(seed_base + 4, 8 * 256, 0.1);
                let hc_attn_scale = vec![0.6f32, 0.4f32];
                sw.add_f32(
                    &format!("{p}.hc_attn_layer.hc_pre.hc_base"),
                    &[8],
                    &hc_attn_base,
                );
                sw.add_f32(
                    &format!("{p}.hc_attn_layer.hc_pre.hc_fn"),
                    &[8, 256],
                    &hc_attn_fn,
                );
                sw.add_f32(
                    &format!("{p}.hc_attn_layer.hc_pre.hc_scale"),
                    &[2],
                    &hc_attn_scale,
                );

                let hc_mlp_base = rand_f32_vec(seed_base + 5, 8, 0.2);
                let hc_mlp_fn = rand_f32_vec(seed_base + 6, 8 * 256, 0.1);
                let hc_mlp_scale = vec![0.5f32, 0.35f32];
                sw.add_f32(
                    &format!("{p}.hc_mlp_layer.hc_pre.hc_base"),
                    &[8],
                    &hc_mlp_base,
                );
                sw.add_f32(
                    &format!("{p}.hc_mlp_layer.hc_pre.hc_fn"),
                    &[8, 256],
                    &hc_mlp_fn,
                );
                sw.add_f32(
                    &format!("{p}.hc_mlp_layer.hc_pre.hc_scale"),
                    &[2],
                    &hc_mlp_scale,
                );

                let is_swa = l == 2;
                let nh = if is_swa { 4 } else { 2 };
                let theta = if is_swa { 10_000.0 } else { 1_000_000.0 };
                let q_a = sw.add_q4_2d(
                    &format!("{p}.self_attn.q_a_proj"),
                    64,
                    64,
                    &rand_f32_vec(seed_base + 10, 64 * 64, 0.35),
                );
                let q_a_ln = sw.add_bf16(
                    &format!("{p}.self_attn.q_a_layernorm.weight"),
                    &[64],
                    &rand_f32_vec(seed_base + 11, 64, 0.15)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect::<Vec<_>>(),
                );
                let q_b = sw.add_q4_2d(
                    &format!("{p}.self_attn.q_b_proj"),
                    nh * 128,
                    64,
                    &rand_f32_vec(seed_base + 12, nh * 128 * 64, 0.35),
                );
                let kv_a = sw.add_q4_2d(
                    &format!("{p}.self_attn.kv_a_proj_with_mqa"),
                    128,
                    64,
                    &rand_f32_vec(seed_base + 13, 128 * 64, 0.35),
                );
                let kv_a_ln = sw.add_bf16(
                    &format!("{p}.self_attn.kv_a_layernorm.weight"),
                    &[64],
                    &rand_f32_vec(seed_base + 14, 64, 0.15)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect::<Vec<_>>(),
                );
                let embed_q = sw.add_q4_3d(
                    &format!("{p}.self_attn.embed_q"),
                    nh,
                    64,
                    64,
                    &rand_f32_vec(seed_base + 15, nh * 64 * 64, 0.3),
                );
                let unembed_out = sw.add_q4_3d(
                    &format!("{p}.self_attn.unembed_out"),
                    nh,
                    64,
                    64,
                    &rand_f32_vec(seed_base + 16, nh * 64 * 64, 0.3),
                );
                let lin_gate = sw.add_q4_2d(
                    &format!("{p}.self_attn.linear_gate"),
                    nh * 64,
                    64,
                    &rand_f32_vec(seed_base + 17, nh * 64 * 64, 0.3),
                );
                let o_proj = sw.add_q4_2d(
                    &format!("{p}.self_attn.o_proj"),
                    64,
                    nh * 64,
                    &rand_f32_vec(seed_base + 18, 64 * nh * 64, 0.3),
                );
                let post_proj_norm = sw.add_bf16(
                    &format!("{p}.self_attn.post_proj_norm.weight"),
                    &[64],
                    &rand_f32_vec(seed_base + 19, 64, 0.15)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect::<Vec<_>>(),
                );
                let sinks = rand_f32_vec(seed_base + 20, nh, 0.5);
                sw.add_f32(
                    &format!("{p}.self_attn.learnable_sink_param"),
                    &[nh],
                    &sinks,
                );

                let (idx_q, idx_hw, idx_tk, idx_tk_ln, idx_kg, idx_kv, idx_kn, idx_ape) = if !is_swa
                {
                    let cp = format!("{p}.self_attn.compressed_indexer");
                    let iq = sw.add_q4_2d(
                        &format!("{cp}.query_projection"),
                        4 * 128,
                        64,
                        &rand_f32_vec(seed_base + 30, 4 * 128 * 64, 0.3),
                    );
                    let hw = sw.add_bf16(
                        &format!("{cp}.head_weight_projection.weight"),
                        &[4, 64],
                        &rand_f32_vec(seed_base + 31, 4 * 64, 0.3),
                    );
                    let tk = sw.add_q4_2d(
                        &format!("{cp}.token_key_projection"),
                        128,
                        64,
                        &rand_f32_vec(seed_base + 32, 128 * 64, 0.3),
                    );
                    let tk_ln = sw.add_bf16(
                        &format!("{cp}.token_key_norm.weight"),
                        &[128],
                        &rand_f32_vec(seed_base + 33, 128, 0.15)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    );
                    let kg = sw.add_q4_2d(
                        &format!("{cp}.key_gate_projection"),
                        128,
                        128,
                        &rand_f32_vec(seed_base + 34, 128 * 128, 0.3),
                    );
                    let kv = sw.add_q4_2d(
                        &format!("{cp}.key_value_projection"),
                        128,
                        128,
                        &rand_f32_vec(seed_base + 35, 128 * 128, 0.3),
                    );
                    let kn = sw.add_bf16(
                        &format!("{cp}.key_norm.weight"),
                        &[128],
                        &rand_f32_vec(seed_base + 36, 128, 0.15)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    );
                    let ape = rand_f32_vec(seed_base + 37, 4 * 128, 0.2);
                    sw.add_f32(&format!("{cp}.intra_group_ape"), &[4, 128], &ape);
                    (
                        Some(iq),
                        Some(hw),
                        Some(tk),
                        Some(tk_ln),
                        Some(kg),
                        Some(kv),
                        Some(kn),
                        Some(ape),
                    )
                } else {
                    (None, None, None, None, None, None, None, None)
                };

                let mlp = if l == 0 {
                    let gate = sw.add_q4_2d(
                        &format!("{p}.mlp.gate_proj"),
                        128,
                        64,
                        &rand_f32_vec(seed_base + 50, 128 * 64, 0.35),
                    );
                    let up = sw.add_q4_2d(
                        &format!("{p}.mlp.up_proj"),
                        128,
                        64,
                        &rand_f32_vec(seed_base + 51, 128 * 64, 0.35),
                    );
                    let down = sw.add_q4_2d(
                        &format!("{p}.mlp.down_proj"),
                        64,
                        128,
                        &rand_f32_vec(seed_base + 52, 64 * 128, 0.35),
                    );
                    let post_norm = sw.add_bf16(
                        &format!("{p}.mlp.post_fc2_norm.weight"),
                        &[64],
                        &rand_f32_vec(seed_base + 53, 64, 0.15)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    );
                    MiniCpuMlp::Dense {
                        gate,
                        up,
                        down,
                        post_norm,
                    }
                } else {
                    // Use well-separated router weights + permuted biases (`>= 0.05` spacing)
                    // so top-4 experts have zero FP16-rounding near-ties while routing across all 16 experts!
                    let router_w = sw.add_bf16(
                        &format!("{p}.mlp.gate.weight"),
                        &[16, 64],
                        &rand_f32_vec(seed_base + 60, 16 * 64, 0.9),
                    );
                    let router_b: Vec<f32> = (0..16)
                        .map(|e| (((e * 7 + l * 5 + 3) % 16) as f32) * 0.05 - 0.375)
                        .collect();
                    sw.add_f32(
                        &format!("{p}.mlp.gate.e_score_correction_bias"),
                        &[16],
                        &router_b,
                    );
                    let r_down = sw.add_q4_2d(
                        &format!("{p}.mlp.routed_expert_down_proj"),
                        64,
                        64,
                        &rand_f32_vec(seed_base + 62, 64 * 64, 1.4),
                    );
                    let r_up = sw.add_q4_2d(
                        &format!("{p}.mlp.routed_expert_up_proj"),
                        64,
                        64,
                        &rand_f32_vec(seed_base + 63, 64 * 64, 0.4),
                    );
                    // Scale `gate_up_proj` moderately large (`2.2`) so `ClampedSwiGlu(10.0)`
                    // actively clamps extreme gate/up values and tests exact clamp parity!
                    let gu_split_halves = sw.add_q4_3d(
                        &format!("{p}.mlp.switch_mlp.gate_up_proj"),
                        16,
                        128,
                        64,
                        &rand_f32_vec(seed_base + 64, 16 * 128 * 64, 2.2),
                    );
                    let dn = sw.add_q4_3d(
                        &format!("{p}.mlp.switch_mlp.down_proj"),
                        16,
                        64,
                        64,
                        &rand_f32_vec(seed_base + 65, 16 * 64 * 64, 0.35),
                    );
                    let sh_gate = sw.add_q4_2d(
                        &format!("{p}.mlp.shared_experts.gate_proj"),
                        64,
                        64,
                        &rand_f32_vec(seed_base + 66, 64 * 64, 0.4),
                    );
                    let sh_up = sw.add_q4_2d(
                        &format!("{p}.mlp.shared_experts.up_proj"),
                        64,
                        64,
                        &rand_f32_vec(seed_base + 67, 64 * 64, 0.4),
                    );
                    let sh_down = sw.add_q4_2d(
                        &format!("{p}.mlp.shared_experts.down_proj"),
                        64,
                        64,
                        &rand_f32_vec(seed_base + 68, 64 * 64, 0.4),
                    );
                    let comb_norm = sw.add_bf16(
                        &format!("{p}.mlp.combine_output_norm.weight"),
                        &[64],
                        &rand_f32_vec(seed_base + 69, 64, 0.15)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect::<Vec<_>>(),
                    );
                    MiniCpuMlp::Moe {
                        router_w,
                        router_b,
                        r_down,
                        r_up,
                        gu_split_halves,
                        dn,
                        sh_gate,
                        sh_up,
                        sh_down,
                        comb_norm,
                    }
                };

                layers.push(MiniCpuLayer {
                    in_ln,
                    post_attn_ln,
                    hc_attn_base,
                    hc_attn_fn,
                    hc_attn_scale,
                    hc_mlp_base,
                    hc_mlp_fn,
                    hc_mlp_scale,
                    is_swa,
                    nh,
                    theta,
                    q_a,
                    q_a_ln,
                    q_b,
                    kv_a,
                    kv_a_ln,
                    embed_q,
                    unembed_out,
                    lin_gate,
                    o_proj,
                    post_proj_norm,
                    sinks,
                    idx_q,
                    idx_hw,
                    idx_tk,
                    idx_tk_ln,
                    idx_kg,
                    idx_kv,
                    idx_kn,
                    idx_ape,
                    mlp,
                });
            }

            sw.write(&dir.join("model.safetensors"));

            Self {
                cfg,
                embed,
                hc_head_base,
                hc_head_fn,
                hc_head_scale,
                final_norm,
                lm_head,
                engram_rows_bf16: eng_deq,
                engram_ln_w,
                engram_kp,
                engram_vp,
                engram_kv_b,
                engram_nk,
                engram_nq,
                engram_hs,
                engram_pre_gamma,
                hasher,
                layers,
            }
        }

        /// Full-sequence independent CPU oracle mirroring `hy4_cpu.cpp` & `hy_v4_flash.py`.
        #[allow(clippy::type_complexity)]
        fn forward_cpu(
            &self,
            tokens: &[u32],
        ) -> (
            Vec<f32>,
            Vec<Vec<u32>>,
            Option<Vec<f32>>,
            Vec<Vec<f32>>,
            Vec<Vec<f32>>,
        ) {
            let t_len = tokens.len();
            let h = 64usize;
            let hc = 4usize;
            let rms_eps = 1e-5f32;
            let hc_eps = 1e-6f32;
            let hc_mag = 2.0f32;
            let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
            let silu = |x: f32| x / (1.0f32 + (-x).exp());

            let mut x = vec![0.0f32; t_len * hc * h];
            for (t, &tok) in tokens.iter().enumerate() {
                let row = &self.embed[(tok as usize) * h..(tok as usize + 1) * h];
                for s in 0..hc {
                    x[(t * hc + s) * h..(t * hc + s + 1) * h].copy_from_slice(row);
                }
            }

            let tok_i32: Vec<i32> = tokens.iter().map(|&v| v as i32).collect();
            let mut moe_topk_per_layer = Vec::new();
            let mut cpu_post_engram = None;
            let mut cpu_post_attn = Vec::with_capacity(self.layers.len());
            let mut cpu_post_mlp = Vec::with_capacity(self.layers.len());

            let hc_pre_cpu =
                |x_in: &[f32], base: &[f32], fn_w: &[f32], sc: &[f32]| -> (Vec<f32>, Vec<f32>) {
                    let flat_n = rms_norm_cpu(x_in, None, t_len, hc * h, rms_eps);
                    let mixes = matmul_cpu(&flat_n, fn_w, t_len, 8, hc * h);
                    let mut cur = vec![0.0f32; t_len * h];
                    let mut post = vec![0.0f32; t_len * hc];
                    for t in 0..t_len {
                        for s in 0..hc {
                            let pre = sig(mixes[t * 8 + s] * sc[0] + base[s]) + hc_eps;
                            post[t * hc + s] =
                                hc_mag * sig(mixes[t * 8 + hc + s] * sc[1] + base[hc + s]) + hc_eps;
                            for d in 0..h {
                                cur[t * h + d] += x_in[(t * hc + s) * h + d] * pre;
                            }
                        }
                    }
                    (cur, post)
                };

            let hc_post_cpu = |x_io: &mut [f32], sub: &[f32], post: &[f32]| {
                for t in 0..t_len {
                    for s in 0..hc {
                        let p = post[t * hc + s];
                        for d in 0..h {
                            x_io[(t * hc + s) * h + d] += sub[t * h + d] * p;
                        }
                    }
                }
            };

            for (il, layer) in self.layers.iter().enumerate() {
                if il == 1 {
                    let mut row_ids = vec![0u64; t_len * 8];
                    let mut valid = vec![0u8; t_len * 8];
                    self.hasher
                        .hash_tokens(0, &tok_i32, 0, t_len, &mut row_ids, &mut valid)
                        .unwrap();
                    let mut r = vec![0.0f32; t_len * 128];
                    for t in 0..t_len {
                        for ch in 0..8 {
                            let rid = row_ids[t * 8 + ch] as usize;
                            let vmask = valid[t * 8 + ch] as f32;
                            let row = &self.engram_rows_bf16[rid * 16..(rid + 1) * 16];
                            let normed = rms_norm_cpu(row, None, 1, 16, ENGRAM_EPS);
                            for d in 0..16 {
                                r[t * 128 + ch * 16 + d] =
                                    normed[d] * self.engram_ln_w[ch * 16 + d] * vmask;
                            }
                        }
                    }
                    let mut k_projs: Vec<Vec<f32>> = (0..4)
                        .map(|s| {
                            let mut v = matmul_cpu(&r, &self.engram_kp[s], t_len, h, 128);
                            for t in 0..t_len {
                                for d in 0..h {
                                    v[t * h + d] += self.engram_kv_b[s * h + d];
                                }
                            }
                            v
                        })
                        .collect();
                    let mut v_proj = matmul_cpu(&r, &self.engram_vp, t_len, h, 128);
                    for t in 0..t_len {
                        for d in 0..h {
                            v_proj[t * h + d] += self.engram_kv_b[4 * h + d];
                        }
                    }
                    let _ = &mut k_projs;
                    for t in 0..t_len {
                        let any_v = if valid[t * 8..(t + 1) * 8].iter().any(|&v| v != 0) {
                            1.0f32
                        } else {
                            0.0f32
                        };
                        let val_n =
                            rms_norm_cpu(&v_proj[t * h..(t + 1) * h], None, 1, h, ENGRAM_EPS);
                        for s in 0..4 {
                            let xs = &x[(t * hc + s) * h..(t * hc + s + 1) * h];
                            let xn = rms_norm_cpu(xs, None, 1, h, ENGRAM_EPS);
                            let kn = rms_norm_cpu(
                                &k_projs[s][t * h..(t + 1) * h],
                                None,
                                1,
                                h,
                                ENGRAM_EPS,
                            );
                            let mut dot = 0.0f64;
                            for d in 0..h {
                                dot += (xn[d] as f64)
                                    * (kn[d] as f64)
                                    * (self.engram_nk[s * h + d] as f64)
                                    * (self.engram_nq[s * h + d] as f64);
                            }
                            let dotf = (dot / (h as f64).sqrt()) as f32;
                            let mag = dotf.abs().max(1e-6).sqrt();
                            let gate = sig(if dotf < 0.0 { -mag } else { mag });
                            for d in 0..h {
                                x[(t * hc + s) * h + d] += val_n[d]
                                    * self.engram_pre_gamma[d]
                                    * (gate + self.engram_hs[s * h + d])
                                    * any_v;
                            }
                        }
                    }
                    cpu_post_engram = Some(x.clone());
                }

                // Attention:
                let (cur_a, post_a) = hc_pre_cpu(
                    &x,
                    &layer.hc_attn_base,
                    &layer.hc_attn_fn,
                    &layer.hc_attn_scale,
                );
                let curn_a = rms_norm_cpu(&cur_a, Some(&layer.in_ln), t_len, h, rms_eps);
                let qa_raw = matmul_cpu(&curn_a, &layer.q_a, t_len, 64, h);
                let qr = rms_norm_cpu(&qa_raw, Some(&layer.q_a_ln), t_len, 64, rms_eps);
                let nh = layer.nh;
                let qb = matmul_cpu(&qr, &layer.q_b, t_len, nh * 128, 64);
                let kva = matmul_cpu(&curn_a, &layer.kv_a, t_len, 128, h);

                let mut kv_cmpr = vec![0.0f32; t_len * 64];
                let mut k_pe = vec![0.0f32; t_len * 64];
                for t in 0..t_len {
                    let cn = rms_norm_cpu(
                        &kva[t * 128..t * 128 + 64],
                        Some(&layer.kv_a_ln),
                        1,
                        64,
                        rms_eps,
                    );
                    kv_cmpr[t * 64..(t + 1) * 64].copy_from_slice(&cn);
                    k_pe[t * 64..(t + 1) * 64].copy_from_slice(&kva[t * 128 + 64..(t + 1) * 128]);
                    rope_interleaved_trailing_cpu(
                        &mut k_pe[t * 64..(t + 1) * 64],
                        64,
                        t,
                        layer.theta,
                    );
                }

                // Absorbed Q: `q_abs[t, head] = q_nope[t, head] @ embed_q[head]^T`, plus `rope(q_pe)`.
                let mut q_abs = vec![0.0f32; t_len * nh * 64];
                let mut q_pe = vec![0.0f32; t_len * nh * 64];
                for t in 0..t_len {
                    for head in 0..nh {
                        let qh = &qb[(t * nh + head) * 128..(t * nh + head + 1) * 128];
                        let eq = &layer.embed_q[head * 64 * 64..(head + 1) * 64 * 64];
                        let abs = matmul_cpu(&qh[..64], eq, 1, 64, 64);
                        q_abs[(t * nh + head) * 64..(t * nh + head + 1) * 64].copy_from_slice(&abs);
                        let dst_pe = &mut q_pe[(t * nh + head) * 64..(t * nh + head + 1) * 64];
                        dst_pe.copy_from_slice(&qh[64..128]);
                        rope_interleaved_trailing_cpu(dst_pe, 64, t, layer.theta);
                    }
                }

                let mut allow = vec![false; t_len * t_len];
                if layer.is_swa {
                    for i in 0..t_len {
                        for j in 0..=i {
                            if i - j < 8 {
                                allow[i * t_len + j] = true;
                            }
                        }
                    }
                } else if t_len <= 16 {
                    for i in 0..t_len {
                        for j in 0..=i {
                            allow[i * t_len + j] = true;
                        }
                    }
                } else {
                    let mut iq = matmul_cpu(&qr, layer.idx_q.as_ref().unwrap(), t_len, 4 * 128, 64);
                    for t in 0..t_len {
                        for ih in 0..4 {
                            rope_interleaved_trailing_cpu(
                                &mut iq[(t * 4 + ih) * 128..(t * 4 + ih + 1) * 128],
                                64,
                                t,
                                layer.theta,
                            );
                        }
                    }
                    let ik_raw = matmul_cpu(&curn_a, layer.idx_tk.as_ref().unwrap(), t_len, 128, h);
                    let ik = rms_norm_cpu(
                        &ik_raw,
                        Some(layer.idx_tk_ln.as_ref().unwrap()),
                        t_len,
                        128,
                        rms_eps,
                    );
                    let iv = matmul_cpu(&ik, layer.idx_kv.as_ref().unwrap(), t_len, 128, 128);
                    let ig = matmul_cpu(&ik, layer.idx_kg.as_ref().unwrap(), t_len, 128, 128);
                    let ape = layer.idx_ape.as_ref().unwrap();
                    let n_pools = t_len / 4;
                    let mut pooled = vec![0.0f32; n_pools * 128];
                    for g in 0..n_pools {
                        for d in 0..128 {
                            let mut lg = [0.0f32; 4];
                            let mut mx = f32::NEG_INFINITY;
                            for j in 0..4 {
                                lg[j] = ig[(g * 4 + j) * 128 + d] + ape[j * 128 + d];
                                mx = mx.max(lg[j]);
                            }
                            let mut s = 0.0f32;
                            for v in &mut lg {
                                *v = (*v - mx).exp();
                                s += *v;
                            }
                            let mut acc = 0.0f32;
                            for j in 0..4 {
                                acc += (lg[j] / s) * iv[(g * 4 + j) * 128 + d];
                            }
                            pooled[g * 128 + d] = acc;
                        }
                    }
                    let mut pn = rms_norm_cpu(
                        &pooled,
                        Some(layer.idx_kn.as_ref().unwrap()),
                        n_pools,
                        128,
                        rms_eps,
                    );
                    for g in 0..n_pools {
                        rope_interleaved_trailing_cpu(
                            &mut pn[g * 128..(g + 1) * 128],
                            64,
                            g * 4,
                            layer.theta,
                        );
                    }
                    let hw = matmul_cpu(&curn_a, layer.idx_hw.as_ref().unwrap(), t_len, 4, h);
                    let hscale = 1.0f32 / ((128 * 4) as f32).sqrt();
                    for t in 0..t_len {
                        let grp = t / 4;
                        if grp <= 3 {
                            for j in 0..=t {
                                allow[t * t_len + j] = true;
                            }
                        } else {
                            let mut sc: Vec<(f32, usize)> = (0..grp)
                                .map(|g| {
                                    let mut s = 0.0f32;
                                    for ih in 0..4 {
                                        let mut dot = 0.0f32;
                                        for d in 0..128 {
                                            dot += iq[(t * 4 + ih) * 128 + d] * pn[g * 128 + d];
                                        }
                                        s += dot.max(0.0) * hw[t * 4 + ih] * hscale;
                                    }
                                    (s, g)
                                })
                                .collect();
                            sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            for &(_, g) in sc.iter().take(3) {
                                for o in 0..4 {
                                    allow[t * t_len + g * 4 + o] = true;
                                }
                            }
                            for col in (grp * 4)..=t {
                                allow[t * t_len + col] = true;
                            }
                        }
                    }
                }

                let scale = 1.0f32 / (128.0f32).sqrt();
                let gate = matmul_cpu(&curn_a, &layer.lin_gate, t_len, nh * 64, h);
                let mut attn_vup = vec![0.0f32; t_len * nh * 64];
                for t in 0..t_len {
                    for head in 0..nh {
                        let qa_h = &q_abs[(t * nh + head) * 64..(t * nh + head + 1) * 64];
                        let qp_h = &q_pe[(t * nh + head) * 64..(t * nh + head + 1) * 64];
                        let mut scores = vec![f32::NEG_INFINITY; t + 1];
                        let mut mx = layer.sinks[head];
                        for j in 0..=t {
                            if !allow[t * t_len + j] {
                                continue;
                            }
                            let mut d = 0.0f32;
                            for k in 0..64 {
                                d += qa_h[k] * kv_cmpr[j * 64 + k] + qp_h[k] * k_pe[j * 64 + k];
                            }
                            scores[j] = d * scale;
                            mx = mx.max(scores[j]);
                        }
                        let mut den = ((layer.sinks[head] - mx) as f64).exp();
                        for sc_j in scores.iter_mut().take(t + 1) {
                            if sc_j.is_finite() {
                                *sc_j = (*sc_j - mx).exp();
                                den += *sc_j as f64;
                            }
                        }
                        let mut ctx = [0.0f32; 64];
                        for (j, &sc_j) in scores.iter().enumerate().take(t + 1) {
                            if sc_j.is_finite() {
                                let p = (sc_j as f64 / den) as f32;
                                for k in 0..64 {
                                    ctx[k] += p * kv_cmpr[j * 64 + k];
                                }
                            }
                        }
                        let uo = &layer.unembed_out[head * 64 * 64..(head + 1) * 64 * 64];
                        let v_head = matmul_cpu(&ctx, uo, 1, 64, 64);
                        for (k, &vh) in v_head.iter().enumerate().take(64) {
                            let idx = (t * nh + head) * 64 + k;
                            attn_vup[idx] = vh * sig(gate[idx]);
                        }
                    }
                }
                let o_raw = matmul_cpu(&attn_vup, &layer.o_proj, t_len, h, nh * 64);
                let attn_out = rms_norm_cpu(&o_raw, Some(&layer.post_proj_norm), t_len, h, rms_eps);
                hc_post_cpu(&mut x, &attn_out, &post_a);
                cpu_post_attn.push(x.clone());

                // MLP / LatentMoE:
                let (cur_m, post_m) = hc_pre_cpu(
                    &x,
                    &layer.hc_mlp_base,
                    &layer.hc_mlp_fn,
                    &layer.hc_mlp_scale,
                );
                let curn_m = rms_norm_cpu(&cur_m, Some(&layer.post_attn_ln), t_len, h, rms_eps);
                let mlp_out = match &layer.mlp {
                    MiniCpuMlp::Dense {
                        gate,
                        up,
                        down,
                        post_norm,
                    } => {
                        let g = matmul_cpu(&curn_m, gate, t_len, 128, h);
                        let u = matmul_cpu(&curn_m, up, t_len, 128, h);
                        let act: Vec<f32> = g
                            .iter()
                            .zip(u.iter())
                            .map(|(&gv, &uv)| silu(gv) * uv)
                            .collect();
                        let d = matmul_cpu(&act, down, t_len, h, 128);
                        rms_norm_cpu(&d, Some(post_norm), t_len, h, rms_eps)
                    }
                    MiniCpuMlp::Moe {
                        router_w,
                        router_b,
                        r_down,
                        r_up,
                        gu_split_halves,
                        dn,
                        sh_gate,
                        sh_up,
                        sh_down,
                        comb_norm,
                    } => {
                        let r_logits = matmul_cpu(&curn_m, router_w, t_len, 16, h);
                        let z = matmul_cpu(&curn_m, r_down, t_len, 64, h);
                        let mut z_out = vec![0.0f32; t_len * 64];
                        let mut layer_ids = Vec::with_capacity(t_len * 4);
                        for t in 0..t_len {
                            let mut cand: Vec<(f32, f32, usize)> = (0..16)
                                .map(|e| {
                                    let pr = sig(r_logits[t * 16 + e]);
                                    (pr + router_b[e], pr, e)
                                })
                                .collect();
                            cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                            let wsum: f32 = cand[..4].iter().map(|c| c.1).sum();
                            for &(_, pr, eid) in &cand[..4] {
                                layer_ids.push(eid as u32);
                                let w = (pr / wsum.max(1e-20)) * 3.998;
                                let gu_w = &gu_split_halves[eid * 128 * 64..(eid + 1) * 128 * 64];
                                let gu = matmul_cpu(&z[t * 64..(t + 1) * 64], gu_w, 1, 128, 64);
                                let mut h_act = [0.0f32; 64];
                                for d in 0..64 {
                                    // Split-halves: `0..64` = gate, `64..128` = up!
                                    let gv = gu[d];
                                    let uv = gu[64 + d];
                                    h_act[d] = silu(gv).min(10.0) * uv.clamp(-10.0, 10.0);
                                }
                                let dn_w = &dn[eid * 64 * 64..(eid + 1) * 64 * 64];
                                let ye = matmul_cpu(&h_act, dn_w, 1, 64, 64);
                                for d in 0..64 {
                                    z_out[t * 64 + d] += ye[d] * w;
                                }
                            }
                        }
                        moe_topk_per_layer.push(layer_ids);
                        let moe_up = matmul_cpu(&z_out, r_up, t_len, h, 64);
                        let sg = matmul_cpu(&curn_m, sh_gate, t_len, 64, h);
                        let su = matmul_cpu(&curn_m, sh_up, t_len, 64, h);
                        let sact: Vec<f32> = sg
                            .iter()
                            .zip(su.iter())
                            .map(|(&gv, &uv)| silu(gv) * uv)
                            .collect();
                        let sd = matmul_cpu(&sact, sh_down, t_len, h, 64);
                        let comb: Vec<f32> =
                            moe_up.iter().zip(sd.iter()).map(|(&a, &b)| a + b).collect();
                        rms_norm_cpu(&comb, Some(comb_norm), t_len, h, rms_eps)
                    }
                };
                hc_post_cpu(&mut x, &mlp_out, &post_m);
                cpu_post_mlp.push(x.clone());
            }

            // Final iHC head -> norm -> lm_head:
            let flat_n = rms_norm_cpu(&x, None, t_len, hc * h, rms_eps);
            let mixes = matmul_cpu(&flat_n, &self.hc_head_fn, t_len, hc, hc * h);
            let mut hh = vec![0.0f32; t_len * h];
            for t in 0..t_len {
                for s in 0..hc {
                    let pre = sig(mixes[t * hc + s] * self.hc_head_scale[0] + self.hc_head_base[s])
                        + hc_eps;
                    for d in 0..h {
                        hh[t * h + d] += x[(t * hc + s) * h + d] * pre;
                    }
                }
            }
            let hf = rms_norm_cpu(&hh, Some(&self.final_norm), t_len, h, rms_eps);
            let logits = matmul_cpu(&hf, &self.lm_head, t_len, 64, h);
            (
                logits,
                moe_topk_per_layer,
                cpu_post_engram,
                cpu_post_attn,
                cpu_post_mlp,
            )
        }
    }

    #[test]
    fn gpu_parity_m1_prefill_dsa_sparse_prefix_cache_multilane_and_streamed_moe() {
        let dir =
            std::env::temp_dir().join(format!("genie-hy4-model-parity-{}", std::process::id()));
        let oracle = MiniCpuOracle::build_fixture(&dir);
        let _ = &oracle.cfg;

        // 24 tokens (`> index_topk = 16` AND `> sliding_window = 8`!)
        let seq: Vec<u32> = (0..24).map(|i| ((i * 7 + 3) % 63) as u32).collect();
        let (cpu_all_logits, cpu_topk, cpu_post_engram, cpu_post_attn, cpu_post_mlp) =
            oracle.forward_cpu(&seq);
        let vocab = 64usize;
        let cpu_last = &cpu_all_logits[23 * vocab..24 * vocab];

        // 1. FullResident batched prefill (`T = 24`, crosses DSA sparse threshold `> 16` & SWA window `8`)
        //    + per-layer hidden state parity + router top-k exact match via `forward_inspect`!
        let mut model = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32)
                .with_residency_policy(ExpertResidencyPolicy::ForceResident),
        )
        .unwrap()
        .0;

        let mut sess_inspect = model.new_session().unwrap();
        let insp = model.forward_inspect(&mut sess_inspect, &seq).unwrap();
        assert_eq!(insp.layers.len(), 3);
        let cos_eng = cosine_similarity(
            insp.layers[1].post_engram_4stream.as_ref().unwrap(),
            cpu_post_engram.as_ref().unwrap(),
        );
        assert!(cos_eng >= 0.9999, "layer 1 post_engram cos_sim={cos_eng}");
        for l in 0..3 {
            let ca = cosine_similarity(&insp.layers[l].post_attn_state, &cpu_post_attn[l]);
            let cm = cosine_similarity(&insp.layers[l].post_mlp_state, &cpu_post_mlp[l]);
            assert!(ca >= 0.9999, "layer {l} post_attn cos_sim={ca}");
            assert!(cm >= 0.9999, "layer {l} post_mlp cos_sim={cm}");
        }
        assert_eq!(
            insp.layers[1].router_topk_ids.as_ref().unwrap(),
            &cpu_topk[0]
        );
        assert_eq!(
            insp.layers[2].router_topk_ids.as_ref().unwrap(),
            &cpu_topk[1]
        );
        let cos_prefill = cosine_similarity(&insp.last_logits, cpu_last);
        assert!(
            cos_prefill >= 0.9999,
            "FullResident batched prefill (T=24, DSA sparse + SWA + Engram + SplitHalves ClampedSwiGlu) cos_sim={cos_prefill} < 0.9999"
        );

        // 2. Sequential `M = 1` token-by-token decode across all 24 steps vs CPU oracle & batched prefill:
        let mut sess_m1 = model.new_session().unwrap();
        let mut m1_last = Vec::new();
        for (step, &tok) in seq.iter().enumerate() {
            m1_last = model
                .forward(&mut sess_m1, &[tok], Hy4LogitMode::LastToken)
                .unwrap();
            let cpu_step = &cpu_all_logits[step * vocab..(step + 1) * vocab];
            let cos_step = cosine_similarity(&m1_last, cpu_step);
            assert!(
                cos_step >= 0.9999,
                "M=1 step {step} cos_sim={cos_step} < 0.9999"
            );
        }

        // 3. Chunked prefill (`max_batch_tokens = 8` -> 3 chunks of 8 across SWA ring & DSA pools):
        let mut chunked_model = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(8)
                .with_residency_policy(ExpertResidencyPolicy::ForceResident),
        )
        .unwrap()
        .0;
        let mut sess_chunked = chunked_model.new_session().unwrap();
        let chunked_last = chunked_model
            .forward(&mut sess_chunked, &seq, Hy4LogitMode::LastToken)
            .unwrap();
        let cos_chunked = cosine_similarity(&chunked_last, &m1_last);
        let chunked_tol = if chunked_model.device().supports_mla_tensor() {
            0.99999
        } else {
            // On Apple7/Apple8, `M = 8` uses FP32 `mla_prep_q_q8_decode` (`decode_cutoff = 8`)
            // and MoE GEMV while `T = 24` uses FP16 `mla_prep_q_q8_mma` and HMMA MoE GEMM,
            // so allow the FP32-vs-FP16 HMMA rounding margin (`cos_sim >= 0.99995`).
            let cos_vs_full = cosine_similarity(&chunked_last, &insp.last_logits);
            assert!(
                cos_vs_full >= 0.99995,
                "Apple8 chunked prefill (M=8) disagreed with T=24 _mma prefill: cos_sim={cos_vs_full}"
            );
            0.99995
        };
        assert!(
            cos_chunked >= chunked_tol,
            "chunked prefill disagreed with M=1 decode: cos_sim={cos_chunked}"
        );

        // 4. Prefix-cache `Hy4Checkpoint` snapshot after 18 tokens (post-SWA wrap + unaligned 18 = 4*4 + 2 DSA tail!)
        //    and restore into a fresh session for the remaining 6 tokens -> bit-exact match!
        let mut sess_prefix = chunked_model.new_session().unwrap();
        let _ = chunked_model
            .forward(&mut sess_prefix, &seq[..18], Hy4LogitMode::LastToken)
            .unwrap();
        let ckpt = sess_prefix.snapshot_checkpoint();
        assert_eq!(ckpt.pos(), 18);
        assert!(ckpt.byte_len() > 0);
        let cont_orig = chunked_model
            .forward(&mut sess_prefix, &seq[18..], Hy4LogitMode::LastToken)
            .unwrap();

        let mut sess_restored = chunked_model.new_session().unwrap();
        sess_restored.restore_checkpoint(&ckpt).unwrap();
        let cont_restored = chunked_model
            .forward(&mut sess_restored, &seq[18..], Hy4LogitMode::LastToken)
            .unwrap();
        assert_eq!(
            cont_orig, cont_restored,
            "prefix-cache restore must produce bit-identical logits"
        );
        assert!(cosine_similarity(&cont_restored, cpu_last) >= 0.9999);

        // 5. Multi-lane continuous batching decode (`B = 3` lanes at different context lengths:
        //    lane 0 at pos 5, lane 1 at pos 18, lane 2 at pos 23 in DSA sparse regime!):
        let mut lane0 = model.new_session().unwrap();
        let mut lane1 = model.new_session().unwrap();
        let mut lane2 = model.new_session().unwrap();
        let _ = model
            .forward(&mut lane0, &seq[..5], Hy4LogitMode::LastToken)
            .unwrap();
        let _ = model
            .forward(&mut lane1, &seq[..18], Hy4LogitMode::LastToken)
            .unwrap();
        let _ = model
            .forward(&mut lane2, &seq[..23], Hy4LogitMode::LastToken)
            .unwrap();

        let mut ref0 = model.new_session().unwrap();
        let mut ref1 = model.new_session().unwrap();
        let mut ref2 = model.new_session().unwrap();
        ref0.restore_checkpoint(&lane0.snapshot_checkpoint())
            .unwrap();
        ref1.restore_checkpoint(&lane1.snapshot_checkpoint())
            .unwrap();
        ref2.restore_checkpoint(&lane2.snapshot_checkpoint())
            .unwrap();
        let expected0 = model
            .forward(&mut ref0, &[seq[5]], Hy4LogitMode::LastToken)
            .unwrap();
        let expected1 = model
            .forward(&mut ref1, &[seq[18]], Hy4LogitMode::LastToken)
            .unwrap();
        let expected2 = model
            .forward(&mut ref2, &[seq[23]], Hy4LogitMode::LastToken)
            .unwrap();

        let mut batch_lanes = [
            (&mut lane0, seq[5]),
            (&mut lane1, seq[18]),
            (&mut lane2, seq[23]),
        ];
        let batched_logits = model.forward_decode_lanes(&mut batch_lanes).unwrap();
        assert_eq!(batched_logits.len(), 3 * vocab);
        assert!(cosine_similarity(&batched_logits[0..vocab], &expected0) >= 0.99999);
        assert!(cosine_similarity(&batched_logits[vocab..2 * vocab], &expected1) >= 0.99999);
        assert!(cosine_similarity(&batched_logits[2 * vocab..3 * vocab], &expected2) >= 0.99999);

        // 6. `MoeSlotPool` streamed expert execution across `50%` (`8` slots), `25%` (`4 == top_k` slots),
        //    and both `MetalIoTransport` and `PreadTransport`, verifying SplitHalves interleave + multi-wave parity!
        for &(slots, force_pread) in &[(8usize, false), (4usize, false), (4usize, true)] {
            // 2 MoE layers * `slots` * `6912` bytes/expert + `18448` bytes shared split staging:
            let cap_bytes = 2 * slots * 6912 + 18448;
            let mut opts = Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32)
                .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap_bytes));
            opts.force_pread_transport = force_pread;
            let mut streamed = Hy4FlashModel::open_with_options(&dir, opts).unwrap().0;
            assert!(streamed.residency_plan().is_streamed());
            assert_eq!(streamed.residency_plan().layer_slots, vec![slots, slots]);

            if slots == 8 && !force_pread {
                // Verify v2 `ExpertHotsetProfile` (`sorted_mass`) concave slot distribution flows
                // into `residency_plan().layer_slots` via `Hy4OpenOptions::with_hotset_profile`.
                let flat_mass = vec![1.0f32 / 16.0; 16];
                let mut sharp_mass = vec![0.001f32; 16];
                sharp_mass[0] = 1.0 - 0.001 * 15.0;
                let skewed_profile = ExpertHotsetProfile {
                    version: EXPERT_HOTSET_VERSION,
                    weights_digest: "hy4-concave-test".to_owned(),
                    num_layers: 2,
                    num_experts: 16,
                    layers: vec![
                        blocks::LayerHotset {
                            layer: 0,
                            hot_experts: (0..16u32).collect(),
                            sorted_mass: flat_mass,
                        },
                        blocks::LayerHotset {
                            layer: 1,
                            hot_experts: (0..16u32).collect(),
                            sorted_mass: sharp_mass,
                        },
                    ],
                };
                let concave_opts = Hy4OpenOptions::new()
                    .with_max_context_tokens(128)
                    .with_max_batch_tokens(32)
                    .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap_bytes))
                    .with_hotset_profile(Some(&skewed_profile));
                let concave = Hy4FlashModel::open_with_options(&dir, concave_opts)
                    .unwrap()
                    .0;
                let concave_slots = &concave.residency_plan().layer_slots;
                assert_eq!(concave_slots.len(), 2);
                assert!(
                    concave_slots[0] > concave_slots[1],
                    "expected flat layer 0 ({}) > sharp layer 1 ({}) under v2 sorted_mass: {:?}",
                    concave_slots[0],
                    concave_slots[1],
                    concave_slots
                );
            }

            // Prefill parity (`T = 24`):
            let mut s_prefill = streamed.new_session().unwrap();
            let st_prefill_logits = streamed
                .forward(&mut s_prefill, &seq, Hy4LogitMode::LastToken)
                .unwrap();
            let cos_st_prefill = cosine_similarity(&st_prefill_logits, &insp.last_logits);
            assert!(
                cos_st_prefill >= 0.99999,
                "streamed prefill (slots={slots}, pread={force_pread}) cos_sim={cos_st_prefill}"
            );

            // Decode parity (`M = 1` over 4 steps -> 100% greedy token match vs FullResident):
            let mut full_dec = model.new_session().unwrap();
            full_dec
                .restore_checkpoint(&s_prefill.snapshot_checkpoint())
                .unwrap();
            let mut tok = 11u32;
            for _ in 0..4 {
                let lf = model
                    .forward(&mut full_dec, &[tok], Hy4LogitMode::LastToken)
                    .unwrap();
                let ls = streamed
                    .forward(&mut s_prefill, &[tok], Hy4LogitMode::LastToken)
                    .unwrap();
                assert!(
                    cosine_similarity(&lf, &ls) >= 0.99999,
                    "streamed M=1 decode (slots={slots}, pread={force_pread}) drifted"
                );
                let greedy_f = lf
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                let greedy_s = ls
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                assert_eq!(greedy_f, greedy_s, "streamed greedy mismatch");
                tok = greedy_f;
            }

            // 6b. Expert hotset export -> atomic JSON save -> validated reload -> Probation prewarm
            //     -> 100.0% bit-exact greedy parity vs FullResident (both MetalIO & Pread)!
            assert!(!model.is_expert_streamed());
            assert!(model.expert_hotset_geometry().is_none());
            assert_eq!(model.expert_hotset_routed_tokens(), 0);
            assert!(model.export_expert_hotset("hy4-digest", 1).is_none());

            assert!(streamed.is_expert_streamed());
            let (hot_layers, hot_experts) = streamed
                .expert_hotset_geometry()
                .expect("streamed hy4 geometry");
            assert_eq!(hot_layers, 2);
            assert_eq!(hot_experts, 16);
            assert_eq!(streamed.expert_hotset_routed_tokens(), seq.len() as u64 + 4);
            assert!(streamed.export_expert_hotset("hy4-digest", 1000).is_none());
            let exported = streamed
                .export_expert_hotset("hy4-digest", 16)
                .expect("hotset exported");
            assert_eq!(exported.version, EXPERT_HOTSET_VERSION);
            assert!(
                exported
                    .layers
                    .iter()
                    .all(|lh| lh.sorted_mass.len() == hot_experts),
                "Hy4 Hotset v2 must persist full-length sorted_mass per layer"
            );
            let hotset_path = dir.join(EXPERT_HOTSET_FILENAME);
            exported.save_atomic(&hotset_path).unwrap();
            let loaded = ExpertHotsetProfile::load_validated(
                &hotset_path,
                "hy4-digest",
                hot_layers,
                hot_experts,
            )
            .expect("validated hy4 hotset reload");

            let mut pre_opts = Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32)
                .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap_bytes));
            pre_opts.force_pread_transport = force_pread;
            let mut prewarmed = Hy4FlashModel::open_with_options(&dir, pre_opts).unwrap().0;
            let loaded_count = prewarmed.prewarm_expert_hotset(&loaded);
            assert!(
                loaded_count > 0,
                "expected prewarmed experts for slots={slots} pread={force_pread}"
            );
            {
                let st = prewarmed.moe_stream.as_ref().unwrap();
                for cache in &st.caches {
                    assert_eq!(cache.pinned_slot_count(), 0);
                    for eid in 0..cache.num_experts() as u32 {
                        assert!(
                            !cache.is_protected(eid),
                            "prewarmed hy4 expert {eid} must start in Probation"
                        );
                    }
                }
            }

            let mut s_pre = prewarmed.new_session().unwrap();
            let pre_prefill_logits = prewarmed
                .forward(&mut s_pre, &seq, Hy4LogitMode::LastToken)
                .unwrap();
            assert!(
                cosine_similarity(&pre_prefill_logits, &insp.last_logits) >= 0.99999,
                "prewarmed hy4 prefill drifted (slots={slots}, pread={force_pread})"
            );
            let mut full_dec2 = model.new_session().unwrap();
            full_dec2
                .restore_checkpoint(&s_pre.snapshot_checkpoint())
                .unwrap();
            let mut tok2 = 11u32;
            for _ in 0..4 {
                let lf = model
                    .forward(&mut full_dec2, &[tok2], Hy4LogitMode::LastToken)
                    .unwrap();
                let lp = prewarmed
                    .forward(&mut s_pre, &[tok2], Hy4LogitMode::LastToken)
                    .unwrap();
                assert!(cosine_similarity(&lf, &lp) >= 0.99999);
                let greedy_f = lf
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                let greedy_p = lp
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                assert_eq!(greedy_f, greedy_p, "prewarmed hy4 greedy mismatch");
                tok2 = greedy_f;
            }

            // 6c. Mid-forward `IoError` fault injection -> 0 leaked pins + clean recovery.
            if slots == 4 && !force_pread {
                prewarmed.inject_stream_io_fault_after(0);
                let mut s_fault = prewarmed.new_session().unwrap();
                let fault_res = prewarmed.forward(&mut s_fault, &seq, Hy4LogitMode::LastToken);
                assert!(fault_res.is_err(), "injected IoError must fail forward");
                assert_eq!(
                    prewarmed.total_pinned_stream_slots(),
                    0,
                    "mid-forward IoError must release all slot pins"
                );
                let mut s_recover = prewarmed.new_session().unwrap();
                let rec_logits = prewarmed
                    .forward(&mut s_recover, &seq, Hy4LogitMode::LastToken)
                    .unwrap();
                assert!(
                    cosine_similarity(&rec_logits, &insp.last_logits) >= 0.99999,
                    "recovery forward after IoError must match FullResident"
                );
            }
        }

        // 6d. Context-First `Auto` lazy open (`0` cold reads) -> Identity-Slot in-place
        //     `FullResident` promotion transition + `with_auto_expert_pool_cap_bytes` check.
        let mut auto_model = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32),
        )
        .unwrap()
        .0;
        assert!(auto_model.residency_plan().is_identity_full_capacity());
        assert_eq!(auto_model.stream_bytes_read(), 0);
        assert!(!auto_model.is_fully_promoted_resident());
        let mut s_auto = auto_model.new_session().unwrap();
        let auto_pf = auto_model
            .forward(&mut s_auto, &seq, Hy4LogitMode::LastToken)
            .unwrap();
        assert!(
            cosine_similarity(&auto_pf, &insp.last_logits) >= 0.99999,
            "Auto Identity-Slot prefill must match FullResident"
        );
        assert!(auto_model.stream_bytes_read() > 0);
        let mut full_after = model.new_session().unwrap();
        full_after
            .restore_checkpoint(&s_auto.snapshot_checkpoint())
            .unwrap();
        let mut auto_tok = 11u32;
        for _ in 0..6 {
            let lf = model
                .forward(&mut full_after, &[auto_tok], Hy4LogitMode::LastToken)
                .unwrap();
            let la = auto_model
                .forward(&mut s_auto, &[auto_tok], Hy4LogitMode::LastToken)
                .unwrap();
            assert!(cosine_similarity(&lf, &la) >= 0.99999);
            auto_tok = lf
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
        }
        if !auto_model.is_fully_promoted_resident() {
            let (n_layers, n_experts) = auto_model.expert_hotset_geometry().unwrap();
            let all_eids: Vec<u32> = (0..n_experts as u32).collect();
            let full_profile = ExpertHotsetProfile {
                version: EXPERT_HOTSET_VERSION,
                weights_digest: "hy4-promo-complete".to_owned(),
                num_layers: n_layers,
                num_experts: n_experts,
                layers: (0..n_layers)
                    .map(|layer| LayerHotset {
                        layer,
                        hot_experts: all_eids.clone(),
                        sorted_mass: Vec::new(),
                    })
                    .collect(),
            };
            let _ = auto_model.prewarm_expert_hotset(&full_profile);
        }
        assert!(
            auto_model.is_fully_promoted_resident(),
            "Hy4 Auto Identity-Slot model must promote to FullResident once populated"
        );
        // Verify post-promotion zero-indirection decode matches ForceResident.
        let lf_post = model
            .forward(&mut full_after, &[auto_tok], Hy4LogitMode::LastToken)
            .unwrap();
        let la_post = auto_model
            .forward(&mut s_auto, &[auto_tok], Hy4LogitMode::LastToken)
            .unwrap();
        assert!(cosine_similarity(&lf_post, &la_post) >= 0.99999);
        let half_cap = auto_model.residency_plan().shared_staging_bytes
            + auto_model.residency_plan().total_pool_bytes / 2;
        let auto_capped = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32)
                .with_auto_expert_pool_cap_bytes(Some(half_cap)),
        )
        .unwrap()
        .0;
        assert!(auto_capped.residency_plan().total_streamed_bytes() <= half_cap);
        assert_eq!(auto_capped.stream_bytes_read(), 0);

        // 7. Reject OOV tokens and context overflow cleanly without panicking:
        let mut s_err = model.new_session_with_context(16).unwrap();
        assert!(matches!(
            model.forward(&mut s_err, &[], Hy4LogitMode::LastToken),
            Err(Hy4ModelError::EmptyInput)
        ));
        assert!(matches!(
            model.forward(&mut s_err, &[999], Hy4LogitMode::LastToken),
            Err(Hy4ModelError::TokenOutOfVocabulary {
                token: 999,
                vocab_size: 64
            })
        ));
        assert!(matches!(
            model.forward(&mut s_err, &seq, Hy4LogitMode::LastToken),
            Err(Hy4ModelError::ContextExceeded {
                requested: 24,
                limit: 16
            })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_synthetic_dfly2_dir(dfly_dir: &Path, with_confidence_head: bool) {
        std::fs::create_dir_all(dfly_dir).unwrap();
        let cfg = json!({
            "model_type": "hy_v4_flash_dfly",
            "block_size": 5,
            "num_hidden_layers": 2,
            "num_target_layers": 3,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1_000_000.0,
            "mrope_interleaved": true,
            "mrope_section": [12, 10, 10],
            "target_kv_layers": [0, 1],
            "target_index_layer": [0, 1],
            "target_layer_ids": [0, 1, 3],
            "target_index_topk": 16,
            "index_compress_ratio": 4,
            "index_group_topk": 4,
            "index_head_dim": 128,
            "index_num_heads": 4,
            "mask_token_id": 59,
            "mtp_fusion": "slot0",
            "enable_hidden_correction": true,
            "quantization_config": { "group_size": 64 }
        });
        std::fs::write(dfly_dir.join("config.json"), cfg.to_string()).unwrap();

        let h = 64usize;
        let nh = 2usize;
        let qk_dim = 128usize;
        let kv_row = 128usize;
        let v_total = nh * 64;
        let inter = 128usize;
        let mut sw = SafetensorsWriter::new();
        sw.add_q4_2d(
            "mtp_fusion.eh_proj",
            h,
            2 * h,
            &rand_f32_vec(701, h * 2 * h, 0.2),
        );
        sw.add_bf16("mtp_fusion.enorm.weight", &[h], &vec![1.0f32; h]);
        sw.add_bf16("mtp_fusion.hnorm.weight", &[h], &vec![1.0f32; h]);
        sw.add_bf16("mtp_fusion.gate", &[h], &vec![0.5f32; h]);

        sw.add_bf16(
            "hidden_correction.embed_norm.weight",
            &[h],
            &vec![1.0f32; h],
        );
        sw.add_bf16(
            "hidden_correction.hidden_norm.weight",
            &[h],
            &vec![1.0f32; h],
        );
        sw.add_q4_2d(
            "hidden_correction.gate_proj",
            h,
            2 * h,
            &rand_f32_vec(710, h * 2 * h, 0.2),
        );
        sw.add_q4_2d(
            "hidden_correction.up_proj",
            h,
            2 * h,
            &rand_f32_vec(711, h * 2 * h, 0.2),
        );
        sw.add_q4_2d(
            "hidden_correction.down_proj",
            h,
            h,
            &rand_f32_vec(712, h * h, 0.2),
        );

        sw.add_bf16("final_norm.weight", &[h], &vec![1.0f32; h]);
        if with_confidence_head {
            sw.add_bf16(
                "confidence_head.weight",
                &[1, h],
                &rand_f32_vec(719, h, 0.2),
            );
        }

        for d in 0..2usize {
            let seed = 800 + (d as u64) * 50;
            let p = format!("layers.{d}");
            sw.add_bf16(
                &format!("{p}.input_layernorm.weight"),
                &[h],
                &vec![1.0f32; h],
            );
            sw.add_bf16(
                &format!("{p}.post_attention_layernorm.weight"),
                &[h],
                &vec![1.0f32; h],
            );
            sw.add_q4_2d(
                &format!("{p}.self_attn.q_a_proj"),
                64,
                h,
                &rand_f32_vec(seed + 1, 64 * h, 0.2),
            );
            sw.add_bf16(
                &format!("{p}.self_attn.q_a_layernorm.weight"),
                &[64],
                &vec![1.0f32; 64],
            );
            sw.add_q4_2d(
                &format!("{p}.self_attn.q_b_proj"),
                nh * qk_dim,
                64,
                &rand_f32_vec(seed + 2, nh * qk_dim * 64, 0.2),
            );
            sw.add_q4_2d(
                &format!("{p}.self_attn.kv_a_proj_with_mqa"),
                kv_row,
                h,
                &rand_f32_vec(seed + 3, kv_row * h, 0.2),
            );
            sw.add_bf16(
                &format!("{p}.self_attn.kv_a_layernorm.weight"),
                &[64],
                &vec![1.0f32; 64],
            );
            sw.add_q4_3d(
                &format!("{p}.self_attn.embed_q"),
                nh,
                64,
                64,
                &rand_f32_vec(seed + 4, nh * 64 * 64, 0.2),
            );
            sw.add_q4_3d(
                &format!("{p}.self_attn.unembed_out"),
                nh,
                64,
                64,
                &rand_f32_vec(seed + 5, nh * 64 * 64, 0.2),
            );
            sw.add_q4_2d(
                &format!("{p}.self_attn.linear_gate"),
                v_total,
                h,
                &rand_f32_vec(seed + 6, v_total * h, 0.2),
            );
            sw.add_q4_2d(
                &format!("{p}.self_attn.o_proj"),
                h,
                v_total,
                &rand_f32_vec(seed + 7, h * v_total, 0.2),
            );
            sw.add_bf16(
                &format!("{p}.self_attn.post_proj_norm.weight"),
                &[h],
                &vec![1.0f32; h],
            );
            sw.add_bf16(
                &format!("{p}.self_attn.learnable_sink_param"),
                &[nh],
                &vec![0.0f32; nh],
            );

            sw.add_q4_2d(
                &format!("{p}.mlp.gate_proj"),
                inter,
                h,
                &rand_f32_vec(seed + 8, inter * h, 0.2),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.up_proj"),
                inter,
                h,
                &rand_f32_vec(seed + 9, inter * h, 0.2),
            );
            sw.add_q4_2d(
                &format!("{p}.mlp.down_proj"),
                h,
                inter,
                &rand_f32_vec(seed + 10, h * inter, 0.2),
            );
        }

        sw.write(&dfly_dir.join("model.safetensors"));
    }

    fn argmax_row(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap()
            .0 as u32
    }

    #[test]
    fn dfly2_chain_tree8_and_multi_lane_verify_lossless_parity_gpu() {
        use crate::dfly2::{Dfly2DraftOptions, Dfly2Drafter};

        let dir =
            std::env::temp_dir().join(format!("genie-hy4-dfly2-parity-{}", std::process::id()));
        let _oracle = MiniCpuOracle::build_fixture(&dir);
        let mut model = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32)
                .with_max_lanes(4),
        )
        .unwrap()
        .0;

        let prompt: Vec<u32> = (0..10).map(|i| ((i * 5 + 3) % 58) as u32).collect();
        let gen_steps = 16usize; // Crosses `pos = 16` sparse DSA threshold!
        let vocab = 64usize;

        // Ground-truth plain 1-token greedy decode baseline:
        let mut base_sess = model.new_session().unwrap();
        let base_first = argmax_row(
            &model
                .forward(&mut base_sess, &prompt, Hy4LogitMode::LastToken)
                .unwrap(),
        );
        let mut expected_tokens = vec![base_first];
        let mut cur_tok = base_first;
        for _ in 1..gen_steps {
            let logits = model
                .forward(&mut base_sess, &[cur_tok], Hy4LogitMode::LastToken)
                .unwrap();
            cur_tok = argmax_row(&logits);
            expected_tokens.push(cur_tok);
        }

        // Test both `confidence_head = None` (real checkpoint) and `Some` (optional head),
        // across both linear chain and branched Tree-8 verification + compaction:
        for &(with_conf, enable_tree) in &[(false, false), (false, true), (true, true)] {
            let dfly_dir = dir.join(format!("dfly_{with_conf}_{enable_tree}"));
            write_synthetic_dfly2_dir(&dfly_dir, with_conf);
            let mut drafter =
                Dfly2Drafter::open(model.device(), &dfly_dir, model.config()).unwrap();

            let mut sess = model.new_session().unwrap();
            sess.enable_dfly_capture(model.device(), drafter.target_index_layers(), 16)
                .unwrap();
            let first = argmax_row(
                &model
                    .forward(&mut sess, &prompt, Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            assert_eq!(first, expected_tokens[0]);

            let mut spec_tokens = vec![first];
            let mut anchor = first;
            while spec_tokens.len() < gen_steps {
                let remaining = gen_steps - spec_tokens.len();
                let tree = drafter
                    .draft_tree(
                        &model,
                        &sess,
                        anchor,
                        Dfly2DraftOptions {
                            max_verify_nodes: (remaining + 1).min(8),
                            enable_tree,
                            shortlist_size: 32,
                            early_cut: 0.0,
                            ..Dfly2DraftOptions::default()
                        },
                    )
                    .unwrap();
                assert!(tree.len() >= 2 && tree.len() <= 8);

                let n = tree.len();
                let mut host_logits = vec![0.0f32; n * vocab];
                model
                    .forward_tree_verify_gpu(&mut sess, &tree.tokens, &tree.parents, |_, _| Ok(()))
                    .unwrap();
                let raw = &model.ws.logits_out.as_bytes()[..n * vocab * 4];
                for (dst, c) in host_logits.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*c);
                }
                let argmax: Vec<u32> = (0..n)
                    .map(|r| argmax_row(&host_logits[r * vocab..(r + 1) * vocab]))
                    .collect();
                let (accepted, emitted) = tree.verify_greedy(&argmax, |_| false);
                model
                    .commit_tree_path(&mut sess, &tree.tokens, &accepted, tree.is_branched)
                    .unwrap();
                for &t in &emitted {
                    if spec_tokens.len() < gen_steps {
                        spec_tokens.push(t);
                    }
                }
                anchor = *emitted.last().unwrap();
            }
            assert_eq!(
                spec_tokens, expected_tokens,
                "DFly2 greedy mismatch (with_conf={with_conf}, enable_tree={enable_tree})"
            );
        }

        // Force a branched Tree-8 where the winning path takes the SECOND branch (node 2 -> node 4)
        // across the sparse DSA boundary, verifying compaction preserves exact KV/IVG/pooled state:
        {
            let mut branch_sess = model.new_session().unwrap();
            let first = argmax_row(
                &model
                    .forward(&mut branch_sess, &prompt, Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            let mut anchor = first;
            let mut idx = 0usize;
            while idx + 3 < expected_tokens.len() {
                let t1 = expected_tokens[idx + 1];
                let t2 = expected_tokens[idx + 2];
                let wrong1 = (t1 + 1) % 58;
                let wrong2 = (t2 + 1) % 58;
                // Root 0 = anchor; child 1 = wrong1 (parent 0); child 2 = t1 (parent 0);
                // child 3 = wrong2 (parent 1); child 4 = t2 (parent 2) -> winning path [0, 2, 4]!
                let tree_tokens = [anchor, wrong1, t1, wrong2, t2];
                let tree_parents = [-1i8, 0, 0, 1, 2];
                model
                    .forward_tree_verify_gpu(
                        &mut branch_sess,
                        &tree_tokens,
                        &tree_parents,
                        |_, _| Ok(()),
                    )
                    .unwrap();
                let raw = &model.ws.logits_out.as_bytes()[..5 * vocab * 4];
                let logits: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                assert_eq!(argmax_row(&logits[0..vocab]), t1);
                assert_eq!(argmax_row(&logits[2 * vocab..3 * vocab]), t2);
                let bonus = argmax_row(&logits[4 * vocab..5 * vocab]);
                assert_eq!(bonus, expected_tokens[idx + 3]);

                model
                    .commit_tree_path(&mut branch_sess, &tree_tokens, &[0, 2, 4], true)
                    .unwrap();
                anchor = bonus;
                idx += 3;
            }
        }

        // Multi-lane concurrent speculative verify (2 lanes at different positions, one dense
        // and one sparse DSA, with branched trees):
        {
            let prompt_b: Vec<u32> = (0..18).map(|i| ((i * 3 + 7) % 58) as u32).collect();
            let mut ref_a = model.new_session().unwrap();
            let mut ref_b = model.new_session().unwrap();
            let a0 = argmax_row(
                &model
                    .forward(&mut ref_a, &prompt, Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            let b0 = argmax_row(
                &model
                    .forward(&mut ref_b, &prompt_b, Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            let a1 = argmax_row(
                &model
                    .forward(&mut ref_a, &[a0], Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            let a2 = argmax_row(
                &model
                    .forward(&mut ref_a, &[a1], Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            let b1 = argmax_row(
                &model
                    .forward(&mut ref_b, &[b0], Hy4LogitMode::LastToken)
                    .unwrap(),
            );
            let b2 = argmax_row(
                &model
                    .forward(&mut ref_b, &[b1], Hy4LogitMode::LastToken)
                    .unwrap(),
            );

            let mut lane_a = model.new_session().unwrap();
            let mut lane_b = model.new_session().unwrap();
            let _ = model
                .forward(&mut lane_a, &prompt, Hy4LogitMode::LastToken)
                .unwrap();
            let _ = model
                .forward(&mut lane_b, &prompt_b, Hy4LogitMode::LastToken)
                .unwrap();

            let toks_a = [a0, (a1 + 1) % 58, a1];
            let par_a = [-1i8, 0, 0];
            let toks_b = [b0, b1, (b2 + 1) % 58];
            let par_b = [-1i8, 0, 1];
            let mut vlanes = [
                Hy4VerifyLane {
                    session: &mut lane_a,
                    tokens: &toks_a,
                    parents: &par_a,
                },
                Hy4VerifyLane {
                    session: &mut lane_b,
                    tokens: &toks_b,
                    parents: &par_b,
                },
            ];
            model
                .forward_multi_lane_verify_gpu(&mut vlanes, |_, _| Ok(()))
                .unwrap();
            let raw = &model.ws.logits_out.as_bytes()[..6 * vocab * 4];
            let logits: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            assert_eq!(argmax_row(&logits[0..vocab]), a1);
            assert_eq!(argmax_row(&logits[2 * vocab..3 * vocab]), a2);
            assert_eq!(argmax_row(&logits[3 * vocab..4 * vocab]), b1);
            assert_eq!(argmax_row(&logits[4 * vocab..5 * vocab]), b2);

            let mut commits = [
                Hy4VerifyCommit {
                    session: &mut lane_a,
                    tree_tokens: &toks_a,
                    accepted_nodes: &[0, 2],
                    row_offset: 0,
                    is_branched: true,
                },
                Hy4VerifyCommit {
                    session: &mut lane_b,
                    tree_tokens: &toks_b,
                    accepted_nodes: &[0, 1],
                    row_offset: 3,
                    is_branched: false,
                },
            ];
            model.commit_multi_lane_tree_paths(&mut commits).unwrap();
            assert_eq!(lane_a.pos(), prompt.len() + 2);
            assert_eq!(lane_b.pos(), prompt_b.len() + 2);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multimodal_4stream_ihc_mrope_and_engram_masking_gpu() {
        use crate::vision::{build_hy4_mrope_positions, Hy4ImageGrid};

        let dir = std::env::temp_dir().join(format!("genie-hy4-mm-test-{}", std::process::id()));
        let _oracle = MiniCpuOracle::build_fixture(&dir);
        // Patch config.json to declare vision special token IDs inside `vocab_size = 64`.
        let cfg_path = dir.join("config.json");
        let mut cfg_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        cfg_val["image_start_token_id"] = json!(60);
        cfg_val["image_token_id"] = json!(61);
        cfg_val["image_end_token_id"] = json!(62);
        cfg_val["image_newline_token_id"] = json!(63);
        std::fs::write(&cfg_path, cfg_val.to_string()).unwrap();

        let mut model = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(32)
                .with_max_lanes(2),
        )
        .unwrap()
        .0;

        // 2x2 merged image -> 2 * (2 + 1) = 6 visual body tokens (4 image_pad + 2 image_newline).
        let grid = Hy4ImageGrid {
            height: 56,
            width: 56,
            grid_h: 4,
            grid_w: 4,
            merged_h: 2,
            merged_w: 2,
            patch_size: 14,
            spatial_merge_size: 2,
        };
        let prompt = vec![
            5u32, 6, 60, // text + image_start
            61, 61, 63, // row 0: 2 pads + newline
            61, 61, 63, // row 1: 2 pads + newline
            62, 7, 8, // image_end + text
        ];
        let mrope = build_hy4_mrope_positions(&prompt, 61, Some(63), &[grid]).unwrap();
        assert_ne!(mrope.rope_delta, 0);

        let vis_a = model
            .device()
            .buffer_from_bytes(&f32_slice_to_bytes(&rand_f32_vec(9001, 6 * 64, 0.8)))
            .unwrap();
        let vis_b = model
            .device()
            .buffer_from_bytes(&f32_slice_to_bytes(&rand_f32_vec(9002, 6 * 64, 0.8)))
            .unwrap();

        let mut s_a = model.new_session().unwrap();
        let logits_a = model
            .forward_multimodal(
                &mut s_a,
                &prompt,
                Hy4MultimodalInput {
                    mrope: &mrope,
                    visual_embeddings: &vis_a,
                },
                Hy4LogitMode::LastToken,
            )
            .unwrap();
        assert_eq!(s_a.rope_delta(), mrope.rope_delta);

        let mut s_b = model.new_session().unwrap();
        let logits_b = model
            .forward_multimodal(
                &mut s_b,
                &prompt,
                Hy4MultimodalInput {
                    mrope: &mrope,
                    visual_embeddings: &vis_b,
                },
                Hy4LogitMode::LastToken,
            )
            .unwrap();
        // Distinct visual embeddings MUST affect LM output logits via 4-stream iHC injection.
        let max_diff = logits_a
            .iter()
            .zip(logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "visual embeddings failed to influence logits (max_diff={max_diff})"
        );

        // Verify post-prompt `rope_delta != 0` decode works in single-lane and multi-lane modes.
        let tok1 = argmax_row(&logits_a);
        let single_next = model
            .forward(&mut s_a, &[tok1], Hy4LogitMode::LastToken)
            .unwrap();
        assert!(single_next.iter().all(|v| v.is_finite()));

        // Verify Engram masks out all vision special tokens (`60..=63`):
        let rt = model.engram_rt.as_ref().unwrap();
        let full_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let batches = rt
            .prepare_and_prefetch_contiguous(&full_i32, 0, full_i32.len())
            .unwrap();
        let nh = rt.hasher.num_heads();
        for (pos, &tok) in prompt.iter().enumerate() {
            let row_valid = &batches[0].valid_u8[pos * nh..(pos + 1) * nh];
            if (60..=63).contains(&tok) {
                assert!(
                    row_valid.iter().all(|&v| v == 0),
                    "Engram valid mask must be all-zero on vision token {tok} at pos {pos}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod stream_staging_tests {
    use super::*;

    #[test]
    fn split_staging_capacity_scales_with_budget_and_clamps() {
        // Real Hy4-flash Q4G64 split W13 (~2.53 MiB/expert, 512 experts, top-16) -> 101 experts.
        let hy4_cap = split_staging_capacity_experts(2_654_208, 16, 512);
        assert_eq!(hy4_cap, 101);
        // Very small experts clamp to MAX_SPLIT_STAGING_EXPERTS (128).
        assert_eq!(split_staging_capacity_experts(16_384, 16, 512), 128);
        // Tiny test fixture clamps to num_experts (8).
        assert_eq!(split_staging_capacity_experts(16_384, 2, 8), 8);
        // Huge expert never drops below top_k (16).
        assert_eq!(
            split_staging_capacity_experts(32 * 1024 * 1024, 16, 512),
            16
        );
        // Zero split bytes (non-split) returns top_k.
        assert_eq!(split_staging_capacity_experts(0, 16, 512), 16);
    }
}

#[cfg(test)]
mod checkpoint_codec_tests {
    use super::*;

    fn sample_mixed_checkpoint() -> Hy4Checkpoint {
        let pos = 18usize;
        let kv_row_dim = 16usize;
        let row_bytes = kv_row_dim * 2;
        let swa_start = 10usize;
        let swa_keep = pos - swa_start;
        let swa_window: Vec<u8> = (0..(swa_keep * row_bytes))
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        let dsa_kv: Vec<u8> = (0..(pos * row_bytes))
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();
        let dsa_ivg: Vec<u8> = (0..(pos * DSA_IVG_ROW_DIM * 2))
            .map(|i| ((i * 13 + 11) & 0xff) as u8)
            .collect();
        let completed_pools = pos / DSA_POOL_RATIO;
        let dsa_pooled: Vec<u8> = (0..(completed_pools * DSA_IDX_DIM * 2))
            .map(|i| ((i * 29 + 5) & 0xff) as u8)
            .collect();

        let mrope_positions: Vec<[i32; 3]> =
            (0..pos as i32).map(|p| [p, p * 2 - 3, p + 100]).collect();
        let token_history: Vec<i32> = (0..pos as i32).map(|p| 1000 + p * 7).collect();
        let byte_len = token_history.len() * size_of::<i32>()
            + mrope_positions.len() * size_of::<[i32; 3]>()
            + swa_window.len()
            + dsa_kv.len()
            + dsa_ivg.len()
            + dsa_pooled.len();

        Hy4Checkpoint {
            pos,
            rope_delta: -4,
            mrope_positions,
            token_history,
            layers: vec![
                CheckpointLayerData::Swa {
                    start_pos: swa_start,
                    window_rows_f16: swa_window,
                },
                CheckpointLayerData::Dsa {
                    kv_f16: dsa_kv,
                    ivg_f16: dsa_ivg,
                    pooled_f16: dsa_pooled,
                },
            ],
            byte_len,
        }
    }

    #[test]
    fn hy4_checkpoint_binary_roundtrip_preserves_all_fields() {
        let original = sample_mixed_checkpoint();
        let encoded = original.to_bytes();
        let decoded = Hy4Checkpoint::from_bytes(&encoded).expect("valid checkpoint must decode");
        assert_eq!(decoded, original);
        assert_eq!(decoded.pos(), 18);
        assert_eq!(decoded.rope_delta(), -4);
        assert_eq!(decoded.mrope_positions().len(), 18);
        assert_eq!(decoded.token_history().len(), 18);
        assert_eq!(decoded.layer_count(), 2);
        assert_eq!(decoded.byte_len(), original.byte_len());

        // Also test empty mrope_positions + DSA without compressed indexer (`ivg`/`pooled` empty).
        let pos = 8usize;
        let row_bytes = 32usize;
        let kv_only_dsa = vec![0x5au8; pos * row_bytes];
        let swa_rows = vec![0xa5u8; 4 * row_bytes];
        let byte_len = pos * size_of::<i32>() + kv_only_dsa.len() + swa_rows.len();
        let text_ckpt = Hy4Checkpoint {
            pos,
            rope_delta: 0,
            mrope_positions: Vec::new(),
            token_history: (0..pos as i32).collect(),
            layers: vec![
                CheckpointLayerData::Dsa {
                    kv_f16: kv_only_dsa,
                    ivg_f16: Vec::new(),
                    pooled_f16: Vec::new(),
                },
                CheckpointLayerData::Swa {
                    start_pos: 4,
                    window_rows_f16: swa_rows,
                },
            ],
            byte_len,
        };
        let text_bytes = text_ckpt.to_bytes();
        assert_eq!(
            Hy4Checkpoint::from_bytes(&text_bytes).expect("text-only checkpoint roundtrip"),
            text_ckpt
        );

        // Zero-position checkpoint roundtrip.
        let zero_ckpt = Hy4Checkpoint {
            pos: 0,
            rope_delta: 0,
            mrope_positions: Vec::new(),
            token_history: Vec::new(),
            layers: vec![
                CheckpointLayerData::Swa {
                    start_pos: 0,
                    window_rows_f16: Vec::new(),
                },
                CheckpointLayerData::Dsa {
                    kv_f16: Vec::new(),
                    ivg_f16: Vec::new(),
                    pooled_f16: Vec::new(),
                },
            ],
            byte_len: 0,
        };
        assert_eq!(
            Hy4Checkpoint::from_bytes(&zero_ckpt.to_bytes()).expect("zero-pos roundtrip"),
            zero_ckpt
        );
    }

    #[test]
    fn hy4_checkpoint_rejects_every_truncated_prefix_and_trailing_bytes() {
        let ckpt = sample_mixed_checkpoint();
        let encoded = ckpt.to_bytes();
        for cut in 0..encoded.len() {
            assert_eq!(
                Hy4Checkpoint::from_bytes(&encoded[..cut]),
                Err(Hy4CheckpointCodecError::Truncated),
                "prefix of length {cut} / {} must fail with Truncated",
                encoded.len()
            );
        }

        let mut with_trailing = encoded.clone();
        with_trailing.extend_from_slice(&[0xde, 0xad, 0xbe]);
        assert_eq!(
            Hy4Checkpoint::from_bytes(&with_trailing),
            Err(Hy4CheckpointCodecError::TrailingBytes { trailing_bytes: 3 })
        );
    }

    #[test]
    fn hy4_checkpoint_rejects_corrupted_headers_tags_and_inconsistent_lengths() {
        let base = sample_mixed_checkpoint();
        let valid = base.to_bytes();

        // 1. Bad magic.
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xff;
        assert_eq!(
            Hy4Checkpoint::from_bytes(&bad_magic),
            Err(Hy4CheckpointCodecError::InvalidMagic)
        );

        // 2. Unsupported version.
        let mut bad_ver = valid.clone();
        bad_ver[8..10].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            Hy4Checkpoint::from_bytes(&bad_ver),
            Err(Hy4CheckpointCodecError::UnsupportedVersion { found: 99 })
        );

        // 3. Oversized declared byte_len.
        let mut huge_decl = valid.clone();
        let over = (MAX_HY4_CHECKPOINT_BYTES as u64) + 1;
        huge_decl[10..18].copy_from_slice(&over.to_le_bytes());
        assert_eq!(
            Hy4Checkpoint::from_bytes(&huge_decl),
            Err(Hy4CheckpointCodecError::OversizedPayload {
                payload_bytes: over,
                max_bytes: MAX_HY4_CHECKPOINT_BYTES as u64,
            })
        );

        // 4. Declared byte_len mismatch against recomputed payload.
        let mut mismatch_decl = valid.clone();
        mismatch_decl[10..18].copy_from_slice(&(base.byte_len() as u64 + 2).to_le_bytes());
        assert_eq!(
            Hy4Checkpoint::from_bytes(&mismatch_decl),
            Err(Hy4CheckpointCodecError::ByteLenMismatch {
                declared_bytes: base.byte_len() as u64 + 2,
                recomputed_bytes: base.byte_len(),
            })
        );

        // 5. Oversized position.
        let mut huge_pos = valid.clone();
        let bad_pos = (MAX_HY4_CHECKPOINT_TOKENS as u64) + 1;
        huge_pos[18..26].copy_from_slice(&bad_pos.to_le_bytes());
        assert_eq!(
            Hy4Checkpoint::from_bytes(&huge_pos),
            Err(Hy4CheckpointCodecError::OversizedPosition {
                pos_tokens: bad_pos,
                max_tokens: MAX_HY4_CHECKPOINT_TOKENS,
            })
        );

        // 6. Huge untrusted mrope_positions count (`u64::MAX`) must fail cleanly without OOM/panic.
        let mut huge_mrope_cnt = valid.clone();
        huge_mrope_cnt[30..38].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Hy4Checkpoint::from_bytes(&huge_mrope_cnt).is_err());

        // 7. Inconsistent mrope_positions count (neither 0 nor pos).
        let mut bad_mrope = base.clone();
        bad_mrope.mrope_positions.pop();
        assert!(matches!(
            Hy4Checkpoint::from_bytes(&bad_mrope.to_bytes()),
            Err(Hy4CheckpointCodecError::InconsistentPayload(_))
        ));

        // 8. Inconsistent token_history count (disagrees with pos).
        let mut bad_hist = base.clone();
        bad_hist.token_history.pop();
        assert!(matches!(
            Hy4Checkpoint::from_bytes(&bad_hist.to_bytes()),
            Err(Hy4CheckpointCodecError::InconsistentPayload(_))
        ));

        // 9. Zero layers and excessive layers.
        let mut zero_layers = base.clone();
        zero_layers.layers.clear();
        assert_eq!(
            Hy4Checkpoint::from_bytes(&zero_layers.to_bytes()),
            Err(Hy4CheckpointCodecError::InvalidLayerCount {
                layer_count: 0,
                max_layers: MAX_HY4_CHECKPOINT_LAYERS,
            })
        );

        // 10. Unknown layer tag.
        let layer_count_off =
            30 + 8 + base.mrope_positions.len() * 12 + 8 + base.token_history.len() * 4;
        let first_tag_off = layer_count_off + 4;
        let mut bad_tag = valid.clone();
        bad_tag[first_tag_off] = 0x7f;
        assert_eq!(
            Hy4Checkpoint::from_bytes(&bad_tag),
            Err(Hy4CheckpointCodecError::UnknownLayerTag {
                layer_index: 0,
                tag: 0x7f,
            })
        );

        // 11. SWA start_pos > pos.
        let mut bad_swa_start = base.clone();
        bad_swa_start.layers[0] = CheckpointLayerData::Swa {
            start_pos: base.pos + 1,
            window_rows_f16: Vec::new(),
        };
        assert!(matches!(
            Hy4Checkpoint::from_bytes(&bad_swa_start.to_bytes()),
            Err(Hy4CheckpointCodecError::InconsistentPayload(_))
        ));

        // 12. Mismatched kv_row_bytes across layers.
        let mut bad_row_dim = base.clone();
        if let CheckpointLayerData::Swa {
            start_pos,
            window_rows_f16,
        } = &mut bad_row_dim.layers[0]
        {
            let keep = base.pos - *start_pos;
            window_rows_f16.extend(std::iter::repeat_n(0u8, keep * 2));
        }
        assert!(matches!(
            Hy4Checkpoint::from_bytes(&bad_row_dim.to_bytes()),
            Err(Hy4CheckpointCodecError::InconsistentPayload(_))
        ));

        // 13. Bad DSA indexer lengths (wrong ivg length).
        let mut bad_ivg = base;
        if let CheckpointLayerData::Dsa { ivg_f16, .. } = &mut bad_ivg.layers[1] {
            ivg_f16.truncate(ivg_f16.len() - 2);
        }
        assert!(matches!(
            Hy4Checkpoint::from_bytes(&bad_ivg.to_bytes()),
            Err(Hy4CheckpointCodecError::InconsistentPayload(_))
        ));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_captured_hy4_checkpoint_roundtrips_through_bytes_with_bit_exact_logits() {
        let dir =
            std::env::temp_dir().join(format!("genie-hy4-ckpt-codec-gpu-{}", std::process::id()));
        let _oracle = crate::model::tests::MiniCpuOracle::build_fixture(&dir);
        let mut model = Hy4FlashModel::open_with_options(
            &dir,
            Hy4OpenOptions::new()
                .with_max_context_tokens(128)
                .with_max_batch_tokens(16)
                .with_residency_policy(ExpertResidencyPolicy::ForceResident),
        )
        .unwrap()
        .0;

        let seq: Vec<u32> = (0..24).map(|i| ((i * 7 + 3) % 63) as u32).collect();
        let mut sess_orig = model.new_session().unwrap();
        let _ = model
            .forward(&mut sess_orig, &seq[..18], Hy4LogitMode::LastToken)
            .unwrap();
        let ckpt = sess_orig.snapshot_checkpoint();
        let wire = ckpt.to_bytes();
        let decoded = Hy4Checkpoint::from_bytes(&wire).expect("GPU checkpoint must decode");
        assert_eq!(decoded, ckpt);

        let logits_orig = model
            .forward(&mut sess_orig, &seq[18..], Hy4LogitMode::LastToken)
            .unwrap();
        let mut sess_restored = model.new_session().unwrap();
        sess_restored.restore_checkpoint(&decoded).unwrap();
        let logits_restored = model
            .forward(&mut sess_restored, &seq[18..], Hy4LogitMode::LastToken)
            .unwrap();
        assert_eq!(logits_orig, logits_restored);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
