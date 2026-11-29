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
use std::path::Path;
use std::sync::Arc;

use blocks::engram::{
    mask_engram_valid_token_id, EngramError as BlocksEngramError, EngramHasher, EngramModuleSpec,
};
use blocks::{
    plan_moe_residency, ExpertResidencyPolicy, LayerExpertSpec, MoeCacheError, MoeLayerCache,
    UmaResidencyInputs, UmaResidencyPlan,
};
#[cfg(all(test, feature = "device-tests"))]
use metal::io::PreadTransport;
use metal::io::{AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, ShardReadSpan};
use metal::nn::dsa::{
    encode_dsa_idx_pool, encode_dsa_idx_q_rope, encode_dsa_idx_score, encode_dsa_idx_select,
    encode_dsa_idx_store, required_dsa_kernels, DsaPoolShape, DsaQRopeShape, DsaScoreShape,
    DsaSelectShape, DsaStoreShape, DSA_IDX_DIM, DSA_IVG_ROW_DIM, DSA_POOL_RATIO,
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
    encode_mla_attend, encode_mla_prep_q, encode_mla_vup_gate, encode_mla_write_kv,
    mla_splitk_workspace_bytes, required_mla_kernels, MlaAttendMode, MlaAttendShape, MlaPrepQShape,
    MlaQuantWeight, MlaVupGateShape, MlaWriteKvShape,
};
use metal::nn::moe::{
    encode_moe_bucketed_gemm_tensor_wave, encode_moe_bucketed_gemm_tensor_with_epilogue,
    encode_moe_bucketed_gemm_wave, encode_moe_bucketed_gemm_with_epilogue,
    encode_moe_combine_canonical, encode_moe_indirect_gemv_wave,
    encode_moe_indirect_gemv_with_epilogue, MoeCombineEpilogue,
};
use metal::nn::moe_pool::{
    MoeLayerSlotPool, MoeSlotPool, MoeSlotPrecision, MoeSlotWriteTarget, MoeSplitExpertOffsets,
    MoeSplitStagingBuffer, MoeStreamWorkspace,
};
use metal::nn::relpos_prefill::MoeTensorPrefillScratch;
use metal::nn::{
    encode_embed_gather, encode_linear, encode_q5_matmul_row, encode_q6_matmul_row,
    encode_q8_matmul_row, encode_rmsnorm, ActivationFormat, Buffer, Device, EmbedWeight, Encoder,
    GpuError, LinearParams, LinearScratch, LinearWeight,
};

use crate::config::{
    EngramStoreManifest, Hy4Config, Hy4ConfigError, Hy4LayerAttentionKind, QUANT_GROUP,
};
use crate::engram::{EngramCacheStats, EngramError, EngramPrefetcher, EngramStore};
use crate::weights::{
    DiskByteSpan, Dtype, ExpertLinear3d, ExpertW13Spans, ExpertWeightSpans, Hy4Weights,
    LayerExpertDiskIndex, Linear2d, MappedCompressedIndexerWeights, MappedDenseMlpWeights,
    MappedHy4AttentionWeights, MappedHy4EngramLayerWeights, MappedHy4LayerWeights,
    MappedHy4MlpWeights, MappedIhcHead, MappedIhcLayer, MappedLatentMoeWeights,
    NocacheShardReaders, QuantBits, Quantized3d, TensorMeta, WeightsError,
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
const SWIGLU_MUL_KERNEL: &str = "swiglu_mul";

/// Errors produced during [`Hy4FlashModel`] initialization, forward execution, or checkpointing.
#[derive(Debug)]
pub enum Hy4ModelError {
    /// Invalid `config.json` or `engram-store.json`.
    Config(Hy4ConfigError),
    /// Safetensors header, shape, or shard read failure.
    Weights(WeightsError),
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
    /// Optional host-RAM Engram LRU row cache capacity override.
    pub engram_cache_rows: Option<usize>,
    /// Linear prefill activation format (`Auto` by default).
    pub activation_format: ActivationFormat,
    /// Extra Metal kernel names to compile on device open.
    pub extra_kernels: &'a [&'static str],
    /// Whether to compute the deterministic SHA-256 `weight_identity`.
    pub compute_identity: bool,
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
            engram_cache_rows: None,
            activation_format: ActivationFormat::Auto,
            extra_kernels: &[],
            compute_identity: false,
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

/// Collect all Metal kernels dispatched by [`Hy4FlashModel`].
pub fn required_hy4_kernels() -> Vec<&'static str> {
    let mut out = required_loop_ops_kernels();
    out.push(SWIGLU_MUL_KERNEL);
    out.push("add");
    out.extend(required_mla_kernels());
    out.extend(required_dsa_kernels());
    out.extend(required_ihc_engram_kernels());
    out.sort_unstable();
    out.dedup();
    out
}

fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

struct ShardBuffers {
    shards: Vec<Option<Buffer>>,
}

impl ShardBuffers {
    fn empty() -> Self {
        Self { shards: Vec::new() }
    }

    fn from_weights(device: &Device, weights: &Hy4Weights) -> Self {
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

struct UploadContext<'a> {
    device: &'a Device,
    shards: &'a ShardBuffers,
    weights: &'a Hy4Weights,
    nocache: &'a NocacheShardReaders,
}

impl UploadContext<'_> {
    fn upload_raw(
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

    fn upload_f32(&self, meta: &TensorMeta) -> Result<Buffer, Hy4ModelError> {
        if meta.dtype == Dtype::F32 {
            return self.upload_raw(meta, meta.byte_len, 16);
        }
        let vals = self.weights.read_f32(meta)?;
        Ok(self.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
    }
}

enum GpuEmbed {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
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
            Self::Bf16 { table, .. } | Self::F32 { table, .. } => table.len(),
        }
    }

    fn encode(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        tokens_u32: &Buffer,
        out_f32: &Buffer,
    ) -> Result<(), GpuError> {
        let (vocab_size, hidden_size, weight) = match self {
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

enum GpuLinear2d {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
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
    fn upload(ctx: &UploadContext<'_>, linear: &Linear2d) -> Result<Self, Hy4ModelError> {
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

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.len(),
        }
    }

    fn encode(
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
                match bits {
                    QuantBits::Q4 => {
                        let scratch = LinearScratch {
                            activation: activation_scratch,
                            ..LinearScratch::default()
                        };
                        encode_linear(
                            encoder,
                            LinearParams::f32_out(rows, *out_features, *in_features),
                            x_f32,
                            LinearWeight::Q4G64 {
                                packed,
                                scales,
                                biases,
                            },
                            out_f32,
                            scratch,
                        )?;
                        Ok(())
                    }
                    QuantBits::Q5 => {
                        if *out_features < 64 {
                            encode_q5_matmul_row(encoder, rows, *out_features, *in_features, bufs)
                        } else {
                            let scratch = LinearScratch {
                                activation: activation_scratch,
                                ..LinearScratch::default()
                            };
                            encode_linear(
                                encoder,
                                LinearParams::f32_out(rows, *out_features, *in_features),
                                x_f32,
                                LinearWeight::Q5G64 {
                                    packed,
                                    scales,
                                    biases,
                                },
                                out_f32,
                                scratch,
                            )?;
                            Ok(())
                        }
                    }
                    QuantBits::Q6 => {
                        if *out_features < 64 {
                            encode_q6_matmul_row(encoder, rows, *out_features, *in_features, bufs)
                        } else {
                            let scratch = LinearScratch {
                                activation: activation_scratch,
                                ..LinearScratch::default()
                            };
                            encode_linear(
                                encoder,
                                LinearParams::f32_out(rows, *out_features, *in_features),
                                x_f32,
                                LinearWeight::Q6G64 {
                                    packed,
                                    scales,
                                    biases,
                                },
                                out_f32,
                                scratch,
                            )?;
                            Ok(())
                        }
                    }
                    QuantBits::Q8 => {
                        if *out_features < 64 {
                            encode_q8_matmul_row(encoder, rows, *out_features, *in_features, bufs)
                        } else {
                            let scratch = LinearScratch {
                                activation: activation_scratch,
                                ..LinearScratch::default()
                            };
                            encode_linear(
                                encoder,
                                LinearParams::f32_out(rows, *out_features, *in_features),
                                x_f32,
                                LinearWeight::Q8G64 {
                                    packed,
                                    scales,
                                    biases,
                                },
                                out_f32,
                                scratch,
                            )?;
                            Ok(())
                        }
                    }
                }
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
                encode_linear(
                    encoder,
                    LinearParams::f32_out(rows, *out_features, *in_features),
                    x_f32,
                    LinearWeight::F32 { weight },
                    out_f32,
                    LinearScratch::default(),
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
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) as u16) | u16::from((bits & 0x007F_FFFF) != 0);
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

enum GpuMla3d {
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
    fn upload(ctx: &UploadContext<'_>, tensor: &ExpertLinear3d) -> Result<Self, Hy4ModelError> {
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

    fn as_view(&self) -> MlaQuantWeight<'_> {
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

    fn resident_bytes(&self) -> usize {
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

        Ok(Self {
            num_heads,
            theta,
            q_a_proj: GpuLinear2d::upload(ctx, &mapped.q_a_proj)?,
            q_a_layernorm: ctx.upload_f32(&mapped.q_a_layernorm)?,
            q_b_proj: GpuLinear2d::upload(ctx, &mapped.q_b_proj)?,
            kv_a_proj_with_mqa: GpuLinear2d::upload(ctx, &mapped.kv_a_proj_with_mqa)?,
            kv_a_layernorm: ctx.upload_f32(&mapped.kv_a_layernorm)?,
            embed_q: GpuMla3d::upload(ctx, &mapped.embed_q)?,
            unembed_out: GpuMla3d::upload(ctx, &mapped.unembed_out)?,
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

enum GpuExpertsBackend {
    Resident { w13: GpuExperts3d, w2: GpuExperts3d },
    Streamed { pool_layer_idx: usize },
}

impl GpuExpertsBackend {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident { w13, w2 } => w13.resident_bytes() + w2.resident_bytes(),
            Self::Streamed { .. } => 0,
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
}

struct Hy4EngramRuntime {
    hasher: EngramHasher,
    store: Arc<EngramStore>,
    prefetcher: EngramPrefetcher,
    resolved_layers: Vec<usize>,
    image_token_id: Option<i32>,
    raw_bf16_scratch: Vec<u8>,
}

impl Hy4EngramRuntime {
    fn build(
        config: &Hy4Config,
        weights: &Hy4Weights,
        lookup_meta: &TensorMeta,
        resolved_layers: Vec<usize>,
        store: Arc<EngramStore>,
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
        let prefetcher = EngramPrefetcher::new(Arc::clone(&store), 8);
        Ok(Self {
            hasher,
            store,
            prefetcher,
            resolved_layers,
            image_token_id: config.image_token_id.map(|id| id as i32),
            raw_bf16_scratch: Vec::new(),
        })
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
            if let Some(img_id) = self.image_token_id {
                mask_engram_valid_token_id(
                    &mut valid_u8,
                    num_heads,
                    &full_tokens[start..end],
                    img_id,
                )?;
            }
            let mut dedup = row_ids.clone();
            dedup.sort_unstable();
            dedup.dedup();
            let _ = self.prefetcher.prefetch_rows(resolved_layer_idx, dedup);
            batches.push(PreparedEngramModuleBatch {
                resolved_layer_idx,
                row_ids,
                valid_u8,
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
                if let Some(img_id) = self.image_token_id {
                    mask_engram_valid_token_id(v_slice, num_heads, &mini_seq[2..3], img_id)?;
                }
            }
            let mut dedup = row_ids.clone();
            dedup.sort_unstable();
            dedup.dedup();
            let _ = self.prefetcher.prefetch_rows(resolved_layer_idx, dedup);
            batches.push(PreparedEngramModuleBatch {
                resolved_layer_idx,
                row_ids,
                valid_u8,
            });
        }
        Ok(batches)
    }
}

struct Hy4MoeStreamState {
    disk_index: Vec<LayerExpertDiskIndex>,
    transport: AnyIoTransport,
    is_pread: bool,
    pool: MoeSlotPool,
    caches: Vec<MoeLayerCache>,
    stream_ws: MoeStreamWorkspace,
    topk_scratch: Vec<u32>,
    pread_interleave_scratch: Vec<u8>,
}

impl Hy4MoeStreamState {
    fn release_all_pins_after_drain(&mut self) {
        let done = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(done);
            cache.release_all_pins();
        }
    }

    fn reset_layer_cache_on_io_error(&mut self, pool_layer_idx: usize) {
        let done = self.pool.fence().completed_epoch();
        if let Some(cache) = self.caches.get_mut(pool_layer_idx) {
            if let Ok(mut fresh) = MoeLayerCache::new(cache.num_experts(), cache.slot_count()) {
                fresh.advance_completed_epoch(done);
                *cache = fresh;
            }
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
    embed_out: Buffer,
    x_4stream: Buffer,
    cur: Buffer,
    post: Buffer,
    normed: Buffer,
    act_half: Buffer,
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
        let max_in_features = h
            .max(max_v_total)
            .max(tc.intermediate_size)
            .max(tc.latent_expert_dim())
            .max(tc.moe_intermediate_size);

        let idx_heads = tc.indexer_num_heads();
        let idx_topk = tc.indexer_topk().max(16);
        let max_score_stride = max_context_tokens.div_ceil(DSA_POOL_RATIO).max(64);
        let latent_dim = tc.latent_expert_dim();
        let moe_inter = tc.moe_intermediate_size;
        let shared_inter = tc.moe_intermediate_size * tc.n_shared_experts.max(1);

        let engram_heads = tc.engram_num_orders() * tc.engram_n_head_per_ngram.unwrap_or(8);
        let engram_in = tc.engram_num_orders() * tc.engram_n_embed_per_ngram.unwrap_or(768);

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
            embed_out: device.buffer_untracked(max_tokens * h * 4)?,
            x_4stream: device.buffer_untracked(max_tokens * IHC_NUM_STREAMS * h * 4)?,
            cur: device.buffer_untracked(max_tokens * h * 4)?,
            post: device.buffer_untracked(max_tokens * IHC_NUM_STREAMS * 4)?,
            normed: device.buffer_untracked(max_tokens * h * 4)?,
            act_half: device.buffer_untracked(max_tokens * max_in_features * 2 + 4096)?,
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

enum SessionLayerCache {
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

/// Host-RAM prefix-cache checkpoint of a [`Hy4Session`].
#[derive(Clone, Debug)]
pub struct Hy4Checkpoint {
    pos: usize,
    token_history: Vec<i32>,
    layers: Vec<CheckpointLayerData>,
    byte_len: usize,
}

#[derive(Clone, Debug)]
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

    /// Committed token IDs `0..pos`.
    pub fn token_history(&self) -> &[i32] {
        &self.token_history
    }

    /// Exact host-RAM payload footprint in bytes.
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
}

/// Per-request GPU inference state (`MLA` SWA rings, `DSA` `kv`/`ivg`/`pooled` caches,
/// and committed `token_history` for Engram trigram hashing).
pub struct Hy4Session {
    pos: usize,
    max_context_tokens: usize,
    token_history: Vec<i32>,
    layers: Vec<SessionLayerCache>,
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
            token_history: Vec::with_capacity(max_context_tokens.min(4096)),
            layers,
            resident_bytes,
        })
    }

    /// Current committed sequence length in tokens.
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Maximum sequence length supported by this session's allocated KV buffers.
    pub const fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    /// Committed token history `0..pos`.
    pub fn token_history(&self) -> &[i32] {
        &self.token_history
    }

    /// Total GPU buffer bytes held by this session.
    pub const fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Reset this session back to position `0` without reallocating GPU buffers.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.token_history.clear();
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

        Some(Hy4Checkpoint {
            pos,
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
        if checkpoint.layers.len() != self.layers.len() {
            return Err(Hy4ModelError::InvalidState(format!(
                "checkpoint layer count ({}) disagrees with session ({})",
                checkpoint.layers.len(),
                self.layers.len()
            )));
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
                    let count = checkpoint.pos.saturating_sub(*start_pos);
                    if window_rows_f16.len() != count * row_bytes {
                        return Err(Hy4ModelError::InvalidState(
                            "corrupt SWA checkpoint byte length".to_string(),
                        ));
                    }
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
                _ => {
                    return Err(Hy4ModelError::InvalidState(
                        "checkpoint attention layer kind mismatch".to_string(),
                    ));
                }
            }
        }
        self.pos = checkpoint.pos;
        self.token_history.clear();
        self.token_history
            .extend_from_slice(&checkpoint.token_history);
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

struct Hy4GpuTrunk {
    config: Hy4Config,
    moe_activation: MoeActivationKind,
    moe_scoring: MoeScoringKind,
    embed_tokens: GpuEmbed,
    hc_head: Option<GpuIhcHead>,
    final_norm: Buffer,
    lm_head: GpuLinear2d,
    layers: Vec<GpuLayer>,
}

/// Metal GPU runtime for `Hy4-flash` (`hy_v4_flash`).
pub struct Hy4FlashModel {
    device: Device,
    trunk: Hy4GpuTrunk,
    residency_plan: UmaResidencyPlan,
    max_context_tokens: usize,
    max_batch_tokens: usize,
    max_lanes: usize,
    swa_ring_capacity: usize,
    engram_rt: Option<Hy4EngramRuntime>,
    moe_stream: Option<Hy4MoeStreamState>,
    ws: Hy4ForwardWorkspace,
    resident_weight_bytes: usize,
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
            let manifest_rel = config
                .text
                .engram_storage
                .as_ref()
                .map_or("engram-store.json", |s| s.manifest.as_str());
            let manifest = EngramStoreManifest::from_file(&dir.join(manifest_rel))?;
            let cfg_rows = config
                .text
                .engram_storage
                .as_ref()
                .map_or(0, |s| s.cache_rows)
                .max(manifest.cache_rows);
            let default_rows = if cfg_rows > 0 {
                cfg_rows
            } else {
                DEFAULT_ENGRAM_CACHE_ROWS
            };
            let cache_rows = options.engram_cache_rows.unwrap_or(default_rows);
            Some(Arc::new(EngramStore::open(dir, &manifest, cache_rows)?))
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
        let model = Self::from_weights_and_engram(device, config, &weights, engram_store, options)?;
        Ok((model, identity))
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
            .saturating_add(
                hy4_kv_bytes_per_token(&config).saturating_mul(max_context_tokens.min(8192)),
            );
        let ws_est_bytes =
            Hy4ForwardWorkspace::estimated_bytes(&config, max_batch_tokens, max_context_tokens);
        let fixed_non_expert_bytes = trunk_weight_bytes
            .saturating_add(session_kv_bytes)
            .saturating_add(ws_est_bytes)
            .saturating_add(options.extra_reserve_bytes);

        let k_stage = config.text.num_experts_per_tok;
        let max_split_bytes = disk_index.max_split_staging_bytes();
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
            plan_moe_residency(&UmaResidencyInputs {
                recommended_max_working_set_bytes,
                total_uma_bytes,
                fixed_non_expert_bytes,
                shared_staging_bytes,
                layer_specs,
                policy: options.residency_policy,
            })?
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
        for l in 0..mapped.layers.len() {
            if let Some(eng) = &mapped.layers[l].engram {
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
            Some(Hy4MoeStreamState {
                disk_index: moe_disk_layers,
                transport,
                is_pread,
                pool,
                caches,
                stream_ws,
                topk_scratch: Vec::with_capacity(
                    max_batch_tokens * config.text.num_experts_per_tok,
                ),
                pread_interleave_scratch,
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
            trunk,
            residency_plan,
            max_context_tokens,
            max_batch_tokens,
            max_lanes,
            swa_ring_capacity,
            engram_rt,
            moe_stream,
            ws,
            resident_weight_bytes,
        })
    }

    /// Borrow the underlying Metal [`Device`].
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Borrow the validated [`Hy4Config`].
    pub const fn config(&self) -> &Hy4Config {
        &self.trunk.config
    }

    /// Borrow the planned [`UmaResidencyPlan`].
    pub const fn residency_plan(&self) -> &UmaResidencyPlan {
        &self.residency_plan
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
            let chunk_out = self.forward_chunk(session, chunk, chunk_mode, |_, _| Ok(()), true)?;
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
            let _ = self.forward_chunk(session, chunk, None, |_, _| Ok(()), false)?;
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
            if is_last {
                let epi = epilogue_opt.take().expect("last chunk runs once");
                let _ =
                    self.forward_chunk(session, chunk, Some(Hy4LogitMode::LastToken), epi, false)?;
            } else {
                let _ = self.forward_chunk(session, chunk, None, |_, _| Ok(()), false)?;
            }
        }
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        session: &mut Hy4Session,
        tokens: &[u32],
        logit_mode: Option<Hy4LogitMode>,
        epilogue: impl FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
        read_logits_to_host: bool,
    ) -> Result<Vec<f32>, Hy4ModelError> {
        let batch = tokens.len();
        let p0 = session.pos;
        let tc = &self.trunk.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;
        let attn_scale = 1.0f32 / ((tc.qk_nope_head_dim + tc.qk_rope_head_dim) as f32).sqrt();

        // Prepare token sequence `[committed..., chunk...]` and async-prefetch all 4 Engram tables
        // BEFORE encoding Layer 0 so NVMe `pread` overlaps with Layer 0 GPU compute!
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

        let mut enc = self.device.encode()?;
        self.trunk
            .embed_tokens
            .encode(&enc, batch, &self.ws.tokens_u32, &self.ws.embed_out)?;
        if tc.enable_ihc {
            encode_ihc_expand_4stream(&enc, batch, h, &self.ws.embed_out, &self.ws.x_4stream)?;
        } else {
            encode_copy_f32(&enc, &self.ws.embed_out, &self.ws.x_4stream, batch * h)?;
        }

        let ihc_shape = IhcShape::new(batch, h, rms_eps, tc.hc_eps, tc.hc_magnitude)?;

        for l in 0..self.trunk.layers.len() {
            // 1. Optional Engram at layer start (`layers.{1, 11, 21, 31}`):
            if let Some(eng_mod_idx) = self.trunk.layers[l].engram.as_ref().map(|e| e.module_idx) {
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
                            Hy4ModelError::InvalidState("missing prepared Engram batch".to_string())
                        })?,
                )?;
            }

            // 2. Attention sublayer:
            self.trunk
                .encode_pre_branch(&enc, &self.ws, l, true, batch, ihc_shape)?;
            self.trunk
                .encode_attention_contiguous(&enc, &self.ws, session, l, p0, batch, attn_scale)?;
            self.trunk
                .encode_post_branch(&enc, &self.ws, l, true, batch)?;

            // 3. Dense MLP / 512-Expert LatentMoE sublayer:
            self.trunk
                .encode_pre_branch(&enc, &self.ws, l, false, batch, ihc_shape)?;
            self.trunk.encode_mlp_sublayer(
                &self.device,
                &mut enc,
                &self.ws,
                &mut self.moe_stream,
                l,
                batch,
            )?;
            self.trunk
                .encode_post_branch(&enc, &self.ws, l, false, batch)?;
        }

        let logits = if let Some(mode) = logit_mode {
            let (head_rows, row_offset) = match mode {
                Hy4LogitMode::LastToken => (1usize, batch - 1),
                Hy4LogitMode::AllTokens => (batch, 0usize),
            };
            self.trunk
                .encode_final_head(&enc, &self.ws, head_rows, row_offset)?;
            epilogue(&enc, &self.ws.logits_out)?;
            enc.finish()?;
            if let Some(st) = &mut self.moe_stream {
                st.release_all_pins_after_drain();
            }
            if read_logits_to_host {
                let raw = &self.ws.logits_out.as_bytes()[..head_rows * tc.vocab_size * 4];
                let mut out = Vec::with_capacity(head_rows * tc.vocab_size);
                for c in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*c));
                }
                out
            } else {
                Vec::new()
            }
        } else {
            enc.finish()?;
            if let Some(st) = &mut self.moe_stream {
                st.release_all_pins_after_drain();
            }
            Vec::new()
        };

        session.pos = p0 + batch;
        session.token_history = full_history;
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

        let token_bytes: Vec<u8> = lanes
            .iter()
            .flat_map(|(_, tok)| tok.to_le_bytes())
            .collect();
        self.ws.tokens_u32.write_range(0, &token_bytes)?;

        let mut enc = self.device.encode()?;
        self.trunk
            .embed_tokens
            .encode(&enc, num_lanes, &self.ws.tokens_u32, &self.ws.embed_out)?;
        if tc.enable_ihc {
            encode_ihc_expand_4stream(&enc, num_lanes, h, &self.ws.embed_out, &self.ws.x_4stream)?;
        } else {
            encode_copy_f32(&enc, &self.ws.embed_out, &self.ws.x_4stream, num_lanes * h)?;
        }

        let ihc_shape = IhcShape::new(num_lanes, h, rms_eps, tc.hc_eps, tc.hc_magnitude)?;

        for l in 0..self.trunk.layers.len() {
            if let Some(eng_mod_idx) = self.trunk.layers[l].engram.as_ref().map(|e| e.module_idx) {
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
            self.trunk
                .encode_attention_multi_lane(&enc, &self.ws, lanes, l, attn_scale)?;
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
            )?;
            self.trunk
                .encode_post_branch(&enc, &self.ws, l, false, num_lanes)?;
        }

        self.trunk.encode_final_head(&enc, &self.ws, num_lanes, 0)?;
        epilogue(&enc, &self.ws.logits_out)?;
        enc.finish()?;
        if let Some(st) = &mut self.moe_stream {
            st.release_all_pins_after_drain();
        }

        for (sess, tok) in lanes.iter_mut() {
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
                    &enc, &self.ws, session, l, p0, batch, attn_scale,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, true, batch)?;
                enc.finish()?;
            }
            let post_attn_state = read_f32_prefix(&self.ws.x_4stream, state_floats);

            let is_moe = matches!(self.trunk.layers[l].mlp, GpuMlp::LatentMoe(_));
            {
                let mut enc = self.device.encode()?;
                self.trunk
                    .encode_pre_branch(&enc, &self.ws, l, false, batch, ihc_shape)?;
                self.trunk.encode_mlp_sublayer(
                    &self.device,
                    &mut enc,
                    &self.ws,
                    &mut self.moe_stream,
                    l,
                    batch,
                )?;
                self.trunk
                    .encode_post_branch(&enc, &self.ws, l, false, batch)?;
                enc.finish()?;
                if let Some(st) = &mut self.moe_stream {
                    st.release_all_pins_after_drain();
                }
            }
            let post_mlp_state = read_f32_prefix(&self.ws.x_4stream, state_floats);
            let (router_topk_ids, router_topk_weights) = if is_moe {
                let assign = batch * tc.num_experts_per_tok;
                let ids: Vec<u32> = self.ws.moe_ws.topk_ids.as_bytes()[..assign * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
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
        rt.store.fetch_rows_into(
            prepared.resolved_layer_idx,
            &prepared.row_ids,
            &mut rt.raw_bf16_scratch[..needed_bytes],
        )?;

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

        for s in 0..IHC_NUM_STREAMS {
            eng.key_projs[s].encode(
                enc,
                batch,
                &ws.engram_normed,
                &ws.engram_keys[s],
                Some(&ws.act_half),
            )?;
        }
        eng.value_proj.encode(
            enc,
            batch,
            &ws.engram_normed,
            &ws.engram_val,
            Some(&ws.act_half),
        )?;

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

    #[allow(clippy::too_many_arguments)]
    fn encode_attention_contiguous(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        session: &Hy4Session,
        layer_idx: usize,
        p0: usize,
        batch: usize,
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
        let v_head_dim = tc.v_head_dim;

        attn.q_a_proj
            .encode(enc, batch, &ws.normed, &ws.q_a, Some(&ws.act_half))?;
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
            .encode(enc, batch, &ws.qr, &ws.q_b, Some(&ws.act_half))?;
        attn.kv_a_proj_with_mqa
            .encode(enc, batch, &ws.normed, &ws.kv_a, Some(&ws.act_half))?;

        let splitk_ws = (batch <= 8).then_some(&ws.mla_splitk);

        match &session.layers[layer_idx] {
            SessionLayerCache::Swa {
                kv_ring,
                ring_capacity,
                window_size,
                ..
            } => {
                encode_mla_write_kv(
                    enc,
                    MlaWriteKvShape::new(
                        batch,
                        kv_lora,
                        qk_rope,
                        p0,
                        *ring_capacity,
                        theta,
                        rms_eps,
                    )?,
                    &ws.kv_a,
                    &attn.kv_a_layernorm,
                    kv_ring,
                )?;
                encode_mla_prep_q(
                    enc,
                    MlaPrepQShape::from_interleaved_q_b(
                        batch, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                    )?,
                    &ws.q_b,
                    0,
                    &ws.q_b,
                    qk_nope * 4,
                    attn.embed_q.as_view(),
                    &ws.qa_f16,
                )?;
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
            SessionLayerCache::Dsa {
                kv_cache,
                ivg_cache,
                pooled_cache,
                ..
            } => {
                encode_mla_write_kv(
                    enc,
                    MlaWriteKvShape::new(batch, kv_lora, qk_rope, p0, 0, theta, rms_eps)?,
                    &ws.kv_a,
                    &attn.kv_a_layernorm,
                    kv_cache,
                )?;
                encode_mla_prep_q(
                    enc,
                    MlaPrepQShape::from_interleaved_q_b(
                        batch, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                    )?,
                    &ws.q_b,
                    0,
                    &ws.q_b,
                    qk_nope * 4,
                    attn.embed_q.as_view(),
                    &ws.qa_f16,
                )?;

                let use_sparse = if let (Some(idxr), Some(ivg), Some(pooled)) =
                    (&attn.indexer, ivg_cache.as_ref(), pooled_cache.as_ref())
                {
                    idxr.token_key_projection.encode(
                        enc,
                        batch,
                        &ws.normed,
                        &ws.dsa_ik_raw,
                        Some(&ws.act_half),
                    )?;
                    encode_rmsnorm(
                        enc,
                        &ws.dsa_ik_raw,
                        &idxr.token_key_norm,
                        &ws.dsa_ik,
                        DSA_IDX_DIM,
                        batch,
                        rms_eps,
                    )?;
                    idxr.key_value_projection.encode(
                        enc,
                        batch,
                        &ws.dsa_ik,
                        &ws.dsa_iv,
                        Some(&ws.act_half),
                    )?;
                    idxr.key_gate_projection.encode(
                        enc,
                        batch,
                        &ws.dsa_ik,
                        &ws.dsa_ig,
                        Some(&ws.act_half),
                    )?;
                    encode_dsa_idx_store(
                        enc,
                        DsaStoreShape::contiguous(batch, p0, 0)?,
                        &ws.dsa_iv,
                        0,
                        &ws.dsa_ig,
                        0,
                        ivg,
                    )?;
                    encode_dsa_idx_pool(
                        enc,
                        DsaPoolShape::for_token_span(p0, batch, 0, theta, rms_eps)?,
                        ivg,
                        &idxr.intra_group_ape,
                        &idxr.key_norm,
                        pooled,
                    )?;

                    let max_grp = (p0 + batch - 1) / DSA_POOL_RATIO;
                    if max_grp > idxr.top_pools {
                        idxr.query_projection.encode(
                            enc,
                            batch,
                            &ws.qr,
                            &ws.dsa_iq_f32,
                            Some(&ws.act_half),
                        )?;
                        idxr.head_weight_projection.encode(
                            enc,
                            batch,
                            &ws.normed,
                            &ws.dsa_hw_f32,
                            Some(&ws.act_half),
                        )?;
                        encode_dsa_idx_q_rope(
                            enc,
                            DsaQRopeShape::new(batch, idxr.num_heads, p0, theta)?,
                            &ws.dsa_iq_f32,
                            &ws.dsa_iq_f16,
                        )?;
                        encode_dsa_idx_score(
                            enc,
                            DsaScoreShape::new(
                                batch,
                                idxr.num_heads,
                                p0,
                                max_grp,
                                ws.max_score_stride,
                            )?,
                            &ws.dsa_iq_f16,
                            &ws.dsa_hw_f32,
                            pooled,
                            &ws.dsa_scores,
                        )?;
                        encode_dsa_idx_select(
                            enc,
                            DsaSelectShape::new(
                                batch,
                                p0,
                                idxr.top_pools,
                                idxr.index_topk,
                                ws.max_score_stride,
                            )?,
                            &ws.dsa_scores,
                            &ws.dsa_key_indices,
                            &ws.dsa_key_counts,
                        )?;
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
        }

        attn.linear_gate
            .encode(enc, batch, &ws.normed, &ws.attn_gate, Some(&ws.act_half))?;
        encode_mla_vup_gate(
            enc,
            MlaVupGateShape::contiguous(batch, nh, kv_lora, v_head_dim)?,
            &ws.attn_ctx_f16,
            attn.unembed_out.as_view(),
            &ws.attn_gate,
            &ws.attn_vup,
        )?;
        attn.o_proj
            .encode(enc, batch, &ws.attn_vup, &ws.sub_raw, Some(&ws.act_half))?;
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

    /// Multi-lane (`B` concurrent sessions, 1 token each) attention: batches all heavy
    /// projections (`q_a`, `q_b`, `kv_a`, `linear_gate`, `vup_gate`, `o_proj`) across `B` rows
    /// while dispatching each lane's position-indexed RoPE / KV update / `mla_attend` on a
    /// zero-copy 1-row buffer slice.
    fn encode_attention_multi_lane(
        &self,
        enc: &Encoder<'_>,
        ws: &Hy4ForwardWorkspace,
        lanes: &[(&mut Hy4Session, u32)],
        layer_idx: usize,
        attn_scale: f32,
    ) -> Result<(), Hy4ModelError> {
        let num_lanes = lanes.len();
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
        let v_head_dim = tc.v_head_dim;

        attn.q_a_proj
            .encode(enc, num_lanes, &ws.normed, &ws.q_a, Some(&ws.act_half))?;
        encode_rmsnorm(
            enc,
            &ws.q_a,
            &attn.q_a_layernorm,
            &ws.qr,
            tc.q_lora_rank,
            num_lanes,
            rms_eps,
        )?;
        attn.q_b_proj
            .encode(enc, num_lanes, &ws.qr, &ws.q_b, Some(&ws.act_half))?;
        attn.kv_a_proj_with_mqa
            .encode(enc, num_lanes, &ws.normed, &ws.kv_a, Some(&ws.act_half))?;

        if let Some(idxr) = &attn.indexer {
            idxr.token_key_projection.encode(
                enc,
                num_lanes,
                &ws.normed,
                &ws.dsa_ik_raw,
                Some(&ws.act_half),
            )?;
            encode_rmsnorm(
                enc,
                &ws.dsa_ik_raw,
                &idxr.token_key_norm,
                &ws.dsa_ik,
                DSA_IDX_DIM,
                num_lanes,
                rms_eps,
            )?;
            idxr.key_value_projection.encode(
                enc,
                num_lanes,
                &ws.dsa_ik,
                &ws.dsa_iv,
                Some(&ws.act_half),
            )?;
            idxr.key_gate_projection.encode(
                enc,
                num_lanes,
                &ws.dsa_ik,
                &ws.dsa_ig,
                Some(&ws.act_half),
            )?;
            let any_sparse = lanes
                .iter()
                .any(|(s, _)| (s.pos / DSA_POOL_RATIO) > idxr.top_pools);
            if any_sparse {
                idxr.query_projection.encode(
                    enc,
                    num_lanes,
                    &ws.qr,
                    &ws.dsa_iq_f32,
                    Some(&ws.act_half),
                )?;
                idxr.head_weight_projection.encode(
                    enc,
                    num_lanes,
                    &ws.normed,
                    &ws.dsa_hw_f32,
                    Some(&ws.act_half),
                )?;
            }
        }

        let qb_row_bytes = nh * qk_dim * 4;
        let kva_row_bytes = kv_row * 4;
        let qa_row_bytes = nh * kv_row * 2;
        let ctx_row_bytes = nh * kv_lora * 2;

        for (b, (sess, _)) in lanes.iter().enumerate() {
            let p0 = sess.pos;
            let kv_a_b = ws.kv_a.byte_slice(b * kva_row_bytes, kva_row_bytes)?;
            let q_b_b = ws.q_b.byte_slice(b * qb_row_bytes, qb_row_bytes)?;
            let qa_b = ws.qa_f16.byte_slice(b * qa_row_bytes, qa_row_bytes)?;
            let ctx_b = ws
                .attn_ctx_f16
                .byte_slice(b * ctx_row_bytes, ctx_row_bytes)?;

            match &sess.layers[layer_idx] {
                SessionLayerCache::Swa {
                    kv_ring,
                    ring_capacity,
                    window_size,
                    ..
                } => {
                    encode_mla_write_kv(
                        enc,
                        MlaWriteKvShape::new(
                            1,
                            kv_lora,
                            qk_rope,
                            p0,
                            *ring_capacity,
                            theta,
                            rms_eps,
                        )?,
                        &kv_a_b,
                        &attn.kv_a_layernorm,
                        kv_ring,
                    )?;
                    encode_mla_prep_q(
                        enc,
                        MlaPrepQShape::from_interleaved_q_b(
                            1, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                        )?,
                        &q_b_b,
                        0,
                        &q_b_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &qa_b,
                    )?;
                    encode_mla_attend(
                        enc,
                        MlaAttendShape::new(1, nh, kv_lora, qk_rope, p0, attn_scale)?,
                        MlaAttendMode::SwaRing {
                            window_size: *window_size,
                            ring_capacity: *ring_capacity,
                        },
                        &qa_b,
                        kv_ring,
                        &attn.learnable_sink,
                        Some(&ws.mla_splitk),
                        &ctx_b,
                    )?;
                }
                SessionLayerCache::Dsa {
                    kv_cache,
                    ivg_cache,
                    pooled_cache,
                    ..
                } => {
                    encode_mla_write_kv(
                        enc,
                        MlaWriteKvShape::new(1, kv_lora, qk_rope, p0, 0, theta, rms_eps)?,
                        &kv_a_b,
                        &attn.kv_a_layernorm,
                        kv_cache,
                    )?;
                    encode_mla_prep_q(
                        enc,
                        MlaPrepQShape::from_interleaved_q_b(
                            1, nh, kv_lora, qk_nope, qk_rope, p0, theta,
                        )?,
                        &q_b_b,
                        0,
                        &q_b_b,
                        qk_nope * 4,
                        attn.embed_q.as_view(),
                        &qa_b,
                    )?;

                    if let (Some(idxr), Some(ivg), Some(pooled)) =
                        (&attn.indexer, ivg_cache.as_ref(), pooled_cache.as_ref())
                    {
                        let iv_off = b * DSA_IDX_DIM * 4;
                        encode_dsa_idx_store(
                            enc,
                            DsaStoreShape::contiguous(1, p0, 0)?,
                            &ws.dsa_iv,
                            iv_off,
                            &ws.dsa_ig,
                            iv_off,
                            ivg,
                        )?;
                        encode_dsa_idx_pool(
                            enc,
                            DsaPoolShape::for_token_span(p0, 1, 0, theta, rms_eps)?,
                            ivg,
                            &idxr.intra_group_ape,
                            &idxr.key_norm,
                            pooled,
                        )?;
                        let max_grp = p0 / DSA_POOL_RATIO;
                        if max_grp > idxr.top_pools {
                            let iq_f32_bytes = idxr.num_heads * DSA_IDX_DIM * 4;
                            let iq_f16_bytes = idxr.num_heads * DSA_IDX_DIM * 2;
                            let hw_bytes = idxr.num_heads * 4;
                            let scores_bytes = ws.max_score_stride * 4;
                            let keys_bytes = idxr.index_topk * 4;

                            let iq_f32_b =
                                ws.dsa_iq_f32.byte_slice(b * iq_f32_bytes, iq_f32_bytes)?;
                            let iq_f16_b =
                                ws.dsa_iq_f16.byte_slice(b * iq_f16_bytes, iq_f16_bytes)?;
                            let hw_b = ws.dsa_hw_f32.byte_slice(b * hw_bytes, hw_bytes)?;
                            let sc_b = ws.dsa_scores.byte_slice(b * scores_bytes, scores_bytes)?;
                            let ki_b = ws.dsa_key_indices.byte_slice(b * keys_bytes, keys_bytes)?;
                            let kc_b = ws.dsa_key_counts.byte_slice(b * 4, 4)?;

                            encode_dsa_idx_q_rope(
                                enc,
                                DsaQRopeShape::new(1, idxr.num_heads, p0, theta)?,
                                &iq_f32_b,
                                &iq_f16_b,
                            )?;
                            encode_dsa_idx_score(
                                enc,
                                DsaScoreShape::new(
                                    1,
                                    idxr.num_heads,
                                    p0,
                                    max_grp,
                                    ws.max_score_stride,
                                )?,
                                &iq_f16_b,
                                &hw_b,
                                pooled,
                                &sc_b,
                            )?;
                            encode_dsa_idx_select(
                                enc,
                                DsaSelectShape::new(
                                    1,
                                    p0,
                                    idxr.top_pools,
                                    idxr.index_topk,
                                    ws.max_score_stride,
                                )?,
                                &sc_b,
                                &ki_b,
                                &kc_b,
                            )?;
                            encode_mla_attend(
                                enc,
                                MlaAttendShape::new(1, nh, kv_lora, qk_rope, p0, attn_scale)?,
                                MlaAttendMode::SparseKeyList {
                                    key_indices: &ki_b,
                                    key_counts: &kc_b,
                                    max_keys: idxr.index_topk,
                                    ring_capacity: 0,
                                },
                                &qa_b,
                                kv_cache,
                                &attn.learnable_sink,
                                Some(&ws.mla_splitk),
                                &ctx_b,
                            )?;
                        } else {
                            encode_mla_attend(
                                enc,
                                MlaAttendShape::new(1, nh, kv_lora, qk_rope, p0, attn_scale)?,
                                MlaAttendMode::Causal { ring_capacity: 0 },
                                &qa_b,
                                kv_cache,
                                &attn.learnable_sink,
                                Some(&ws.mla_splitk),
                                &ctx_b,
                            )?;
                        }
                    } else {
                        encode_mla_attend(
                            enc,
                            MlaAttendShape::new(1, nh, kv_lora, qk_rope, p0, attn_scale)?,
                            MlaAttendMode::Causal { ring_capacity: 0 },
                            &qa_b,
                            kv_cache,
                            &attn.learnable_sink,
                            Some(&ws.mla_splitk),
                            &ctx_b,
                        )?;
                    }
                }
            }
        }

        attn.linear_gate.encode(
            enc,
            num_lanes,
            &ws.normed,
            &ws.attn_gate,
            Some(&ws.act_half),
        )?;
        encode_mla_vup_gate(
            enc,
            MlaVupGateShape::contiguous(num_lanes, nh, kv_lora, v_head_dim)?,
            &ws.attn_ctx_f16,
            attn.unembed_out.as_view(),
            &ws.attn_gate,
            &ws.attn_vup,
        )?;
        attn.o_proj.encode(
            enc,
            num_lanes,
            &ws.attn_vup,
            &ws.sub_raw,
            Some(&ws.act_half),
        )?;
        if let Some(ppn) = &attn.post_proj_norm {
            encode_rmsnorm(
                enc,
                &ws.sub_raw,
                ppn,
                &ws.sub_out,
                tc.hidden_size,
                num_lanes,
                rms_eps,
            )?;
        } else {
            encode_copy_f32(enc, &ws.sub_raw, &ws.sub_out, num_lanes * tc.hidden_size)?;
        }
        Ok(())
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

    fn encode_mlp_sublayer<'a>(
        &self,
        device: &'a Device,
        enc: &mut Encoder<'a>,
        ws: &Hy4ForwardWorkspace,
        moe_stream: &mut Option<Hy4MoeStreamState>,
        layer_idx: usize,
        batch: usize,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let h = tc.hidden_size;
        let rms_eps = tc.rms_norm_eps;

        let streamed_pool_idx = match &self.layers[layer_idx].mlp {
            GpuMlp::Dense(dense) => {
                dense.gate_proj.encode(
                    enc,
                    batch,
                    &ws.normed,
                    &ws.dense_gate,
                    Some(&ws.act_half),
                )?;
                dense
                    .up_proj
                    .encode(enc, batch, &ws.normed, &ws.dense_up, Some(&ws.act_half))?;
                Self::encode_swiglu_mul(
                    enc,
                    &ws.dense_gate,
                    &ws.dense_up,
                    &ws.dense_act,
                    batch * dense.intermediate_size,
                )?;
                dense.down_proj.encode(
                    enc,
                    batch,
                    &ws.dense_act,
                    &ws.sub_raw,
                    Some(&ws.act_half),
                )?;
                if let Some(pn) = &dense.post_norm {
                    encode_rmsnorm(enc, &ws.sub_raw, pn, &ws.sub_out, h, batch, rms_eps)?;
                } else {
                    encode_copy_f32(enc, &ws.sub_raw, &ws.sub_out, batch * h)?;
                }
                return Ok(());
            }
            GpuMlp::LatentMoe(moe) => {
                moe.gate
                    .encode_router_f32(enc, batch, &ws.normed, &ws.router_logits)?;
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
                moe.routed_down
                    .encode(enc, batch, &ws.normed, &ws.latent_z, Some(&ws.act_half))?;

                match &moe.experts {
                    GpuExpertsBackend::Resident { w13, w2 } => {
                        let latent_dim = tc.latent_expert_dim();
                        let moe_inter = tc.moe_intermediate_size;
                        if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
                            encode_moe_indirect_gemv_with_epilogue(
                                enc,
                                &ws.latent_z,
                                w13.as_view(),
                                w2.as_view(),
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
                                w13.as_view(),
                                w2.as_view(),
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
                                w13.as_view(),
                                w2.as_view(),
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
                    GpuExpertsBackend::Streamed { pool_layer_idx } => Some(*pool_layer_idx),
                }
            }
        };

        if let Some(pool_layer_idx) = streamed_pool_idx {
            self.encode_streamed_moe_waves(device, enc, ws, moe_stream, pool_layer_idx, batch)?;
        }

        let GpuMlp::LatentMoe(moe) = &self.layers[layer_idx].mlp else {
            unreachable!()
        };
        moe.routed_up.encode(
            enc,
            batch,
            &ws.latent_z_out,
            &ws.moe_up_out,
            Some(&ws.act_half),
        )?;

        if let Some(sh) = &moe.shared_experts {
            sh.gate_proj
                .encode(enc, batch, &ws.normed, &ws.shared_gate, Some(&ws.act_half))?;
            sh.up_proj
                .encode(enc, batch, &ws.normed, &ws.shared_up, Some(&ws.act_half))?;
            Self::encode_swiglu_mul(
                enc,
                &ws.shared_gate,
                &ws.shared_up,
                &ws.shared_act,
                batch * sh.intermediate_size,
            )?;
            sh.down_proj.encode(
                enc,
                batch,
                &ws.shared_act,
                &ws.shared_out,
                Some(&ws.act_half),
            )?;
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

    fn encode_streamed_moe_waves<'a>(
        &self,
        device: &'a Device,
        enc: &mut Encoder<'a>,
        ws: &Hy4ForwardWorkspace,
        moe_stream: &mut Option<Hy4MoeStreamState>,
        pool_layer_idx: usize,
        batch: usize,
    ) -> Result<(), Hy4ModelError> {
        let tc = &self.config.text;
        let num_experts = tc.n_routed_experts;
        let top_k = tc.num_experts_per_tok;
        let latent_dim = tc.latent_expert_dim();
        let moe_inter = tc.moe_intermediate_size;
        let total_assign = batch * top_k;

        // Commit router + latent_down so `topk_ids` can be read on host for LRU wave planning.
        let prev = std::mem::replace(enc, device.encode()?);
        prev.finish()?;

        let st = moe_stream
            .as_mut()
            .ok_or_else(|| Hy4ModelError::InvalidState("missing Hy4MoeStreamState".to_string()))?;

        st.topk_scratch.clear();
        let raw_ids = &ws.moe_ws.topk_ids.as_bytes()[..total_assign * 4];
        for c in raw_ids.as_chunks::<4>().0 {
            st.topk_scratch.push(u32::from_le_bytes(*c));
        }

        let slot_count = st.caches[pool_layer_idx].slot_count();
        let done_epoch = st.pool.fence().completed_epoch();
        st.caches[pool_layer_idx].advance_completed_epoch(done_epoch);
        let start_epoch = st.pool.fence_mut().next_epoch();
        let is_prefill_scan = batch > MAX_MOE_INDIRECT_GEMV_TOKENS;
        let waves = {
            let Hy4MoeStreamState {
                ref mut caches,
                ref topk_scratch,
                ..
            } = *st;
            caches[pool_layer_idx].plan_step_waves_with_scan(
                topk_scratch,
                start_epoch,
                is_prefill_scan,
            )?
        };
        for _ in 1..waves.len() {
            let _ = st.pool.fence_mut().next_epoch();
        }

        let w13_is_split = st.disk_index[pool_layer_idx].w13_is_split;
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
                let drained = std::mem::replace(enc, device.encode()?);
                drained.finish()?;
                if st.pool.fence().completed_epoch() < required_gpu_epoch {
                    let wait = st.pool.fence().io_wait_fence(required_gpu_epoch);
                    st.transport.load_batch_sync(&[], wait)?;
                }
                let done = st.pool.fence().completed_epoch().max(required_gpu_epoch);
                st.caches[pool_layer_idx].advance_completed_epoch(done);
                split_staging_in_flight = false;
            }

            if !wave.loads.is_empty() {
                let wait_ep = if wave.requires_fence_before_load {
                    wave.wait_epoch
                } else {
                    0
                };
                if let Err(err) = load_hy4_wave_misses(
                    device,
                    enc,
                    st,
                    pool_layer_idx,
                    &wave.loads,
                    wait_ep,
                    wave.wave_epoch,
                    &mut split_staging_in_flight,
                    &mut last_interleave_epoch,
                ) {
                    st.reset_layer_cache_on_io_error(pool_layer_idx);
                    return Err(err);
                }
            }

            let (w_slots, w_assign) = wave.remap_topk_ids(&st.topk_scratch, num_experts);
            st.stream_ws.write_wave_topk_ids(wave_idx, &w_slots)?;
            let layer_pool = st
                .pool
                .layer(pool_layer_idx)
                .ok_or_else(|| Hy4ModelError::InvalidState("missing MoE layer pool".to_string()))?;
            let ey = if batch <= MAX_MOE_INDIRECT_GEMV_TOKENS {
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
                encode_moe_bucketed_gemm_tensor_wave(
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
        self.lm_head.encode(
            enc,
            rows,
            &ws.final_norm_out,
            &ws.logits_out,
            Some(&ws.act_half),
        )?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn load_hy4_wave_misses<'a>(
    device: &'a Device,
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
        return Ok(());
    }

    let staging_cap = st
        .pool
        .staging()
        .ok_or_else(|| GpuError::Encode("missing MoeSplitStagingBuffer".into()))?
        .capacity_experts();

    for (chunk_idx, chunk) in loads.chunks(staging_cap.max(1)).enumerate() {
        if chunk_idx > 0 {
            let drained = std::mem::replace(enc, device.encode()?);
            drained.finish()?;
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

    struct MiniCpuOracle {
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
        fn build_fixture(dir: &Path) -> Self {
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
        assert!(
            cosine_similarity(&chunked_last, &m1_last) >= 0.99999,
            "chunked prefill disagreed with M=1 decode"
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
        }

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
}
