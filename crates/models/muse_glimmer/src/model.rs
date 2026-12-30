#![forbid(unsafe_code)]

//! 52-layer `muse_glimmer` text runtime on Metal GPU with split KV storage,
//! Apple9+ `AneFfnHost` co-prefill, DFlash-2 layer-tap capture & vocabulary
//! bridge, teacher-forced perplexity evaluation, and an independent FP64 CPU
//! reference oracle.
//!
//! Architecture contract verified against upstream `modeling_muse_glimmer.py`:
//! - Weightless FP32 input token RMSNorm (`rmsnorm_unit_f32`, `eps = 1e-5`)
//!   applied ONCE before Layer 0 to both text token embeddings and injected
//!   raw `vision_projection` rows.
//! - 3:1 repeating hybrid attention: 39 local `sliding_attention` layers
//!   (`sliding_window = 2048`, NeoX RoPE `theta = 500000.0`, per-sequence ring
//!   buffers sized `sliding_window + max_batch_tokens`) + 13 global
//!   `full_attention` layers (`layer_rope_theta = 0`, NoPE, backed by
//!   `metal::kv_pool::KvPagePool`).
//! - Weightless per-head FP32 Q/K RMSNorm (`eps = 1e-5`, BF16 RNE rounding)
//!   with `qk_scale_factor = 3.87` applied to Q only (`K` uses `scale = 1.0`),
//!   standard SDPA `1 / sqrt(head_dim)` scaling, and `self_attn.gate_proj`
//!   sigmoid gating before `o_proj`.
//! - Four per-layer sandwich FP32 RMSNorms (`1e-5` pre / `1e-8` post) using
//!   `NormWeightCentering` detection, plus ALWAYS-unshifted final
//!   `model.language_model.norm.weight` (`1e-5`).
//! - Untied `lm_head` followed by `logit_scale_softcap`:
//!   `softcap * tanh((output_multiplier * logits) / softcap)`.

use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, Mutex};

use blocks::gguf::{discover_compatible_mmproj, GgufError, GgufFile, MmprojDiscovery};
use blocks::{rms_norm_f64, NormWeightCentering};
use metal::ane_ffn::{
    encode_ane_ffn_join_epilogue, encode_down_gpu, run_ane_block_retryable,
    swa_ring_supports_zero_copy_retry, AneFfnEpilogue, AneFfnError, AneFfnHost, AneFfnLayerWeights,
    DownParams, SharedExecutor, DEFAULT_ANE_BLOCK_ROWS_LIMIT, KERNELS as ANE_FFN_KERNELS,
};
use metal::dflash::{
    encode_swiglu, encode_swiglu_concat_f32, SWIGLU_CONCAT_F32_KERNEL, SWIGLU_KERNEL,
};
use metal::kv_pool::{
    encode_attention_paged, encode_attention_split_online_paged, encode_cache_write_v_paged,
    encode_cache_write_v_paged_strided, multirow_attn_plan, KvFormat, KvPagePool, KvPoolLayout,
    PhysicalPage, DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
};
use metal::nn::gated_hc::{
    encode_capture_compact_tree_rows_batched8, CaptureCompactTreeLane,
    CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL,
};
use metal::nn::ggml_linear::{
    encode_ggml_gate_up_swiglu, encode_ggml_gate_up_swiglu_f16, encode_ggml_linear,
    encode_ggml_linear_f16, required_ggml_gate_up_swiglu_kernels,
    supports_ggml_gate_up_swiglu_pair, GgmlLinearScratch, GgmlLinearShape, GgmlWeight,
    GgmlWeightFormat, GGML_GATE_UP_SWIGLU_ACT_SWIGLU, GGML_MAX_PANEL_BYTES,
    GGML_TILED_DEQUANT_MIN_ROWS,
};
use metal::nn::loop_ops::{
    encode_slice_cols_f32, encode_swa_ring_update, encode_swa_ring_update_bf16,
    SPLIT_ROWS_5WAY_F32_KERNEL,
};
use metal::nn::mla::{
    encode_mrope_trailing_interleaved_f32, encode_rope_trailing_interleaved_f32, TrailingRopeShape,
    MROPE_TRAILING_INTERLEAVED_F32_KERNEL, ROPE_TRAILING_INTERLEAVED_F32_KERNEL,
};
use metal::nn::norm_qk::{
    encode_k_rmsnorm_unit_scale_rope_paged, encode_logit_scale_softcap_f32,
    encode_mul_sigmoid_strided_f32, encode_mul_sigmoid_strided_to_f16,
    encode_qk_rmsnorm_unit_scale_rope_f32, encode_qk_rmsnorm_unit_scale_rope_positions_f32,
    encode_rmsnorm_post_add_f32, encode_rmsnorm_post_add_prenorm_f32,
    encode_rmsnorm_post_add_prenorm_to_f16_f32, encode_rmsnorm_post_add_prenorm_to_f16_g64,
    encode_rmsnorm_post_add_prenorm_to_i8_g64, encode_rmsnorm_unit_f32, required_norm_qk_kernels,
    PagedKUnitNormArgs,
};
use metal::nn::quant_tensor::{
    encode_attention_decode_tensor_paged_split,
    encode_attention_decode_tensor_paged_split_stage_at, encode_attention_prefill_tensor_paged,
    encode_attention_prefill_tensor_paged_split, encode_attention_prefill_tensor_paged_split_tree,
    encode_attention_prefill_tensor_paged_split_tree_stage_at,
    encode_attention_tensor_split_combine_at, encode_q4_gemv_mxu, encode_q4_matmul_w4a16_mxu,
    encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16, encode_q4_matmul_w4a8_mxu,
    encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8, encode_swiglu_concat_bf16_to_f16_g64,
    encode_swiglu_concat_bf16_to_i8_g64, repack_q4_slices_to_mxu,
    supports_attention_prefill_tensor_paged, tensor_split_attn_plan, tensor_split_decode_attn_plan,
    uses_attention_decode_tensor_paged_split, uses_attention_prefill_tensor_paged_split,
    uses_attention_prefill_tensor_paged_split_tree, MxuEpilogue, MxuGroupSize, MxuQ4Weight,
    MxuSchedule, MAX_TENSOR_INT8_ATTENTION_SPLITS, QUANT_TENSOR_KERNELS,
};
use metal::nn::state_codec::{
    encode_state_codec_bf16_to_f32, encode_state_codec_f32_to_bf16, StateCodecShape,
    STATE_CODEC_DECODE_BF16_KERNEL, STATE_CODEC_ENCODE_BF16_KERNEL,
};
use metal::nn::swa_attn::{
    encode_kv_compact_tree_ring, encode_kv_rmsnorm_unit_scale_rope_ring, encode_swa_ring_attn,
    encode_swa_ring_attn_prefill_mma_hd128, encode_swa_ring_attn_split_tensor_hd128_bf16,
    encode_swa_ring_attn_tensor_hd128_bf16, encode_swa_ring_attn_tree,
    encode_swa_ring_attn_tree_split_tensor_hd128_bf16, required_swa_attn_kernels,
    swa_ring_tensor_causal_split_plan, swa_ring_tensor_tree_split_plan, SwaRingAttnArgs,
    SwaRingDtype, SwaRingKvPrepArgs, SwaRingTreeAttnArgs, SWA_RING_MAX_SPLITS,
};
use metal::nn::{
    encode_attention_combine, encode_attention_multirow_paged_tree, encode_attention_paged_tree,
    encode_embed_gather, encode_kv_compact_tree_paged, encode_linear, encode_linear_typed,
    encode_q4_decode_g64_f32, encode_q4_decode_g64_gate_up_swiglu_f32, encode_rmsnorm,
    encode_rmsnorm_to_f16, q4_tensor_padded_rows, required_embed_kernels,
    required_ggml_embed_kernels, required_ggml_linear_kernels, required_linear_kernels,
    w4a8_codes_bytes, w4a8_scales_bytes, ActivationFormat, AttentionShape, AttentionSplitShape,
    Buffer, Device, EmbedWeight, EmbedWeightFormat, Encoder, GpuError, HardwareTier, LinearInput,
    LinearParams, LinearScratch, LinearWeight, RawF16Act, WeightFormat, ATTENTION_COMBINE_KERNEL,
    PAGED_TREE_ATTN_KERNELS, Q4_DECODE_G64_KERNELS, RMSNORM_KERNEL, RMSNORM_TO_F16_KERNEL,
};

use crate::config::{
    MuseGlimmerConfig, MuseGlimmerConfigError, MuseGlimmerLayerType, GGUF_VISION_PROJECTOR_TYPE,
};
use crate::ggml_dequant::dequantize_ggml_matrix_to_f32;
use crate::mmap::MappedShard;
use crate::vision::{
    mmproj_ggml_formats, required_vision_ggml_kernels, required_vision_kernels,
    MuseGlimmerVisionError, MuseGlimmerVisionTower,
};
use crate::weights::{
    bind_gguf_linear_zero_copy, bytes_to_f32_vec, check_layer_norm_centering,
    decode_gguf_1d_f32_from_shard, dequantize_affine_g64_to_f32, f32_slice_to_bytes,
    round_f32_to_bf16_f32, validate_gguf_norm_values, Dtype, GgufNormClass, GpuLinearWeight,
    MuseGlimmerGgufWeights, MuseGlimmerUploader, MuseGlimmerWeightError, MuseGlimmerWeights,
    QuantBits,
};

const MUL_SIGMOID_KERNEL: &str = "mul_sigmoid";
const SWA_RING_UPDATE_F32_KERNEL: &str = "swa_ring_update_f32";
const SWA_RING_UPDATE_BF16_KERNEL: &str = "swa_ring_update_bf16";

/// Default maximum tokens per prefill chunk (`1024`, matching `DEFAULT_ANE_BLOCK_ROWS_LIMIT`).
pub const DEFAULT_MAX_BATCH_TOKENS: usize = DEFAULT_ANE_BLOCK_ROWS_LIMIT;

/// Default DFlash-2 target capture layers for 52-layer `Muse-Glimmer-1.5-30B`.
pub const DEFAULT_DFLASH2_TARGET_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];

/// Runtime configuration options for opening a [`MuseGlimmerModel`].
#[derive(Debug, Clone)]
pub struct MuseGlimmerRuntimeOptions {
    /// Maximum context length (tokens) reserved in the global `KvPagePool`.
    pub max_context: usize,
    /// Maximum tokens processed per prefill chunk (also sizes SWA ring headroom `window + max_batch_tokens`).
    pub max_batch_tokens: usize,
    /// Storage format for the 13 global NoPE layers in `KvPagePool`.
    pub kv_format: KvFormat,
    /// Activation precision (`Auto`/`Int8` -> W4A8 MXU, `Bf16` -> W4A16 MXU, `Fp32` -> reference row-major).
    pub activation_format: ActivationFormat,
    /// Storage format for the 39 local SWA-2048 ring buffers (`Bf16` default; `F32` for reference precision).
    pub swa_dtype: SwaRingDtype,
    /// Tokens per physical page in `KvPagePool` (default `32`).
    pub page_size: usize,
    /// Optional explicit physical page count for the shared global `KvPagePool`
    /// (sizing concurrent lanes + hot prefix cache; `None` sizes for `max_context`).
    pub kv_pool_pages: Option<usize>,
    /// Round normalized Q/K to IEEE BF16 RNE before RoPE (matches upstream BF16 reference).
    pub round_qk_bf16: bool,
    /// Whether to attempt loading the 50-layer ViT-G/14 vision tower when present.
    pub load_vision: bool,
    /// Extra Metal kernel names to compile into the same `Device` (e.g. sampling or DFlash-2 kernels).
    pub extra_kernels: Vec<&'static str>,
}

impl Default for MuseGlimmerRuntimeOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            max_batch_tokens: DEFAULT_MAX_BATCH_TOKENS,
            kv_format: KvFormat::Bf16,
            activation_format: ActivationFormat::Auto,
            swa_dtype: SwaRingDtype::Bf16,
            page_size: DEFAULT_KV_PAGE_SIZE,
            kv_pool_pages: None,
            round_qk_bf16: true,
            load_vision: true,
            extra_kernels: Vec::new(),
        }
    }
}

/// Errors returned by `MuseGlimmerModel` loading and execution.
#[derive(Debug)]
pub enum MuseGlimmerModelError {
    Config(MuseGlimmerConfigError),
    Weight(MuseGlimmerWeightError),
    Vision(MuseGlimmerVisionError),
    Gpu(GpuError),
    InvalidInput(String),
}

impl fmt::Display for MuseGlimmerModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "muse_glimmer config error: {err}"),
            Self::Weight(err) => write!(f, "muse_glimmer weight error: {err}"),
            Self::Vision(err) => write!(f, "muse_glimmer vision error: {err}"),
            Self::Gpu(err) => write!(f, "muse_glimmer GPU error: {err}"),
            Self::InvalidInput(msg) => write!(f, "muse_glimmer invalid input: {msg}"),
        }
    }
}

impl std::error::Error for MuseGlimmerModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            Self::Weight(err) => Some(err),
            Self::Vision(err) => Some(err),
            Self::Gpu(err) => Some(err),
            Self::InvalidInput(_) => None,
        }
    }
}

impl From<MuseGlimmerConfigError> for MuseGlimmerModelError {
    fn from(err: MuseGlimmerConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<MuseGlimmerWeightError> for MuseGlimmerModelError {
    fn from(err: MuseGlimmerWeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<MuseGlimmerVisionError> for MuseGlimmerModelError {
    fn from(err: MuseGlimmerVisionError) -> Self {
        Self::Vision(err)
    }
}

impl From<GpuError> for MuseGlimmerModelError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl From<GgufError> for MuseGlimmerModelError {
    fn from(err: GgufError) -> Self {
        Self::Weight(MuseGlimmerWeightError::from(err))
    }
}

/// Return `true` when `kept_indices` is already a contiguous identity prefix `[0, 1, ..., n - 1]`.
pub fn is_identity_prefix(kept_indices: &[u32]) -> bool {
    kept_indices
        .iter()
        .enumerate()
        .all(|(idx, &row)| row == idx as u32)
}

/// Collect every Metal kernel required by `MuseGlimmerModel` across all
/// Apple Silicon hardware tiers (`BaselineMma`, `HalfMma`, `TensorOps`),
/// split KV (paged causal + paged tree + SWA ring), MXU Q4/W4A8/W4A16,
/// Apple8/9 Q4 decode, ANE FFN, state-codec BF16 capture + compaction,
/// optional vision, and caller extras.
pub fn required_muse_glimmer_kernels(
    linear_formats: &[WeightFormat],
    embed_format: EmbedWeightFormat,
    _tier: HardwareTier,
    include_vision: bool,
    extra: &[&'static str],
) -> Vec<&'static str> {
    let mut kernels = Vec::new();
    let mut push_unique = |k: &'static str| {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    };

    for t in HardwareTier::ALL {
        for k in required_linear_kernels(linear_formats, t, true) {
            push_unique(k);
        }
    }
    for &k in QUANT_TENSOR_KERNELS {
        push_unique(k);
    }
    for &k in Q4_DECODE_G64_KERNELS {
        push_unique(k);
    }
    for k in required_embed_kernels(&[embed_format]) {
        push_unique(k);
    }
    for k in required_norm_qk_kernels() {
        push_unique(k);
    }
    for k in required_swa_attn_kernels() {
        push_unique(k);
    }
    for &k in PAGED_KV_KERNELS {
        push_unique(k);
    }
    for &k in PAGED_TREE_ATTN_KERNELS {
        push_unique(k);
    }
    for &k in ANE_FFN_KERNELS {
        push_unique(k);
    }
    for k in [
        RMSNORM_KERNEL,
        RMSNORM_TO_F16_KERNEL,
        MUL_SIGMOID_KERNEL,
        SWIGLU_KERNEL,
        SWIGLU_CONCAT_F32_KERNEL,
        ATTENTION_COMBINE_KERNEL,
        SPLIT_ROWS_5WAY_F32_KERNEL,
        CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL,
        STATE_CODEC_ENCODE_BF16_KERNEL,
        STATE_CODEC_DECODE_BF16_KERNEL,
    ] {
        push_unique(k);
    }
    if include_vision {
        for t in HardwareTier::ALL {
            for k in required_vision_kernels(t) {
                push_unique(k);
            }
        }
    }
    for &k in extra {
        push_unique(k);
    }
    kernels
}

/// Collect every Metal kernel required by a GGUF-backed [`MuseGlimmerModel`]
/// across all dense GGML formats (`Q8_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`,
/// `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`,
/// `IQ2_XXS`, `IQ1_M`, `IQ1_S`), dense `BF16`/`F32` projections, zero-COW
/// interleaved `NORM` 1D RoPE + SWA ring updates, paged global NoPE KV,
/// optional `mmproj` (`BF16`/`Q8_0` + `NORM` 2D axial RoPE), and caller extras.
#[allow(clippy::too_many_arguments)]
pub fn required_muse_glimmer_gguf_kernels(
    ggml_linear_formats: &[GgmlWeightFormat],
    dense_linear_formats: &[WeightFormat],
    embed_ggml_format: Option<GgmlWeightFormat>,
    embed_dense_format: Option<EmbedWeightFormat>,
    _tier: HardwareTier,
    include_vision: bool,
    mmproj_ggml_formats: &[GgmlWeightFormat],
    extra: &[&'static str],
) -> Vec<&'static str> {
    let mut kernels = Vec::new();
    let mut push_unique = |k: &'static str| {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    };

    for t in HardwareTier::ALL {
        for k in required_ggml_linear_kernels(ggml_linear_formats, t) {
            push_unique(k);
        }
        for k in required_linear_kernels(dense_linear_formats, t, true) {
            push_unique(k);
        }
    }
    for k in required_ggml_gate_up_swiglu_kernels(ggml_linear_formats) {
        push_unique(k);
    }
    if let Some(fmt) = embed_ggml_format {
        for k in required_ggml_embed_kernels(&[fmt]) {
            push_unique(k);
        }
    }
    if let Some(fmt) = embed_dense_format {
        for k in required_embed_kernels(&[fmt]) {
            push_unique(k);
        }
    }
    for &k in QUANT_TENSOR_KERNELS {
        push_unique(k);
    }
    for k in required_norm_qk_kernels() {
        push_unique(k);
    }
    for k in required_swa_attn_kernels() {
        push_unique(k);
    }
    for &k in PAGED_KV_KERNELS {
        push_unique(k);
    }
    for &k in PAGED_TREE_ATTN_KERNELS {
        push_unique(k);
    }
    for k in [
        RMSNORM_KERNEL,
        RMSNORM_TO_F16_KERNEL,
        MUL_SIGMOID_KERNEL,
        SWIGLU_KERNEL,
        SWIGLU_CONCAT_F32_KERNEL,
        ATTENTION_COMBINE_KERNEL,
        SPLIT_ROWS_5WAY_F32_KERNEL,
        CAPTURE_COMPACT_TREE_ROWS_BATCHED8_KERNEL,
        STATE_CODEC_ENCODE_BF16_KERNEL,
        STATE_CODEC_DECODE_BF16_KERNEL,
        ROPE_TRAILING_INTERLEAVED_F32_KERNEL,
        MROPE_TRAILING_INTERLEAVED_F32_KERNEL,
        SWA_RING_UPDATE_F32_KERNEL,
        SWA_RING_UPDATE_BF16_KERNEL,
    ] {
        push_unique(k);
    }
    if include_vision {
        for t in HardwareTier::ALL {
            for k in required_vision_kernels(t) {
                push_unique(k);
            }
            for k in required_vision_ggml_kernels(mmproj_ggml_formats, t) {
                push_unique(k);
            }
        }
    }
    for &k in extra {
        push_unique(k);
    }
    kernels
}

/// Output logit mode for [`MuseGlimmerModel::forward_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitMode {
    /// Compute logits for only the final token in the chunk (`[1, vocab_size]`).
    LastToken,
    /// Compute logits for every token in the chunk (`[rows, vocab_size]`, used for teacher-forced NLL & tree verify).
    AllTokens,
    /// Skip `lm_head` and final norm (intermediate prefill chunk).
    None,
}

/// Raw `vision_projection` rows to scatter into a prompt chunk BEFORE the
/// single weightless FP32 token RMSNorm (`rmsnorm_unit_f32`, `eps = 1e-5`).
#[derive(Debug, Clone, Copy)]
pub struct VisionInjection<'a> {
    /// Row indices (`0..chunk_len`) in the current chunk to replace with vision rows.
    pub token_positions: &'a [usize],
    /// Flattened `[token_positions.len(), hidden_size]` FP32 raw `vision_projection` embeddings.
    pub embeddings: &'a [f32],
}

/// Borrowed raw vocabulary descriptors for constructing `dflash2::MetalVocabularyRef`
/// (`TargetVocabInner::Metal`, `draftEmbeddingNorm = false`, `draftSoftcap = false`)
/// without creating a cyclic crate dependency on `dflash2`.
#[derive(Clone, Copy)]
pub struct MuseGlimmerVocabParts<'a> {
    pub device: &'a Device,
    pub vocab_size: usize,
    pub head_vocab_size: usize,
    pub hidden_size: usize,
    /// Raw un-normed `embed_tokens` table (`draftEmbeddingNorm = false`).
    pub embed: EmbedWeight<'a>,
    /// Raw un-softcapped `lm_head` projection (`draftSoftcap = false`).
    pub head: LinearWeight<'a>,
    pub linear_scratch: LinearScratch<'a>,
}

/// Borrowed GGML-capable target vocabulary matrix (`token_embd.weight` or `output.weight`)
/// preserving 64-bit `weight_offset_bytes` (`> 4 GiB` safe) for `T9`/`T10` `DFlash2`
/// cross-format speculative decoding.
#[derive(Clone, Copy)]
pub enum MuseGlimmerGgmlVocabWeight<'a> {
    Ggml {
        format: GgmlWeightFormat,
        weight: &'a Buffer,
        weight_offset_bytes: u64,
        out_features: usize,
        in_features: usize,
    },
    Bf16 {
        weight: &'a Buffer,
        out_features: usize,
        in_features: usize,
    },
    F32 {
        weight: &'a Buffer,
        out_features: usize,
        in_features: usize,
    },
}

impl<'a> MuseGlimmerGgmlVocabWeight<'a> {
    /// 64-bit byte offset inside `weight` (`0` for standalone dense buffers).
    pub const fn weight_offset_bytes(&self) -> u64 {
        match *self {
            Self::Ggml {
                weight_offset_bytes,
                ..
            } => weight_offset_bytes,
            Self::Bf16 { .. } | Self::F32 { .. } => 0,
        }
    }

    /// Underlying [`GgmlWeightFormat`] when backed by a GGML quantized matrix.
    pub const fn ggml_format(&self) -> Option<GgmlWeightFormat> {
        match *self {
            Self::Ggml { format, .. } => Some(format),
            Self::Bf16 { .. } | Self::F32 { .. } => None,
        }
    }

    /// Logical `(out_features, in_features)` dimensions of this matrix.
    pub const fn shape(&self) -> (usize, usize) {
        match *self {
            Self::Ggml {
                out_features,
                in_features,
                ..
            }
            | Self::Bf16 {
                out_features,
                in_features,
                ..
            }
            | Self::F32 {
                out_features,
                in_features,
                ..
            } => (out_features, in_features),
        }
    }

    /// Borrow a [`GgmlWeight`] handle when backed by a GGML quantized matrix.
    pub fn as_ggml_weight(&self) -> Option<GgmlWeight<'a>> {
        match *self {
            Self::Ggml {
                format,
                weight,
                weight_offset_bytes,
                ..
            } => Some(GgmlWeight::new(format, weight, weight_offset_bytes)),
            Self::Bf16 { .. } | Self::F32 { .. } => None,
        }
    }

    /// Borrow a unified [`EmbedWeight`] across `Ggml`, `Bf16`, and `F32`.
    pub const fn as_embed_weight(&self) -> EmbedWeight<'a> {
        match *self {
            Self::Ggml {
                format,
                weight,
                weight_offset_bytes,
                ..
            } => EmbedWeight::Ggml {
                format,
                table: weight,
                table_offset_bytes: weight_offset_bytes,
            },
            Self::Bf16 { weight, .. } => EmbedWeight::Bf16 { table: weight },
            Self::F32 { weight, .. } => EmbedWeight::F32 { table: weight },
        }
    }

    /// Borrow a dense [`LinearWeight`] when backed by `BF16` or `F32`.
    pub const fn as_linear_weight(&self) -> Option<LinearWeight<'a>> {
        match *self {
            Self::Bf16 { weight, .. } => Some(LinearWeight::Bf16 { weight }),
            Self::F32 { weight, .. } => Some(LinearWeight::F32 { weight }),
            Self::Ggml { .. } => None,
        }
    }

    fn from_gpu_linear(w: &'a GpuLinearWeight) -> Option<Self> {
        match w {
            GpuLinearWeight::Ggml {
                format,
                byte_offset,
                weight,
                out_features,
                in_features,
                ..
            } => Some(Self::Ggml {
                format: *format,
                weight,
                weight_offset_bytes: *byte_offset,
                out_features: *out_features,
                in_features: *in_features,
            }),
            GpuLinearWeight::Bf16 {
                weight,
                out_features,
                in_features,
            } => Some(Self::Bf16 {
                weight,
                out_features: *out_features,
                in_features: *in_features,
            }),
            GpuLinearWeight::F32 {
                weight,
                out_features,
                in_features,
            } => Some(Self::F32 {
                weight,
                out_features: *out_features,
                in_features: *in_features,
            }),
            GpuLinearWeight::Affine { .. } => None,
        }
    }
}

impl fmt::Debug for MuseGlimmerGgmlVocabWeight<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Ggml {
                format,
                weight,
                weight_offset_bytes,
                out_features,
                in_features,
            } => f
                .debug_struct("MuseGlimmerGgmlVocabWeight::Ggml")
                .field("format", &format)
                .field("buffer_bytes", &weight.len())
                .field("weight_offset_bytes", &weight_offset_bytes)
                .field("out_features", &out_features)
                .field("in_features", &in_features)
                .finish(),
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => f
                .debug_struct("MuseGlimmerGgmlVocabWeight::Bf16")
                .field("buffer_bytes", &weight.len())
                .field("out_features", &out_features)
                .field("in_features", &in_features)
                .finish(),
            Self::F32 {
                weight,
                out_features,
                in_features,
            } => f
                .debug_struct("MuseGlimmerGgmlVocabWeight::F32")
                .field("buffer_bytes", &weight.len())
                .field("out_features", &out_features)
                .field("in_features", &in_features)
                .finish(),
        }
    }
}

/// Borrowed GGML-capable target vocabulary descriptor exported by
/// [`MuseGlimmerModel::ggml_vocabulary_descriptor`] for `T9`/`T10` `DFlash2`.
///
/// Both tensors are RAW (`draftEmbeddingNorm = false`, `draftSoftcap = false`,
/// `tied_embeddings = false`).
#[derive(Clone, Copy)]
pub struct MuseGlimmerGgmlVocabularyDescriptor<'a> {
    pub device: &'a Device,
    pub vocab_size: usize,
    pub head_vocab_size: usize,
    pub hidden_size: usize,
    /// RAW `token_embd.weight` (`draftEmbeddingNorm = false` — no input `rmsnorm_unit_f32`).
    pub embed: MuseGlimmerGgmlVocabWeight<'a>,
    /// RAW `output.weight` (`draftSoftcap = false` — no `output_multiplier` or `final_logit_softcapping`).
    pub head: MuseGlimmerGgmlVocabWeight<'a>,
    pub linear_scratch: LinearScratch<'a>,
    pub ggml_scratch: GgmlLinearScratch<'a>,
    pub tied_embeddings: bool,
}

/// Preallocated GPU capture buffers for DFlash-2 target hidden-state taps
/// (default `target_layer_ids = [1, 13, 25, 37, 49]`, 0-indexed post-layer
/// residual stream rounded to IEEE BF16 RNE as stored).
pub struct MuseGlimmerCapturePlan {
    target_layer_ids: Vec<usize>,
    max_rows: usize,
    hidden_size: usize,
    /// One `[max_rows, hidden_size]` FP32 slot per captured layer (containing exact BF16-rounded values),
    /// directly consumable by `dflash2::Drafter::encode_commit_captured_slots_small`.
    slots: Vec<Buffer>,
    /// Reusable `[max_rows, hidden_size]` BF16 staging buffer for RNE rounding on GPU.
    bf16_staging: Buffer,
}

impl MuseGlimmerCapturePlan {
    pub fn allocate(
        device: &Device,
        target_layer_ids: &[usize],
        num_layers: usize,
        max_rows: usize,
        hidden_size: usize,
    ) -> Result<Self, MuseGlimmerModelError> {
        if target_layer_ids.is_empty() || max_rows == 0 || hidden_size == 0 {
            return Err(MuseGlimmerModelError::InvalidInput(
                "capture plan requires non-empty target_layer_ids, max_rows > 0, hidden_size > 0"
                    .into(),
            ));
        }
        for &id in target_layer_ids {
            if id >= num_layers {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture target_layer_id {id} >= num_layers {num_layers}"
                )));
            }
        }
        let slot_bytes = max_rows * hidden_size * size_of::<f32>();
        let mut slots = Vec::with_capacity(target_layer_ids.len());
        for _ in target_layer_ids {
            slots.push(device.buffer(slot_bytes)?);
        }
        let bf16_staging = device.buffer(max_rows * hidden_size * size_of::<u16>())?;
        Ok(Self {
            target_layer_ids: target_layer_ids.to_vec(),
            max_rows,
            hidden_size,
            slots,
            bf16_staging,
        })
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn slots(&self) -> &[Buffer] {
        &self.slots
    }

    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn slot_index(&self, layer: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == layer)
    }

    /// Read the first `rows` captured hidden vectors from `slot_idx` as `Vec<f32>`.
    pub fn read_slot_f32(
        &self,
        slot_idx: usize,
        rows: usize,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let buf = self.slots.get(slot_idx).ok_or_else(|| {
            MuseGlimmerModelError::InvalidInput(format!("capture slot {slot_idx} out of range"))
        })?;
        if rows > self.max_rows {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "capture read rows {rows} > max_rows {}",
                self.max_rows
            )));
        }
        let bytes = buf.read_range(0, rows * self.hidden_size * size_of::<f32>())?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    /// Compact non-prefix accepted speculative tree rows in-place across all
    /// captured layer slots for one lane (Invariant C).
    ///
    /// Elides all GPU work when `kept_indices` is already an identity prefix `[0..k)`.
    pub fn encode_compact_tree_rows(
        &self,
        enc: &Encoder<'_>,
        row_offset: usize,
        kept_indices: &[u32],
    ) -> Result<(), GpuError> {
        if is_identity_prefix(kept_indices) {
            return Ok(());
        }
        let path: Vec<usize> = kept_indices.iter().map(|&r| r as usize).collect();
        let slot_refs: Vec<&Buffer> = self.slots.iter().collect();
        encode_capture_compact_tree_rows_batched8(
            enc,
            self.hidden_size,
            &slot_refs,
            &[CaptureCompactTreeLane {
                row_offset,
                path: &path,
            }],
        )
    }

    /// Compact non-prefix accepted speculative tree rows across up to 8 lanes
    /// in a single GPU launch (Invariant C), skipping identity-prefix lanes.
    pub fn encode_compact_tree_rows_batched(
        &self,
        enc: &Encoder<'_>,
        lanes: &[(usize, &[u32])],
    ) -> Result<(), GpuError> {
        let mut paths: Vec<(usize, Vec<usize>)> = Vec::with_capacity(lanes.len());
        for &(row_offset, kept) in lanes {
            if kept.len() > 1 && !is_identity_prefix(kept) {
                paths.push((row_offset, kept.iter().map(|&r| r as usize).collect()));
            }
        }
        if paths.is_empty() {
            return Ok(());
        }
        let slot_refs: Vec<&Buffer> = self.slots.iter().collect();
        let descs: Vec<CaptureCompactTreeLane<'_>> = paths
            .iter()
            .map(|(row_offset, path)| CaptureCompactTreeLane {
                row_offset: *row_offset,
                path: path.as_slice(),
            })
            .collect();
        encode_capture_compact_tree_rows_batched8(enc, self.hidden_size, &slot_refs, &descs)
    }
}

/// Teacher-forced negative log-likelihood and perplexity summary (`genie eval-ppl`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerplexityReport {
    pub total_nll: f64,
    pub token_count: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
}

/// Per-layer SWA ring KV buffers for one active sequence.
pub struct SwaLayerRing {
    pub k_ring: Buffer,
    pub v_ring: Buffer,
}

/// Serializable snapshot of one sequence's split KV state (global `KvPagePool`
/// pages + local SWA ring payloads) for prefix caching, ColdTier, and rollback.
#[derive(Clone)]
pub struct MuseGlimmerSessionSnapshot {
    pub seq_len: usize,
    pub global_pages: Vec<Arc<PhysicalPage>>,
    pub swa_ring_capacity: usize,
    pub swa_dtype: SwaRingDtype,
    pub swa_k_bytes: Vec<Vec<u8>>,
    pub swa_v_bytes: Vec<Vec<u8>>,
}

/// Per-sequence split-KV session:
/// - 13 global NoPE layers paged in shared `KvPagePool` (`page_size = 32`).
/// - 39 local SWA-2048 layers in per-sequence ring buffers (`ring_capacity = sliding_window + max_batch_tokens`).
pub struct MuseGlimmerSession {
    seq_len: usize,
    max_context: usize,
    kv_pool: Arc<KvPagePool>,
    global_pages: Vec<Arc<PhysicalPage>>,
    page_table_buf: Buffer,
    swa_dtype: SwaRingDtype,
    swa_ring_capacity: usize,
    swa_kv_heads: usize,
    swa_head_dim: usize,
    swa_rings: Vec<SwaLayerRing>,
}

impl MuseGlimmerSession {
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    pub const fn swa_ring_capacity(&self) -> usize {
        self.swa_ring_capacity
    }

    pub const fn swa_dtype(&self) -> SwaRingDtype {
        self.swa_dtype
    }

    pub fn global_page_count(&self) -> usize {
        self.global_pages.len()
    }

    pub fn local_layer_count(&self) -> usize {
        self.swa_rings.len()
    }

    pub fn global_pages(&self) -> &[Arc<PhysicalPage>] {
        &self.global_pages
    }

    pub fn swa_rings(&self) -> &[SwaLayerRing] {
        &self.swa_rings
    }

    /// Reset sequence length to `0`, releasing leased global `KvPagePool` pages.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.global_pages.clear();
    }

    /// Rewind logical position to `new_len <= self.seq_len`, releasing any trailing global pages.
    pub fn truncate_to(&mut self, new_len: usize) -> Result<(), MuseGlimmerModelError> {
        if new_len > self.seq_len {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "truncate_to({new_len}) exceeds seq_len {}",
                self.seq_len
            )));
        }
        self.seq_len = new_len;
        let needed_pages = if new_len == 0 {
            0
        } else {
            new_len.div_ceil(self.kv_pool.layout().page_size)
        };
        self.global_pages.truncate(needed_pages);
        Ok(())
    }

    /// Capture a restorable snapshot of global `PhysicalPage` handles and local SWA ring bytes.
    pub fn snapshot(&self) -> Result<MuseGlimmerSessionSnapshot, MuseGlimmerModelError> {
        let ring_bytes = self.swa_ring_capacity
            * self.swa_kv_heads
            * self.swa_head_dim
            * self.swa_dtype.elem_bytes();
        let mut swa_k_bytes = Vec::with_capacity(self.swa_rings.len());
        let mut swa_v_bytes = Vec::with_capacity(self.swa_rings.len());
        for ring in &self.swa_rings {
            swa_k_bytes.push(ring.k_ring.read_range(0, ring_bytes)?);
            swa_v_bytes.push(ring.v_ring.read_range(0, ring_bytes)?);
        }
        Ok(MuseGlimmerSessionSnapshot {
            seq_len: self.seq_len,
            global_pages: self.global_pages.clone(),
            swa_ring_capacity: self.swa_ring_capacity,
            swa_dtype: self.swa_dtype,
            swa_k_bytes,
            swa_v_bytes,
        })
    }

    /// Restore global pages and local SWA ring payloads from `snapshot`.
    pub fn restore(
        &mut self,
        device: &Device,
        snapshot: &MuseGlimmerSessionSnapshot,
    ) -> Result<(), MuseGlimmerModelError> {
        if snapshot.swa_k_bytes.len() != self.swa_rings.len()
            || snapshot.swa_ring_capacity != self.swa_ring_capacity
            || snapshot.swa_dtype != self.swa_dtype
        {
            return Err(MuseGlimmerModelError::InvalidInput(
                "session snapshot geometry mismatch".into(),
            ));
        }
        self.seq_len = snapshot.seq_len;
        self.global_pages = snapshot.global_pages.clone();
        for (idx, ring) in self.swa_rings.iter_mut().enumerate() {
            ring.k_ring = device.buffer_from_bytes(&snapshot.swa_k_bytes[idx])?;
            ring.v_ring = device.buffer_from_bytes(&snapshot.swa_v_bytes[idx])?;
        }
        self.sync_page_table()?;
        Ok(())
    }

    /// Encode hazard-free in-place compaction of accepted speculative tree slots
    /// across ALL 39 local SWA rings AND ALL 13 global `KvPagePool` layers
    /// (Invariant B), eliding all GPU work on identity-prefix paths `[0..k)`.
    pub fn encode_compact_tree(
        &mut self,
        enc: &Encoder<'_>,
        base_len: usize,
        kept_indices: &[u32],
    ) -> Result<(), MuseGlimmerModelError> {
        let new_len = base_len + kept_indices.len();
        if !is_identity_prefix(kept_indices) {
            for ring in &self.swa_rings {
                encode_kv_compact_tree_ring(
                    enc,
                    self.swa_dtype,
                    &ring.k_ring,
                    &ring.v_ring,
                    self.swa_kv_heads,
                    self.swa_head_dim,
                    base_len,
                    self.swa_ring_capacity,
                    kept_indices,
                )?;
            }
            if self.kv_pool.layout().num_attn_layers > 0 && kept_indices.len() > 1 {
                let accepted_usize: Vec<usize> = kept_indices.iter().map(|&r| r as usize).collect();
                let layout = self.kv_pool.layout();
                if layout.format == KvFormat::HqK4V3 {
                    metal::hq_kv::encode_kv_compact_tree_paged_hqk4v3(
                        enc,
                        layout,
                        self.kv_pool.buffer(),
                        &self.page_table_buf,
                        base_len,
                        &accepted_usize,
                    )?;
                } else {
                    encode_kv_compact_tree_paged(
                        enc,
                        layout,
                        self.kv_pool.buffer(),
                        &self.page_table_buf,
                        base_len,
                        &accepted_usize,
                    )?;
                }
            }
        }
        self.truncate_to(new_len)?;
        Ok(())
    }

    /// Compact accepted speculative tree slots across all 39 SWA rings and 13
    /// global `KvPagePool` layers (Invariant B).
    ///
    /// When `kept_indices` is an identity prefix (`[0, 1, ..., k - 1]`),
    /// performs 0 GPU dispatches and 0 command buffers (just `truncate_to`).
    pub fn compact_tree(
        &mut self,
        device: &Device,
        base_len: usize,
        kept_indices: &[u32],
    ) -> Result<(), MuseGlimmerModelError> {
        if is_identity_prefix(kept_indices) {
            return self.truncate_to(base_len + kept_indices.len());
        }
        let enc = device.encode()?;
        self.encode_compact_tree(&enc, base_len, kept_indices)?;
        enc.finish()?;
        Ok(())
    }

    /// Alias for [`Self::compact_tree`] kept for compatibility with existing callers.
    pub fn compact_swa_tree(
        &mut self,
        device: &Device,
        base_len: usize,
        kept_indices: &[u32],
    ) -> Result<(), MuseGlimmerModelError> {
        self.compact_tree(device, base_len, kept_indices)
    }

    fn ensure_global_pages(&mut self, total_tokens: usize) -> Result<(), MuseGlimmerModelError> {
        if total_tokens > self.max_context {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "sequence length {total_tokens} exceeds max_context {}",
                self.max_context
            )));
        }
        if self.kv_pool.layout().num_attn_layers == 0 {
            return Ok(());
        }
        let page_size = self.kv_pool.layout().page_size;
        let need_pages = total_tokens.div_ceil(page_size).max(1);
        // Copy-on-write tail page if the currently written page is shared with a snapshot/prefix cache.
        if self.seq_len > 0 && !self.seq_len.is_multiple_of(page_size) {
            let tail_idx = self.seq_len / page_size;
            if let Some(page) = self.global_pages.get(tail_idx) {
                if Arc::strong_count(page) > 1 {
                    let fresh = self.kv_pool.allocate()?;
                    fresh.write_bytes(page.as_bytes())?;
                    self.global_pages[tail_idx] = Arc::new(fresh);
                }
            }
        }
        while self.global_pages.len() < need_pages {
            self.global_pages.push(Arc::new(self.kv_pool.allocate()?));
        }
        self.sync_page_table()
    }

    fn sync_page_table(&mut self) -> Result<(), MuseGlimmerModelError> {
        let mut raw = Vec::with_capacity(self.global_pages.len().max(1) * size_of::<u32>());
        for p in &self.global_pages {
            raw.extend_from_slice(&p.slot_id().to_le_bytes());
        }
        if raw.is_empty() {
            raw.extend_from_slice(&0u32.to_le_bytes());
        }
        self.page_table_buf.write_range(0, &raw)?;
        Ok(())
    }
}

struct SeparateQkvgWeights {
    q_proj: GpuLinearWeight,
    k_proj: GpuLinearWeight,
    v_proj: GpuLinearWeight,
    gate_proj: GpuLinearWeight,
}

enum AttnQkvgWeights {
    Fused(GpuLinearWeight),
    Separate(Box<SeparateQkvgWeights>),
}

impl AttnQkvgWeights {
    fn accepts_raw_f16(&self, enc: &Encoder<'_>, rows: usize) -> bool {
        match self {
            Self::Fused(w) => weight_accepts_raw_f16(enc, w, rows),
            Self::Separate(sep) => {
                weight_accepts_raw_f16(enc, &sep.q_proj, rows)
                    && weight_accepts_raw_f16(enc, &sep.k_proj, rows)
                    && weight_accepts_raw_f16(enc, &sep.v_proj, rows)
                    && weight_accepts_raw_f16(enc, &sep.gate_proj, rows)
            }
        }
    }
}

struct MlpRowMajorWeights {
    gate_proj: GpuLinearWeight,
    up_proj: GpuLinearWeight,
    down_proj: GpuLinearWeight,
}

struct MlpMxuWeights {
    gate_up: MxuQ4Weight,
    down: MxuQ4Weight,
}

struct MlpGpuWeights {
    row_major: Option<MlpRowMajorWeights>,
    mxu: Option<MlpMxuWeights>,
}

struct DecoderLayerGpuWeights {
    layer_type: MuseGlimmerLayerType,
    rope_theta: f32,
    local_ordinal: Option<usize>,
    global_ordinal: Option<usize>,
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    pre_feedforward_layernorm: Buffer,
    post_feedforward_layernorm: Buffer,
    qkvg: AttnQkvgWeights,
    o_proj: GpuLinearWeight,
    mlp: MlpGpuWeights,
}

struct SplitAttnScratch {
    partial: Buffer,
    meta: Buffer,
}

enum FullAttnQNormMode<'a> {
    Single {
        start_pos: usize,
        depths: Option<&'a Buffer>,
    },
    Positions,
}

struct FullAttnKvLane<'a> {
    session: &'a MuseGlimmerSession,
    row_off: usize,
    tokens: usize,
    start_pos: usize,
    depths: Option<Buffer>,
}

struct HqMultiLaneSpec<'a> {
    session: &'a MuseGlimmerSession,
    row_off: usize,
    tokens: usize,
    start_pos: usize,
    anc_masks: Option<&'a [u32]>,
}

struct LogitsScratch {
    raw: Buffer,
    out: Buffer,
}

struct MuseGlimmerScratch {
    max_rows: usize,
    tokens: Buffer,
    positions: Buffer,
    depths: Buffer,
    residual_x: Buffer,
    normed: Buffer,
    sub_out: Buffer,
    qkvg_out: Buffer,
    q_contig: Buffer,
    k_fallback: Buffer,
    v_fallback: Buffer,
    gate_fallback: Buffer,
    attn_out: Buffer,
    mlp_gate: Buffer,
    mlp_up: Buffer,
    mlp_mid_scales: Buffer,
    logits: Mutex<LogitsScratch>,
    split_attn: Mutex<SplitAttnScratch>,
    linear_act: Buffer,
    linear_skinny_row_sums: Buffer,
    linear_w4a8_codes: Buffer,
    linear_mxu_or_w4a8_scales: Buffer,
    ggml_w_tiled: Option<Buffer>,
    mrope_positions: Option<Buffer>,
    mrope_zero_selector: Option<Buffer>,
    allocated_bytes: usize,
}

impl MuseGlimmerScratch {
    fn allocate(
        device: &Device,
        cfg: &MuseGlimmerConfig,
        max_rows: usize,
        has_ggml_weights: bool,
        use_gguf_norm_rope: bool,
    ) -> Result<Self, GpuError> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let vocab = tc.vocab_size;
        let max_k = h.max(inter).max(q_dim);
        let padded_rows = q4_tensor_padded_rows(max_rows);
        let max_groups = max_k.div_ceil(64);
        let init_splits = INIT_SPLIT_ATTN_SLOTS;
        let mlp_up_bytes =
            (max_rows.max(2) * inter * size_of::<f32>()).max(w4a8_codes_bytes(max_rows, inter));

        // Lazily start logit scratch at 1 row (serving `LogitMode::LastToken` uses ~1.6 MiB
        // instead of `max_rows * vocab * 8` ~1.66 GiB on 30B) and grow on demand for multi-row
        // speculative verify / `LogitMode::AllTokens`.
        let init_logits_bytes = vocab * size_of::<f32>();
        let logits_raw = device.buffer(init_logits_bytes)?;
        let logits_out = device.buffer(init_logits_bytes)?;
        let tokens = device.buffer(max_rows * size_of::<u32>())?;
        let positions = device.buffer(max_rows * size_of::<u32>())?;
        let depths = device.buffer(max_rows.max(64) * size_of::<u32>())?;
        let residual_x = device.buffer(max_rows * h * size_of::<f32>())?;
        let normed = device.buffer(max_rows * h * size_of::<f32>())?;
        let sub_out = device.buffer(max_rows * h * size_of::<f32>())?;
        // Extra +1 row padding allows offset buffer views at `k_off`, `v_off`, `gate_off`
        // to satisfy `tokens * qkvg_dim * 4` byte-length checks with zero split copies.
        let qkvg_out = device.buffer((max_rows + 1) * qkvg_dim * size_of::<f32>())?;
        let q_contig = device.buffer(max_rows * q_dim * size_of::<f32>())?;
        let k_fallback = device.buffer(max_rows * 2 * kv_dim * size_of::<f32>())?;
        let v_fallback = device.buffer(max_rows * kv_dim * size_of::<f32>())?;
        let gate_fallback = device.buffer(max_rows * q_dim * size_of::<f32>())?;
        let attn_out = device.buffer(max_rows * q_dim * size_of::<f32>())?;
        let mlp_gate = device.buffer(max_rows.max(2) * inter * size_of::<f32>())?;
        let mlp_up = device.buffer(mlp_up_bytes)?;
        let mlp_mid_scales = device.buffer(w4a8_scales_bytes(max_rows, inter).max(64))?;
        let split_partial = device.buffer(init_splits * q_dim * size_of::<f32>())?;
        let split_meta =
            device.buffer(init_splits * tc.num_attention_heads * 2 * size_of::<f32>())?;
        let linear_act = device.buffer(padded_rows * max_k * size_of::<f32>())?;
        let linear_skinny_row_sums = device.buffer(max_rows * max_groups * size_of::<f32>())?;
        let linear_w4a8_codes =
            device.buffer(w4a8_codes_bytes(max_rows, max_k).max(padded_rows * max_k))?;
        let linear_mxu_or_w4a8_scales = device.buffer(
            w4a8_scales_bytes(max_rows, max_k).max(padded_rows * max_groups * 2 * size_of::<f32>()),
        )?;

        let ggml_w_tiled = if has_ggml_weights
            && !device.supports_ggml_linear_tensor()
            && max_rows >= GGML_TILED_DEQUANT_MIN_ROWS
        {
            let max_panel = [(q_dim, h), (h, q_dim), (inter, h), (h, inter), (vocab, h)]
                .into_iter()
                .map(|(n, k)| n.saturating_mul(k).saturating_mul(size_of::<u16>()))
                .max()
                .unwrap_or(0)
                .min(GGML_MAX_PANEL_BYTES);
            if max_panel > 0 {
                Some(device.buffer(max_panel)?)
            } else {
                None
            }
        } else {
            None
        };
        let (mrope_positions, mrope_zero_selector) = if use_gguf_norm_rope {
            let pos = device.buffer(max_rows.max(64) * 3 * size_of::<i32>())?;
            let sel = device.buffer_from_bytes(&vec![0u8; (tc.head_dim / 2).max(1)])?;
            (Some(pos), Some(sel))
        } else {
            (None, None)
        };

        let allocated_bytes = tokens.len()
            + positions.len()
            + depths.len()
            + residual_x.len()
            + normed.len()
            + sub_out.len()
            + qkvg_out.len()
            + q_contig.len()
            + k_fallback.len()
            + v_fallback.len()
            + gate_fallback.len()
            + attn_out.len()
            + mlp_gate.len()
            + mlp_up.len()
            + mlp_mid_scales.len()
            + logits_raw.len()
            + logits_out.len()
            + split_partial.len()
            + split_meta.len()
            + linear_act.len()
            + linear_skinny_row_sums.len()
            + linear_w4a8_codes.len()
            + linear_mxu_or_w4a8_scales.len()
            + ggml_w_tiled.as_ref().map_or(0, Buffer::len)
            + mrope_positions.as_ref().map_or(0, Buffer::len)
            + mrope_zero_selector.as_ref().map_or(0, Buffer::len);

        Ok(Self {
            max_rows,
            tokens,
            positions,
            depths,
            residual_x,
            normed,
            sub_out,
            qkvg_out,
            q_contig,
            k_fallback,
            v_fallback,
            gate_fallback,
            attn_out,
            mlp_gate,
            mlp_up,
            mlp_mid_scales,
            logits: Mutex::new(LogitsScratch {
                raw: logits_raw,
                out: logits_out,
            }),
            split_attn: Mutex::new(SplitAttnScratch {
                partial: split_partial,
                meta: split_meta,
            }),
            linear_act,
            linear_skinny_row_sums,
            linear_w4a8_codes,
            linear_mxu_or_w4a8_scales,
            ggml_w_tiled,
            mrope_positions,
            mrope_zero_selector,
            allocated_bytes,
        })
    }

    /// Peak byte footprint including lazy worst-case growth of both
    /// `logits_raw`/`logits_out` and `split_partial`/`split_meta` up to
    /// `max_rows` query tokens.
    fn max_reserved_bytes(&self, tc: &crate::MuseGlimmerTextConfig) -> usize {
        self.allocated_bytes
            .saturating_add(worst_case_logits_growth_bytes(self.max_rows, tc.vocab_size))
            .saturating_add(worst_case_split_attn_growth_bytes(
                self.max_rows,
                tc.q_dim(),
                tc.num_attention_heads,
                tc.head_dim,
                tc.sliding_window,
            ))
    }

    fn ensure_logits(
        &self,
        device: &Device,
        need_bytes: usize,
    ) -> Result<(Buffer, Buffer), GpuError> {
        let mut guard = self
            .logits
            .lock()
            .map_err(|_| GpuError::Encode("logits scratch mutex poisoned".into()))?;
        if guard.raw.len() < need_bytes {
            guard.raw = device.buffer(need_bytes)?;
        }
        if guard.out.len() < need_bytes {
            guard.out = device.buffer(need_bytes)?;
        }
        Ok((guard.raw.clone(), guard.out.clone()))
    }

    fn logits_out_buffer(&self) -> Result<Buffer, GpuError> {
        let guard = self
            .logits
            .lock()
            .map_err(|_| GpuError::Encode("logits scratch mutex poisoned".into()))?;
        Ok(guard.out.clone())
    }

    fn linear_scratch(&self) -> LinearScratch<'_> {
        LinearScratch::new()
            .with_activation(Some(&self.linear_act))
            .with_skinny_row_sums(Some(&self.linear_skinny_row_sums))
            .with_w4a8_codes(Some(&self.linear_w4a8_codes))
            .with_mxu_or_w4a8_scales(Some(&self.linear_mxu_or_w4a8_scales))
    }

    fn ggml_linear_scratch(&self) -> GgmlLinearScratch<'_> {
        GgmlLinearScratch {
            x_half: Some(&self.linear_act),
            w_tiled: self.ggml_w_tiled.as_ref(),
        }
    }

    fn ensure_split_attn(
        &self,
        device: &Device,
        need_partial_bytes: usize,
        need_meta_bytes: usize,
    ) -> Result<(Buffer, Buffer), GpuError> {
        let mut guard = self
            .split_attn
            .lock()
            .map_err(|_| GpuError::Encode("split_attn scratch mutex poisoned".into()))?;
        if guard.partial.len() < need_partial_bytes {
            let cap = need_partial_bytes
                .next_power_of_two()
                .max(need_partial_bytes);
            guard.partial = device.buffer(cap)?;
        }
        if guard.meta.len() < need_meta_bytes {
            let cap = need_meta_bytes.next_power_of_two().max(need_meta_bytes);
            guard.meta = device.buffer(cap)?;
        }
        Ok((guard.partial.clone(), guard.meta.clone()))
    }
}

fn weight_accepts_raw_f16(enc: &Encoder<'_>, weight: &GpuLinearWeight, rows: usize) -> bool {
    if weight.is_ggml() {
        return rows >= 2;
    }
    rows >= 2
        && enc.supports_tensor_matmul()
        && matches!(
            weight.try_weight_format(),
            Some(
                WeightFormat::Q4G64
                    | WeightFormat::Q5G64
                    | WeightFormat::Q6G64
                    | WeightFormat::Q8G64
            )
        )
}

fn raw_f16_padded_rows(rows: usize) -> usize {
    if rows <= 32 {
        rows
    } else {
        q4_tensor_padded_rows(rows)
    }
}

/// One lane descriptor passed to [`MuseGlimmerModel::forward_verify_lanes_with`].
pub struct MuseGlimmerVerifyLane<'a> {
    pub session: &'a mut MuseGlimmerSession,
    pub token_ids: &'a [u32],
    pub depths: &'a [u32],
    pub anc_masks: &'a [u32],
}

/// GPU-resident `muse_glimmer` multimodal inference model.
/// GPU-resident Muse Glimmer 1.5 model.
///
/// **Threading contract (`Send + !Sync`)**: forward entry points mutate shared
/// GPU scratch buffers via `&self`. `MuseGlimmerModel` may be moved to a
/// dedicated resident thread (`Send`), and must be serialized by callers
/// (single thread or external `Mutex`), never shared lock-free across threads.
pub struct MuseGlimmerModel {
    device: Device,
    config: MuseGlimmerConfig,
    options: MuseGlimmerRuntimeOptions,
    layer_norm_centering: NormWeightCentering,
    centering_warning: Option<String>,
    alignment_warnings: Vec<String>,
    embed_tokens: GpuLinearWeight,
    layers: Vec<DecoderLayerGpuWeights>,
    final_norm: Buffer,
    lm_head: GpuLinearWeight,
    vision_tower: Option<MuseGlimmerVisionTower>,
    vision_fallback_warning: Option<String>,
    kv_pool: Arc<KvPagePool>,
    hq_tables: Option<metal::hq_kv::HqCodebookTables>,
    ane_ffn: Option<SharedExecutor>,
    scratch: MuseGlimmerScratch,
    text_weight_bytes: usize,
    pread_loaded_tensors: usize,
    mxu_only_q4: bool,
    use_gguf_norm_rope: bool,
    weight_identity: Option<String>,
    _gguf_shards: Vec<Arc<MappedShard>>,
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl MuseGlimmerModel {
    /// Open `muse_glimmer` from either a SafeTensors/MLX directory or a `.gguf` file
    /// (auto-routing `.gguf` files to [`Self::open_gguf`]).
    pub fn open(
        path: &Path,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        let is_gguf_file = path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if is_gguf_file {
            return Self::open_gguf(path, options);
        }

        let config = MuseGlimmerConfig::from_dir(path)?;
        let weights = MuseGlimmerWeights::open_dir(path)?;
        let (linear_formats, embed_format) = weights.text_weight_formats(&config)?;
        let (vision_eligible, _) = weights.check_vision_eligibility(&config);
        let load_vision = options.load_vision && vision_eligible;

        // Open a probe-free Device with all required Metal 3 + optional Apple10+ Metal 4 kernels.
        let mut kernels = required_muse_glimmer_kernels(
            &linear_formats,
            embed_format,
            HardwareTier::TensorOps,
            load_vision,
            &options.extra_kernels,
        );
        if options.kv_format == KvFormat::HqK4V3 {
            for &name in metal::hq_kv::HQ_KV_KERNELS {
                if !kernels.contains(&name) {
                    kernels.push(name);
                }
            }
        }
        let device = Device::open(&kernels)?;
        Self::from_parts(device, config, &weights, options)
    }

    /// Open a GGUF v3 `muse-glimmer` backbone with automatic compatible `mmproj` discovery
    /// (when `options.load_vision == true`).
    pub fn open_gguf(
        path: &Path,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        Self::open_gguf_with_mmproj(path, None, options)
    }

    /// Alias matching the bring-up naming convention (`load_gguf` -> [`Self::open_gguf`]).
    pub fn load_gguf(
        path: &Path,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        Self::open_gguf(path, options)
    }

    /// Open a GGUF v3 `muse-glimmer` backbone with an optional explicit `mmproj` path
    /// (for `T10` `muse_glimmer_resident` `--mmproj` wiring).
    ///
    /// - If `explicit_mmproj` is `Some(p)`, the `mmproj` header is validated strictly
    ///   (`projector_type == "muse-glimmer-1.5"`, `projection_dim == hidden_size`) and
    ///   any mismatch returns `Err`.
    /// - If `explicit_mmproj` is `None` and `options.load_vision == true`, auto-discovers
    ///   a compatible sibling/parent `mmproj` via `blocks::gguf::discover_compatible_mmproj`.
    pub fn open_gguf_with_mmproj(
        path: &Path,
        explicit_mmproj: Option<&Path>,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        let mut gguf_weights = MuseGlimmerGgufWeights::open(path)?;
        let hidden_size = gguf_weights.config().text_config.hidden_size;

        let mut vision_fallback_warning = None;
        let resolved_mmproj: Option<GgufFile> = if let Some(mm_path) = explicit_mmproj {
            let mm_file = GgufFile::open(mm_path)?;
            gguf_weights.attach_mmproj(Some(&mm_file))?;
            Some(mm_file)
        } else if options.load_vision {
            match discover_compatible_mmproj(path, GGUF_VISION_PROJECTOR_TYPE, hidden_size) {
                Ok(MmprojDiscovery::Selected { path: mm_path, .. }) => {
                    match GgufFile::open(&mm_path).map_err(MuseGlimmerWeightError::from) {
                        Ok(mm_file) => match gguf_weights.attach_mmproj(Some(&mm_file)) {
                            Ok(()) => Some(mm_file),
                            Err(err) => {
                                let msg = format!(
                                    "genie: warning: muse_glimmer: discovered mmproj '{}' failed validation ({err}); continuing text-only",
                                    mm_path.display()
                                );
                                eprintln!("{msg}");
                                vision_fallback_warning = Some(msg);
                                None
                            }
                        },
                        Err(err) => {
                            let msg = format!(
                                "genie: warning: muse_glimmer: failed opening discovered mmproj '{}' ({err}); continuing text-only",
                                mm_path.display()
                            );
                            eprintln!("{msg}");
                            vision_fallback_warning = Some(msg);
                            None
                        }
                    }
                }
                Ok(MmprojDiscovery::Disabled) => None,
                Err(err) => {
                    let msg = format!(
                        "genie: warning: muse_glimmer: mmproj auto-discovery failed ({err}); continuing text-only"
                    );
                    eprintln!("{msg}");
                    vision_fallback_warning = Some(msg);
                    None
                }
            }
        } else {
            None
        };

        let mmproj_formats = resolved_mmproj
            .as_ref()
            .map(mmproj_ggml_formats)
            .unwrap_or_default();
        let summary = gguf_weights.format_summary();
        let mut kernels = required_muse_glimmer_gguf_kernels(
            &summary.ggml_linear_formats,
            &summary.dense_linear_formats,
            summary.embed_ggml_format,
            summary.embed_dense_format,
            HardwareTier::TensorOps,
            resolved_mmproj.is_some(),
            &mmproj_formats,
            &options.extra_kernels,
        );
        if options.kv_format == KvFormat::HqK4V3 {
            for &name in metal::hq_kv::HQ_KV_KERNELS {
                if !kernels.contains(&name) {
                    kernels.push(name);
                }
            }
        }
        let device = Device::open(&kernels)?;
        Self::from_gguf_weights(
            device,
            gguf_weights,
            resolved_mmproj.as_ref(),
            vision_fallback_warning,
            options,
        )
    }

    /// Construct a GPU-resident [`MuseGlimmerModel`] from an already-indexed
    /// [`MuseGlimmerGgufWeights`] and optional `mmproj` [`GgufFile`] on `device`
    /// using zero-copy `MAP_PRIVATE` shard binding (`0` dirty COW pages).
    pub fn from_gguf_weights(
        device: Device,
        gguf_weights: MuseGlimmerGgufWeights,
        mmproj: Option<&GgufFile>,
        vision_fallback_warning: Option<String>,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        let mut config = gguf_weights.config().clone();
        let weight_identity = gguf_weights.weight_identity().to_string();
        let shards = gguf_weights.shards();
        let backbone_shards = shards.backbone_shards();
        let mut mapped_shards = Vec::with_capacity(backbone_shards.len());
        let mut shard_buffers = Vec::with_capacity(backbone_shards.len());
        let mut shard_total_bytes = 0usize;
        for shard_file in backbone_shards {
            let shard_path = shard_file.path.as_deref().ok_or_else(|| {
                MuseGlimmerModelError::InvalidInput("GGUF shard has no backing file path".into())
            })?;
            let mapped =
                Arc::new(MappedShard::open(shard_path).map_err(MuseGlimmerWeightError::from)?);
            let buf = mapped
                .bind_zero_copy_readonly(&device)
                .map_err(MuseGlimmerWeightError::from)?;
            shard_total_bytes = shard_total_bytes.saturating_add(mapped.file_len());
            mapped_shards.push(mapped);
            shard_buffers.push(buf);
        }

        let bind_matrix = |name: &str,
                           out_f: usize,
                           in_f: usize|
         -> Result<GpuLinearWeight, MuseGlimmerWeightError> {
            let t = shards
                .tensor(name)
                .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))?;
            let shard = &mapped_shards[t.shard_index];
            let buf = &shard_buffers[t.shard_index];
            bind_gguf_linear_zero_copy(
                &device,
                shard,
                buf,
                t.shard_index,
                name,
                t.info.ggml_type,
                t.info.data_offset,
                t.info.byte_len,
                out_f,
                in_f,
            )
        };

        let read_1d_norm = |name: &str,
                            expected_len: usize,
                            class: GgufNormClass|
         -> Result<Vec<f32>, MuseGlimmerWeightError> {
            let t = shards
                .tensor(name)
                .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))?;
            let shard = &mapped_shards[t.shard_index];
            let vals = decode_gguf_1d_f32_from_shard(
                shard,
                name,
                t.info.ggml_type,
                t.info.data_offset,
                t.info.byte_len,
                expected_len,
            )?;
            validate_gguf_norm_values(name, class, &vals)?;
            Ok(vals)
        };

        let tc = &config.text_config;
        let embed_tokens = bind_matrix("token_embd.weight", tc.vocab_size, tc.hidden_size)?;
        let lm_head = bind_matrix("output.weight", tc.vocab_size, tc.hidden_size)?;

        // Final `output_norm.weight` is unshifted `SignedHighMagnitude` (`|mean| in [0.50, 10.0]`;
        // real checkpoint has `signed_mean = -0.0112`, `abs_mean = 2.977`).
        let final_norm_vals = read_1d_norm(
            "output_norm.weight",
            tc.hidden_size,
            GgufNormClass::SignedHighMagnitude,
        )?;
        let final_norm = device.buffer_from_bytes(&f32_slice_to_bytes(&final_norm_vals))?;
        let mut uploaded_norm_bytes = final_norm.len();

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut local_idx = 0usize;
        let mut global_idx = 0usize;
        let mut extracted_q_scale: Option<f32> = None;

        for i in 0..tc.num_hidden_layers {
            let attn_norm_v = read_1d_norm(
                &format!("blk.{i}.attn_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;
            let post_attn_v = read_1d_norm(
                &format!("blk.{i}.post_attention_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;
            let ffn_norm_v = read_1d_norm(
                &format!("blk.{i}.ffn_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;
            let post_ffw_v = read_1d_norm(
                &format!("blk.{i}.post_ffw_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;

            // Validate converter-synthesized uniform `attn_q_norm` (~3.87) & `attn_k_norm` (1.0).
            let q_norm_name = format!("blk.{i}.attn_q_norm.weight");
            let q_norm_v =
                read_1d_norm(&q_norm_name, tc.head_dim, GgufNormClass::UnitScalePositive)?;
            let (q_min, q_max) = q_norm_v
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            if (q_max - q_min) > 1e-5 {
                return Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                    "non-uniform '{q_norm_name}' (range [{q_min}, {q_max}]) is unsupported"
                ))
                .into());
            }
            let q_scale = q_norm_v[0];
            match extracted_q_scale {
                None => extracted_q_scale = Some(q_scale),
                Some(prev) if (prev - q_scale).abs() <= 1e-5 => {}
                Some(prev) => {
                    return Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "layer {i} '{q_norm_name}' scale {q_scale} differs from layer 0 scale {prev}"
                    ))
                    .into());
                }
            }

            let k_norm_name = format!("blk.{i}.attn_k_norm.weight");
            let k_norm_v =
                read_1d_norm(&k_norm_name, tc.head_dim, GgufNormClass::UnitScalePositive)?;
            if let Some(&bad) = k_norm_v.iter().find(|&&v| (v - 1.0).abs() > 1e-5) {
                return Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                    "'{k_norm_name}' expected uniform 1.0, got {bad}"
                ))
                .into());
            }

            let input_layernorm = device.buffer_from_bytes(&f32_slice_to_bytes(&attn_norm_v))?;
            let post_attention_layernorm =
                device.buffer_from_bytes(&f32_slice_to_bytes(&post_attn_v))?;
            let pre_feedforward_layernorm =
                device.buffer_from_bytes(&f32_slice_to_bytes(&ffn_norm_v))?;
            let post_feedforward_layernorm =
                device.buffer_from_bytes(&f32_slice_to_bytes(&post_ffw_v))?;
            uploaded_norm_bytes += input_layernorm.len()
                + post_attention_layernorm.len()
                + pre_feedforward_layernorm.len()
                + post_feedforward_layernorm.len();

            // GSQ-RCO assigns heterogeneous bit-widths per projection -> always separate unfused weights.
            let q_proj = bind_matrix(
                &format!("blk.{i}.attn_q.weight"),
                tc.q_dim(),
                tc.hidden_size,
            )?;
            let k_proj = bind_matrix(
                &format!("blk.{i}.attn_k.weight"),
                tc.kv_dim(),
                tc.hidden_size,
            )?;
            let v_proj = bind_matrix(
                &format!("blk.{i}.attn_v.weight"),
                tc.kv_dim(),
                tc.hidden_size,
            )?;
            let gate_proj = bind_matrix(
                &format!("blk.{i}.attn_gate.weight"),
                tc.q_dim(),
                tc.hidden_size,
            )?;
            let o_proj = bind_matrix(
                &format!("blk.{i}.attn_output.weight"),
                tc.hidden_size,
                tc.q_dim(),
            )?;
            let mlp_gate_proj = bind_matrix(
                &format!("blk.{i}.ffn_gate.weight"),
                tc.intermediate_size,
                tc.hidden_size,
            )?;
            let mlp_up_proj = bind_matrix(
                &format!("blk.{i}.ffn_up.weight"),
                tc.intermediate_size,
                tc.hidden_size,
            )?;
            let mlp_down_proj = bind_matrix(
                &format!("blk.{i}.ffn_down.weight"),
                tc.hidden_size,
                tc.intermediate_size,
            )?;

            let layer_type = tc.layer_types[i];
            let (local_ordinal, global_ordinal) = match layer_type {
                MuseGlimmerLayerType::SlidingAttention => {
                    let cur = local_idx;
                    local_idx += 1;
                    (Some(cur), None)
                }
                MuseGlimmerLayerType::FullAttention => {
                    let cur = global_idx;
                    global_idx += 1;
                    (None, Some(cur))
                }
            };

            layers.push(DecoderLayerGpuWeights {
                layer_type,
                rope_theta: tc.layer_rope_theta[i],
                local_ordinal,
                global_ordinal,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                qkvg: AttnQkvgWeights::Separate(Box::new(SeparateQkvgWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    gate_proj,
                })),
                o_proj,
                mlp: MlpGpuWeights {
                    row_major: Some(MlpRowMajorWeights {
                        gate_proj: mlp_gate_proj,
                        up_proj: mlp_up_proj,
                        down_proj: mlp_down_proj,
                    }),
                    mxu: None,
                },
            });
        }

        if let Some(q_scale) = extracted_q_scale {
            config.text_config.qk_scale_factor = q_scale;
        }
        config.validate()?;

        let vision_tower = if let Some(mm_file) = mmproj {
            let (tower, _vc) = MuseGlimmerVisionTower::load_mmproj_file(
                &device,
                mm_file,
                config.text_config.hidden_size,
            )?;
            Some(tower)
        } else {
            None
        };

        let tc = &config.text_config;
        let has_ggml_weights = !gguf_weights.format_summary().ggml_linear_formats.is_empty()
            || gguf_weights.format_summary().embed_ggml_format.is_some();
        let text_weight_bytes = shard_total_bytes.saturating_add(uploaded_norm_bytes);
        let scratch = MuseGlimmerScratch::allocate(
            &device,
            &config,
            options.max_batch_tokens,
            has_ggml_weights,
            true,
        )?;

        let global_layers = tc.global_layer_count();
        let kv_layout = KvPoolLayout::new(
            options.kv_format,
            global_layers,
            options.page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        let min_pages = options.max_context.div_ceil(options.page_size).max(1) + 4;
        let pool_pages = if let Some(requested_pages) = options.kv_pool_pages {
            let page_bytes = kv_layout.slot_bytes().max(1);
            let working_set = device.recommended_max_working_set_bytes() as usize;
            let reserved_bytes = text_weight_bytes.saturating_add(scratch.max_reserved_bytes(tc));
            let headroom_bytes = working_set.saturating_sub(reserved_bytes) / 2;
            let max_safe_pages = (headroom_bytes / page_bytes).max(min_pages);
            requested_pages.clamp(min_pages, max_safe_pages)
        } else {
            min_pages
        };
        let kv_pool = KvPagePool::new(&device, kv_layout, pool_pages)?;
        let hq_tables = if options.kv_format == KvFormat::HqK4V3 && global_layers > 0 {
            Some(
                metal::hq_kv::HqCodebookTables::new(
                    &device,
                    global_layers,
                    tc.num_key_value_heads,
                    tc.head_dim,
                )
                .map_err(|e| MuseGlimmerModelError::Gpu(GpuError::Encode(e.to_string())))?,
            )
        } else {
            None
        };

        Ok(Self {
            device,
            config,
            options,
            layer_norm_centering: NormWeightCentering::OneCentered,
            centering_warning: None,
            alignment_warnings: Vec::new(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            vision_tower,
            vision_fallback_warning,
            kv_pool,
            hq_tables,
            ane_ffn: None,
            scratch,
            text_weight_bytes,
            pread_loaded_tensors: 0,
            mxu_only_q4: false,
            use_gguf_norm_rope: true,
            weight_identity: Some(weight_identity),
            _gguf_shards: mapped_shards,
            _not_sync: std::marker::PhantomData,
        })
    }

    fn from_parts(
        device: Device,
        config: MuseGlimmerConfig,
        weights: &MuseGlimmerWeights,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        let tc = &config.text_config;
        let centering = config.layer_norm_weight_centering();
        let layer_shift = centering.load_shift();

        let (est_text_bytes, est_ffn_q4_bytes) = weights.estimate_text_and_ffn_q4_bytes(&config);
        let enable_mxu = device.supports_w4a8_mxu()
            && options.activation_format != ActivationFormat::Fp32
            && tc.hidden_size.is_multiple_of(64)
            && tc.intermediate_size.is_multiple_of(64);
        let working_set_half = device.recommended_max_working_set_bytes() / 2;
        let drop_row_major_q4 = enable_mxu
            && working_set_half > 0
            && (est_text_bytes as u64).saturating_add(est_ffn_q4_bytes as u64) > working_set_half;

        let mut uploader = MuseGlimmerUploader::new(&device, weights)?;

        let embed_stem = weights.text_key("embed_tokens");
        let embed_tokens = uploader.upload_linear(&embed_stem, tc.vocab_size, tc.hidden_size)?;

        let lm_head_stem = format!("{}lm_head", weights.prefixes.lm_head);
        let lm_head = uploader.upload_linear(&lm_head_stem, tc.vocab_size, tc.hidden_size)?;

        // Final norm is ALWAYS unshifted (`shift = 0.0`, `OneCentered`), never `+1.0`!
        let (final_norm, _) =
            uploader.upload_1d_f32(&weights.text_key("norm.weight"), tc.hidden_size, 0.0)?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut norm_means = Vec::with_capacity(tc.num_hidden_layers * 4);
        let mut local_idx = 0usize;
        let mut global_idx = 0usize;
        let mut resident_bytes = embed_tokens.gpu_bytes() + lm_head.gpu_bytes() + final_norm.len();

        for i in 0..tc.num_hidden_layers {
            let p = weights.text_key(&format!("layers.{i}."));
            let (input_layernorm, m0) = uploader.upload_1d_f32(
                &format!("{p}input_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            let (post_attention_layernorm, m1) = uploader.upload_1d_f32(
                &format!("{p}post_attention_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            let (pre_feedforward_layernorm, m2) = uploader.upload_1d_f32(
                &format!("{p}pre_feedforward_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            let (post_feedforward_layernorm, m3) = uploader.upload_1d_f32(
                &format!("{p}post_feedforward_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            norm_means.extend_from_slice(&[m0, m1, m2, m3]);
            resident_bytes += input_layernorm.len()
                + post_attention_layernorm.len()
                + pre_feedforward_layernorm.len()
                + post_feedforward_layernorm.len();

            let q_stem = format!("{p}self_attn.q_proj");
            let k_stem = format!("{p}self_attn.k_proj");
            let v_stem = format!("{p}self_attn.v_proj");
            let gate_stem = format!("{p}self_attn.gate_proj");
            let qkvg = if let Some(fused) = uploader.upload_linear_concat(
                &[
                    (&q_stem, tc.q_dim()),
                    (&k_stem, tc.kv_dim()),
                    (&v_stem, tc.kv_dim()),
                    (&gate_stem, tc.q_dim()),
                ],
                tc.hidden_size,
            )? {
                resident_bytes += fused.gpu_bytes();
                AttnQkvgWeights::Fused(fused)
            } else {
                let q_proj = uploader.upload_linear(&q_stem, tc.q_dim(), tc.hidden_size)?;
                let k_proj = uploader.upload_linear(&k_stem, tc.kv_dim(), tc.hidden_size)?;
                let v_proj = uploader.upload_linear(&v_stem, tc.kv_dim(), tc.hidden_size)?;
                let gate_proj = uploader.upload_linear(&gate_stem, tc.q_dim(), tc.hidden_size)?;
                resident_bytes += q_proj.gpu_bytes()
                    + k_proj.gpu_bytes()
                    + v_proj.gpu_bytes()
                    + gate_proj.gpu_bytes();
                AttnQkvgWeights::Separate(Box::new(SeparateQkvgWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    gate_proj,
                }))
            };

            let o_proj = uploader.upload_linear(
                &format!("{p}self_attn.o_proj"),
                tc.hidden_size,
                tc.q_dim(),
            )?;
            resident_bytes += o_proj.gpu_bytes();

            let mlp_gate_proj = uploader.upload_linear(
                &format!("{p}mlp.gate_proj"),
                tc.intermediate_size,
                tc.hidden_size,
            )?;
            let mlp_up_proj = uploader.upload_linear(
                &format!("{p}mlp.up_proj"),
                tc.intermediate_size,
                tc.hidden_size,
            )?;
            let mlp_down_proj = uploader.upload_linear(
                &format!("{p}mlp.down_proj"),
                tc.hidden_size,
                tc.intermediate_size,
            )?;

            let mlp = if enable_mxu {
                if let (
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q4,
                        packed: gp,
                        scales: gs,
                        biases: gb,
                        ..
                    },
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q4,
                        packed: up,
                        scales: us,
                        biases: ub,
                        ..
                    },
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q4,
                        packed: dp,
                        scales: ds,
                        biases: db,
                        ..
                    },
                ) = (&mlp_gate_proj, &mlp_up_proj, &mlp_down_proj)
                {
                    let gate_up = repack_q4_slices_to_mxu(
                        &device,
                        tc.hidden_size,
                        MxuGroupSize::G64,
                        &[
                            (tc.intermediate_size, gp, gs, gb),
                            (tc.intermediate_size, up, us, ub),
                        ],
                    )?;
                    let down = repack_q4_slices_to_mxu(
                        &device,
                        tc.intermediate_size,
                        MxuGroupSize::G64,
                        &[(tc.hidden_size, dp, ds, db)],
                    )?;
                    resident_bytes += (gate_up.resident_bytes() + down.resident_bytes()) as usize;
                    let row_major = if drop_row_major_q4 {
                        // Drop per-layer row-major Q4 buffers immediately (`MxuOnlyQ4`, 0.00% UMA bloat).
                        drop(mlp_gate_proj);
                        drop(mlp_up_proj);
                        drop(mlp_down_proj);
                        None
                    } else {
                        resident_bytes += mlp_gate_proj.gpu_bytes()
                            + mlp_up_proj.gpu_bytes()
                            + mlp_down_proj.gpu_bytes();
                        Some(MlpRowMajorWeights {
                            gate_proj: mlp_gate_proj,
                            up_proj: mlp_up_proj,
                            down_proj: mlp_down_proj,
                        })
                    };
                    MlpGpuWeights {
                        row_major,
                        mxu: Some(MlpMxuWeights { gate_up, down }),
                    }
                } else {
                    resident_bytes += mlp_gate_proj.gpu_bytes()
                        + mlp_up_proj.gpu_bytes()
                        + mlp_down_proj.gpu_bytes();
                    MlpGpuWeights {
                        row_major: Some(MlpRowMajorWeights {
                            gate_proj: mlp_gate_proj,
                            up_proj: mlp_up_proj,
                            down_proj: mlp_down_proj,
                        }),
                        mxu: None,
                    }
                }
            } else {
                resident_bytes +=
                    mlp_gate_proj.gpu_bytes() + mlp_up_proj.gpu_bytes() + mlp_down_proj.gpu_bytes();
                MlpGpuWeights {
                    row_major: Some(MlpRowMajorWeights {
                        gate_proj: mlp_gate_proj,
                        up_proj: mlp_up_proj,
                        down_proj: mlp_down_proj,
                    }),
                    mxu: None,
                }
            };

            let layer_type = tc.layer_types[i];
            let (local_ordinal, global_ordinal) = match layer_type {
                MuseGlimmerLayerType::SlidingAttention => {
                    let cur = local_idx;
                    local_idx += 1;
                    (Some(cur), None)
                }
                MuseGlimmerLayerType::FullAttention => {
                    let cur = global_idx;
                    global_idx += 1;
                    (None, Some(cur))
                }
            };

            layers.push(DecoderLayerGpuWeights {
                layer_type,
                rope_theta: tc.layer_rope_theta[i],
                local_ordinal,
                global_ordinal,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                qkvg,
                o_proj,
                mlp,
            });
        }

        let centering_warning = check_layer_norm_centering(centering, &norm_means);
        let text_weight_bytes = resident_bytes;
        let pread_loaded_tensors = uploader.pread_loaded_tensors();
        let mxu_only_q4 = !layers.is_empty()
            && layers
                .iter()
                .all(|l| l.mlp.mxu.is_some() && l.mlp.row_major.is_none());

        // Optional 50-layer ViT-G/14 vision tower with clean text-only fallback on omission/quantized weights.
        let (vision_tower, vision_fallback_warning) = if options.load_vision {
            MuseGlimmerVisionTower::try_load(&device, &config, weights)?
        } else {
            (None, None)
        };

        let scratch =
            MuseGlimmerScratch::allocate(&device, &config, options.max_batch_tokens, false, false)?;

        // Split KV: KvPagePool holds ONLY the 13 global NoPE layers (not all 52 layers!).
        let global_layers = tc.global_layer_count();
        let kv_layout = KvPoolLayout::new(
            options.kv_format,
            global_layers,
            options.page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        // Reserve capacity for max_context plus headroom for snapshots / concurrent sessions,
        // honoring explicit `kv_pool_pages` (capped to post-weight & post-scratch UMA headroom).
        let min_pages = options.max_context.div_ceil(options.page_size).max(1) + 4;
        let pool_pages = if let Some(requested_pages) = options.kv_pool_pages {
            let page_bytes = kv_layout.slot_bytes().max(1);
            let working_set = device.recommended_max_working_set_bytes() as usize;
            let reserved_bytes = text_weight_bytes.saturating_add(scratch.max_reserved_bytes(tc));
            let headroom_bytes = working_set.saturating_sub(reserved_bytes) / 2;
            let max_safe_pages = (headroom_bytes / page_bytes).max(min_pages);
            requested_pages.clamp(min_pages, max_safe_pages)
        } else {
            min_pages
        };
        let kv_pool = KvPagePool::new(&device, kv_layout, pool_pages)?;
        let hq_tables = if options.kv_format == KvFormat::HqK4V3 && global_layers > 0 {
            Some(
                metal::hq_kv::HqCodebookTables::new(
                    &device,
                    global_layers,
                    tc.num_key_value_heads,
                    tc.head_dim,
                )
                .map_err(|e| MuseGlimmerModelError::Gpu(GpuError::Encode(e.to_string())))?,
            )
        } else {
            None
        };

        Ok(Self {
            device,
            config,
            options,
            layer_norm_centering: centering,
            centering_warning,
            alignment_warnings: weights.alignment_warnings().to_vec(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            vision_tower,
            vision_fallback_warning,
            kv_pool,
            hq_tables,
            ane_ffn: None,
            scratch,
            text_weight_bytes,
            pread_loaded_tensors,
            mxu_only_q4,
            use_gguf_norm_rope: false,
            weight_identity: None,
            _gguf_shards: Vec::new(),
            _not_sync: std::marker::PhantomData,
        })
    }

    /// Whether Apple10 `MxuOnlyQ4` streaming repack released duplicate row-major Q4 FFN buffers.
    pub const fn is_mxu_only_q4(&self) -> bool {
        self.mxu_only_q4
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.config
    }

    pub const fn options(&self) -> &MuseGlimmerRuntimeOptions {
        &self.options
    }

    pub const fn layer_norm_centering(&self) -> NormWeightCentering {
        self.layer_norm_centering
    }

    pub fn centering_warning(&self) -> Option<&str> {
        self.centering_warning.as_deref()
    }

    pub fn alignment_warnings(&self) -> &[String] {
        &self.alignment_warnings
    }

    pub fn vision_tower(&self) -> Option<&MuseGlimmerVisionTower> {
        self.vision_tower.as_ref()
    }

    pub fn vision_fallback_warning(&self) -> Option<&str> {
        self.vision_fallback_warning.as_deref()
    }

    pub fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    pub const fn text_weight_bytes(&self) -> usize {
        self.text_weight_bytes
    }

    pub const fn pread_loaded_tensors(&self) -> usize {
        self.pread_loaded_tensors
    }

    /// Whether this model was loaded from a GGUF checkpoint using zero-COW
    /// adjacent-pair (`NORM`) 1D RoPE on SWA layers.
    pub const fn use_gguf_norm_rope(&self) -> bool {
        self.use_gguf_norm_rope
    }

    /// Deterministic SHA-256 Cold-Tier `weight_identity()` digest for GGUF
    /// checkpoints (covering backbone shards/tensors + active `mmproj`), or
    /// `None` for SafeTensors/MLX checkpoints.
    pub fn weight_identity(&self) -> Option<&str> {
        self.weight_identity.as_deref()
    }

    /// Borrow raw un-normed token embeddings and un-softcapped `lm_head` for
    /// `dflash2::MetalVocabularyRef` (`draftEmbeddingNorm = false`, `draftSoftcap = false`).
    pub fn vocab_parts(&self) -> MuseGlimmerVocabParts<'_> {
        self.try_vocab_parts().expect(
            "vocab_parts() requires non-GGML lm_head; use ggml_vocabulary_descriptor() for GGUF models",
        )
    }

    /// Fallible variant of [`Self::vocab_parts`] returning `None` when `lm_head` is GGML-quantized.
    pub fn try_vocab_parts(&self) -> Option<MuseGlimmerVocabParts<'_>> {
        let tc = &self.config.text_config;
        let head = self.lm_head.try_as_linear_weight()?;
        Some(MuseGlimmerVocabParts {
            device: &self.device,
            vocab_size: tc.vocab_size,
            head_vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            embed: self.embed_tokens.as_embed_weight(),
            head,
            linear_scratch: self.scratch.linear_scratch(),
        })
    }

    /// Export raw GGML-capable target vocabulary descriptors (`token_embd.weight` +
    /// `output.weight` with 64-bit `weight_offset_bytes`, `draftEmbeddingNorm = false`,
    /// `draftSoftcap = false`) for `T9`/`T10` `DFlash2` cross-format speculative decoding.
    pub fn ggml_vocabulary_descriptor(&self) -> Option<MuseGlimmerGgmlVocabularyDescriptor<'_>> {
        let tc = &self.config.text_config;
        let embed = MuseGlimmerGgmlVocabWeight::from_gpu_linear(&self.embed_tokens)?;
        let head = MuseGlimmerGgmlVocabWeight::from_gpu_linear(&self.lm_head)?;
        Some(MuseGlimmerGgmlVocabularyDescriptor {
            device: &self.device,
            vocab_size: tc.vocab_size,
            head_vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            embed,
            head,
            linear_scratch: self.scratch.linear_scratch(),
            ggml_scratch: self.scratch.ggml_linear_scratch(),
            tied_embeddings: tc.tie_word_embeddings,
        })
    }

    /// Allocate a fresh per-sequence split-KV session (`KvPagePool` for global
    /// NoPE layers + ring buffers sized `sliding_window + max_batch_tokens` for
    /// local SWA layers).
    pub fn new_session(&self) -> Result<MuseGlimmerSession, MuseGlimmerModelError> {
        let tc = &self.config.text_config;
        let local_layers = tc.local_layer_count();
        let ring_capacity = tc.sliding_window + self.options.max_batch_tokens;
        let ring_bytes = ring_capacity
            * tc.num_key_value_heads
            * tc.head_dim
            * self.options.swa_dtype.elem_bytes();
        let mut swa_rings = Vec::with_capacity(local_layers);
        for _ in 0..local_layers {
            swa_rings.push(SwaLayerRing {
                k_ring: self.device.buffer(ring_bytes)?,
                v_ring: self.device.buffer(ring_bytes)?,
            });
        }
        let max_pages = self
            .options
            .max_context
            .div_ceil(self.options.page_size)
            .max(1);
        let page_table_buf = self.device.buffer(max_pages * size_of::<u32>())?;
        Ok(MuseGlimmerSession {
            seq_len: 0,
            max_context: self.options.max_context,
            kv_pool: Arc::clone(&self.kv_pool),
            global_pages: Vec::new(),
            page_table_buf,
            swa_dtype: self.options.swa_dtype,
            swa_ring_capacity: ring_capacity,
            swa_kv_heads: tc.num_key_value_heads,
            swa_head_dim: tc.head_dim,
            swa_rings,
        })
    }

    /// Allocate a [`MuseGlimmerCapturePlan`] for DFlash-2 hidden-state taps.
    pub fn new_capture_plan(
        &self,
        target_layer_ids: &[usize],
        max_rows: usize,
    ) -> Result<MuseGlimmerCapturePlan, MuseGlimmerModelError> {
        MuseGlimmerCapturePlan::allocate(
            &self.device,
            target_layer_ids,
            self.config.text_config.num_hidden_layers,
            max_rows,
            self.config.text_config.hidden_size,
        )
    }

    /// Advance `session` by `token_ids` (with optional raw `vision_projection`
    /// row injection before Layer 0's single weightless FP32 token RMSNorm),
    /// returning post-multiplier + post-softcap logits according to `logit_mode`.
    pub fn forward_chunk(
        &self,
        session: &mut MuseGlimmerSession,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let out_rows = self.forward_chunk_with(
            session,
            token_ids,
            vision,
            logit_mode,
            capture,
            |_enc, _logits| Ok(()),
        )?;
        if out_rows == 0 {
            return Ok(Vec::new());
        }
        let bytes = self.scratch.logits_out_buffer()?.read_range(
            0,
            out_rows * self.config.text_config.vocab_size * size_of::<f32>(),
        )?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    /// Advance `session` by `token_ids`, invoking `with_logits(enc, logits_out)`
    /// inside the same Metal command buffer (e.g. for `GpuSampler::encode_draw_rows`,
    /// avoiding a multi-MiB host logit copy). Returns the number of computed logit rows.
    pub fn forward_chunk_with<F>(
        &self,
        session: &mut MuseGlimmerSession,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
        with_logits: F,
    ) -> Result<usize, MuseGlimmerModelError>
    where
        F: Fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let rows = token_ids.len();
        if rows == 0 {
            return Ok(0);
        }
        if rows > self.scratch.max_rows {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "chunk length {rows} exceeds max_batch_tokens {}",
                self.scratch.max_rows
            )));
        }
        let tc = &self.config.text_config;
        for &tok in token_ids {
            if tok as usize >= tc.vocab_size {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "token id {tok} >= vocab_size {}",
                    tc.vocab_size
                )));
            }
        }
        if let Some(vis) = vision {
            if vis.embeddings.len() != vis.token_positions.len() * tc.hidden_size {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "vision embeddings len {} != {} * {}",
                    vis.embeddings.len(),
                    vis.token_positions.len(),
                    tc.hidden_size
                )));
            }
            for &pos in vis.token_positions {
                if pos >= rows {
                    return Err(MuseGlimmerModelError::InvalidInput(format!(
                        "vision token_position {pos} >= chunk rows {rows}"
                    )));
                }
            }
        }
        if let Some(cap) = capture {
            if rows > cap.max_rows {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture plan max_rows {} < chunk rows {rows}",
                    cap.max_rows
                )));
            }
        }

        let start_pos = session.seq_len;
        session.ensure_global_pages(start_pos + rows)?;

        // Check ANE FFN co-prefill eligibility + zero-copy SWA ring retry invariant.
        let ane_candidate = self.ane_ffn.as_ref().filter(|lane| {
            lane.splits(rows)
                && swa_ring_supports_zero_copy_retry(
                    tc.sliding_window,
                    session.swa_ring_capacity,
                    start_pos,
                    rows,
                )
        });

        let out_rows = if let Some(executor) = ane_candidate {
            let session_ref: &MuseGlimmerSession = session;
            run_ane_block_retryable(
                executor,
                |lane| {
                    self.run_chunk_with_ane(
                        lane,
                        session_ref,
                        start_pos,
                        token_ids,
                        vision,
                        logit_mode,
                        capture,
                        &with_logits,
                    )
                },
                || Ok(()),
                || {
                    self.run_chunk_pure_gpu(
                        session_ref,
                        start_pos,
                        token_ids,
                        vision,
                        logit_mode,
                        capture,
                        &with_logits,
                    )
                },
            )?
        } else {
            self.run_chunk_pure_gpu(
                session,
                start_pos,
                token_ids,
                vision,
                logit_mode,
                capture,
                &with_logits,
            )?
        };

        session.seq_len = start_pos + rows;
        Ok(out_rows)
    }

    /// Speculative tree verification (`1..=16` tokens with arbitrary tree `depths` and
    /// `anc_masks`), returning `[tokens, vocab_size]` post-multiplier + post-softcap logits.
    pub fn forward_tree(
        &self,
        session: &mut MuseGlimmerSession,
        token_ids: &[u32],
        depths: &[u32],
        anc_masks: &[u32],
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let out_rows = self.forward_tree_with(
            session,
            token_ids,
            depths,
            anc_masks,
            capture,
            |_enc, _logits| Ok(()),
        )?;
        let bytes = self.scratch.logits_out_buffer()?.read_range(
            0,
            out_rows * self.config.text_config.vocab_size * size_of::<f32>(),
        )?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    /// Speculative tree verification (`1..=16` tokens with arbitrary tree `depths` and
    /// `anc_masks`), invoking `with_logits(enc, logits_out)` inside the verify command
    /// buffer (e.g. `GpuSampler::encode_draw_rows` / `encode_spec_tree_reject_rows`).
    pub fn forward_tree_with<F>(
        &self,
        session: &mut MuseGlimmerSession,
        token_ids: &[u32],
        depths: &[u32],
        anc_masks: &[u32],
        capture: Option<&MuseGlimmerCapturePlan>,
        with_logits: F,
    ) -> Result<usize, MuseGlimmerModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let rows = token_ids.len();
        if rows == 0 || rows > 16 || depths.len() != rows || anc_masks.len() != rows {
            return Err(MuseGlimmerModelError::InvalidInput(
                "forward_tree requires 1..=16 tokens with matching depths and anc_masks".into(),
            ));
        }
        if let Some(cap) = capture {
            if rows > cap.max_rows {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture plan max_rows {} < tree rows {rows}",
                    cap.max_rows
                )));
            }
        }
        let start_pos = session.seq_len;
        session.ensure_global_pages(start_pos + rows)?;

        let tok_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.scratch.tokens.clone().write_range(0, &tok_bytes)?;
        let depths_bytes: Vec<u8> = depths.iter().flat_map(|d| d.to_le_bytes()).collect();
        self.scratch.depths.clone().write_range(0, &depths_bytes)?;
        if let Some(mrope_pos) = self.scratch.mrope_positions.as_ref() {
            let mut mpos_bytes = Vec::with_capacity(rows * 3 * size_of::<i32>());
            for &d in depths {
                let p = (start_pos as u32 + d) as i32;
                mpos_bytes.extend_from_slice(&p.to_le_bytes());
                mpos_bytes.extend_from_slice(&0i32.to_le_bytes());
                mpos_bytes.extend_from_slice(&0i32.to_le_bytes());
            }
            mrope_pos.clone().write_range(0, &mpos_bytes)?;
        }

        let enc = self.device.encode()?;
        self.encode_input_embed_and_norm(&enc, rows, false)?;
        for (i, layer) in self.layers.iter().enumerate() {
            self.encode_layer_attn_tree(
                &enc,
                layer,
                session,
                start_pos,
                rows,
                &self.scratch.depths,
                depths,
                anc_masks,
            )?;
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)?;
        }
        let (out_rows, logits_out) = self.encode_final_logits(&enc, rows, LogitMode::AllTokens)?;
        if let Some(logits_out) = logits_out.as_ref() {
            with_logits(&enc, logits_out)?;
        }
        enc.finish()?;

        session.seq_len = start_pos + rows;
        Ok(out_rows)
    }

    /// Batched single-token decode (`1` token/lane across `1..=8` lanes) in ONE
    /// shared forward pass, returning `[lanes.len(), vocab_size]` logits.
    pub fn forward_decode_batch(
        &self,
        lanes: &mut [(&mut MuseGlimmerSession, u32)],
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let rows = lanes.len();
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.forward_decode_batch_with(lanes, capture, |_enc, _logits| Ok(()))?;
        let bytes = self.scratch.logits_out_buffer()?.read_range(
            0,
            rows * self.config.text_config.vocab_size * size_of::<f32>(),
        )?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    /// Batched single-token decode (`1` token/lane across `1..=8` lanes) in ONE
    /// shared forward pass, invoking `with_logits(enc, logits_out)` inside the
    /// same Metal command buffer (e.g. per-lane `GpuSampler::encode_draw_rows`).
    pub fn forward_decode_batch_with<F>(
        &self,
        lanes: &mut [(&mut MuseGlimmerSession, u32)],
        capture: Option<&MuseGlimmerCapturePlan>,
        with_logits: F,
    ) -> Result<(), MuseGlimmerModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let rows = lanes.len();
        if rows == 0 {
            return Ok(());
        }
        if rows > self.scratch.max_rows {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "forward_decode_batch lanes {rows} exceeds max_batch_tokens {}",
                self.scratch.max_rows
            )));
        }
        let tc = &self.config.text_config;
        if let Some(cap) = capture {
            if rows > cap.max_rows {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture plan max_rows {} < batch lanes {rows}",
                    cap.max_rows
                )));
            }
        }
        let mut start_positions = Vec::with_capacity(rows);
        let mut tok_bytes = Vec::with_capacity(rows * size_of::<u32>());
        let mut pos_bytes = Vec::with_capacity(rows * size_of::<u32>());
        for (session, tok) in lanes.iter_mut() {
            if *tok as usize >= tc.vocab_size {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "token id {} >= vocab_size {}",
                    *tok, tc.vocab_size
                )));
            }
            let pos = session.seq_len;
            session.ensure_global_pages(pos + 1)?;
            start_positions.push(pos);
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
            pos_bytes.extend_from_slice(&(pos as u32).to_le_bytes());
        }
        self.scratch.tokens.clone().write_range(0, &tok_bytes)?;
        self.scratch.positions.clone().write_range(0, &pos_bytes)?;
        if let Some(mrope_pos) = self.scratch.mrope_positions.as_ref() {
            let mut mpos_bytes = Vec::with_capacity(rows * 3 * size_of::<i32>());
            for &pos in &start_positions {
                let p = pos as i32;
                mpos_bytes.extend_from_slice(&p.to_le_bytes());
                mpos_bytes.extend_from_slice(&0i32.to_le_bytes());
                mpos_bytes.extend_from_slice(&0i32.to_le_bytes());
            }
            mrope_pos.clone().write_range(0, &mpos_bytes)?;
        }

        let enc = self.device.encode()?;
        self.encode_input_embed_and_norm(&enc, rows, false)?;
        for (i, layer) in self.layers.iter().enumerate() {
            self.encode_layer_attn_decode_batch(&enc, layer, lanes, &start_positions)?;
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)?;
        }
        let (_, logits_out) = self.encode_final_logits(&enc, rows, LogitMode::AllTokens)?;
        if let Some(logits_out) = logits_out.as_ref() {
            with_logits(&enc, logits_out)?;
        }
        enc.finish()?;

        for ((session, _), pos) in lanes.iter_mut().zip(start_positions) {
            session.seq_len = pos + 1;
        }
        Ok(())
    }

    /// Batched multi-lane speculative tree verification (`W_l in 1..=16`,
    /// `total_rows <= 64`) in ONE shared forward pass, returning after `enc.finish()`.
    pub fn forward_verify_lanes_with<P, F>(
        &self,
        lanes: &mut [MuseGlimmerVerifyLane<'_>],
        capture: Option<&MuseGlimmerCapturePlan>,
        pre_encode: P,
        with_logits: F,
    ) -> Result<(), MuseGlimmerModelError>
    where
        P: FnOnce(&Encoder<'_>) -> Result<(), GpuError>,
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_verify_lanes_with_tail(
            lanes,
            capture,
            pre_encode,
            with_logits,
            |_model| Ok(()),
        )
    }

    /// Batched multi-lane speculative tree verification with async CB1 submission +
    /// `after_commit` tail hook (for overlapping `CB2` DFlash-2 `draft_ahead`
    /// while `CB1` executes on GPU!).
    pub fn forward_verify_lanes_with_tail<P, F, T, A>(
        &self,
        lanes: &mut [MuseGlimmerVerifyLane<'_>],
        capture: Option<&MuseGlimmerCapturePlan>,
        pre_encode: P,
        with_logits: F,
        after_commit: A,
    ) -> Result<T, MuseGlimmerModelError>
    where
        P: FnOnce(&Encoder<'_>) -> Result<(), GpuError>,
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
        A: FnOnce(&MuseGlimmerModel) -> Result<T, GpuError>,
    {
        if lanes.is_empty() {
            return after_commit(self).map_err(MuseGlimmerModelError::Gpu);
        }
        let tc = &self.config.text_config;
        let mut total_rows = 0usize;
        let mut start_positions = Vec::with_capacity(lanes.len());
        let mut row_offsets = Vec::with_capacity(lanes.len());
        for lane in lanes.iter_mut() {
            let w = lane.token_ids.len();
            if w == 0 || w > 16 || lane.depths.len() != w || lane.anc_masks.len() != w {
                return Err(MuseGlimmerModelError::InvalidInput(
                    "forward_verify_lanes_with requires 1..=16 tokens per lane with matching depths and anc_masks".into(),
                ));
            }
            for &tok in lane.token_ids {
                if tok as usize >= tc.vocab_size {
                    return Err(MuseGlimmerModelError::InvalidInput(format!(
                        "token id {tok} >= vocab_size {}",
                        tc.vocab_size
                    )));
                }
            }
            let pos = lane.session.seq_len;
            lane.session.ensure_global_pages(pos + w)?;
            start_positions.push(pos);
            row_offsets.push(total_rows);
            total_rows += w;
        }
        if total_rows > self.scratch.max_rows || total_rows > 64 {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "forward_verify_lanes_with total_rows {total_rows} exceeds limit {}",
                self.scratch.max_rows.min(64)
            )));
        }
        if let Some(cap) = capture {
            if total_rows > cap.max_rows {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture plan max_rows {} < verify total_rows {total_rows}",
                    cap.max_rows
                )));
            }
        }

        let mut tok_bytes = Vec::with_capacity(total_rows * size_of::<u32>());
        let mut pos_bytes = Vec::with_capacity(total_rows * size_of::<u32>());
        let mut dep_bytes = Vec::with_capacity(total_rows * size_of::<u32>());
        for (lane, &start_pos) in lanes.iter().zip(&start_positions) {
            for (&tok, &depth) in lane.token_ids.iter().zip(lane.depths.iter()) {
                tok_bytes.extend_from_slice(&tok.to_le_bytes());
                pos_bytes.extend_from_slice(&(start_pos as u32 + depth).to_le_bytes());
                dep_bytes.extend_from_slice(&depth.to_le_bytes());
            }
        }
        self.scratch.tokens.clone().write_range(0, &tok_bytes)?;
        self.scratch.positions.clone().write_range(0, &pos_bytes)?;
        self.scratch.depths.clone().write_range(0, &dep_bytes)?;
        if let Some(mrope_pos) = self.scratch.mrope_positions.as_ref() {
            let mut mpos_bytes = Vec::with_capacity(total_rows * 3 * size_of::<i32>());
            for (lane, &start_pos) in lanes.iter().zip(&start_positions) {
                for &depth in lane.depths {
                    let p = (start_pos as u32 + depth) as i32;
                    mpos_bytes.extend_from_slice(&p.to_le_bytes());
                    mpos_bytes.extend_from_slice(&0i32.to_le_bytes());
                    mpos_bytes.extend_from_slice(&0i32.to_le_bytes());
                }
            }
            mrope_pos.clone().write_range(0, &mpos_bytes)?;
        }

        let enc = self.device.encode()?;
        pre_encode(&enc)?;
        self.encode_input_embed_and_norm(&enc, total_rows, false)?;
        for (i, layer) in self.layers.iter().enumerate() {
            self.encode_layer_attn_verify_lanes(
                &enc,
                layer,
                lanes,
                &start_positions,
                &row_offsets,
                total_rows,
            )?;
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, total_rows, capture)?;
        }
        let (_, logits_out) = self.encode_final_logits(&enc, total_rows, LogitMode::AllTokens)?;
        if let Some(logits_out) = logits_out.as_ref() {
            with_logits(&enc, logits_out)?;
        }
        let ticket = enc.commit_async()?;

        // Launch optional overlapping CB2 tail (e.g. DFlash-2 draft_ahead) BEFORE blocking on CB1!
        let tail_res = after_commit(self);
        let wait_res = ticket.wait();
        wait_res?;
        let tail = tail_res?;

        for (lane, pos) in lanes.iter_mut().zip(start_positions) {
            lane.session.seq_len = pos + lane.token_ids.len();
        }
        Ok(tail)
    }

    /// Teacher-forced negative log-likelihood and perplexity over `token_ids`,
    /// chunked at `chunk_size` (`<= max_batch_tokens`) for `genie eval-ppl`.
    pub fn eval_nll(
        &self,
        token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<PerplexityReport, MuseGlimmerModelError> {
        if token_ids.len() < 2 {
            return Err(MuseGlimmerModelError::InvalidInput(
                "eval_nll requires at least 2 tokens".into(),
            ));
        }
        let step = chunk_size.clamp(1, self.scratch.max_rows);
        let tc = &self.config.text_config;
        let vocab = tc.vocab_size;
        let mut session = self.new_session()?;

        // Feed tokens[0..N-1] in chunks and score next-token targets tokens[1..N].
        let input_len = token_ids.len() - 1;
        let mut total_nll = 0.0f64;
        let mut scored = 0usize;
        let mut cursor = 0usize;
        while cursor < input_len {
            let end = (cursor + step).min(input_len);
            let logits = self.forward_chunk(
                &mut session,
                &token_ids[cursor..end],
                None,
                LogitMode::AllTokens,
                None,
            )?;
            for (local_row, pos) in (cursor..end).enumerate() {
                let target = token_ids[pos + 1] as usize;
                let row = &logits[local_row * vocab..(local_row + 1) * vocab];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_l).exp()).sum();
                let log_prob = f64::from(row[target]) - (max_l + sum_exp.ln());
                total_nll += -log_prob;
                scored += 1;
            }
            cursor = end;
        }
        let mean_nll = total_nll / (scored as f64);
        Ok(PerplexityReport {
            total_nll,
            token_count: scored,
            mean_nll,
            perplexity: mean_nll.exp(),
        })
    }

    /// Convenience alias returning perplexity directly.
    pub fn eval_ppl(
        &self,
        token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<PerplexityReport, MuseGlimmerModelError> {
        self.eval_nll(token_ids, chunk_size)
    }

    // -----------------------------------------------------------------------
    // Internal encoder steps
    // -----------------------------------------------------------------------

    fn mlp_input_mode(
        &self,
        layer: &DecoderLayerGpuWeights,
        rows: usize,
        force_f32: bool,
    ) -> MlpInputMode {
        if !force_f32
            && rows >= 2
            && layer.mlp.mxu.is_some()
            && self.options.activation_format != ActivationFormat::Fp32
        {
            match self.options.activation_format {
                ActivationFormat::Bf16 => MlpInputMode::MxuF16G64,
                ActivationFormat::Auto | ActivationFormat::Int8 => MlpInputMode::MxuI8G64,
                ActivationFormat::Fp32 => MlpInputMode::F32,
            }
        } else if !force_f32
            && rows >= 2
            && layer
                .mlp
                .row_major
                .as_ref()
                .is_some_and(|rm| rm.gate_proj.is_ggml() && rm.up_proj.is_ggml())
        {
            MlpInputMode::RawF16
        } else {
            MlpInputMode::F32
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_maybe_f16(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        out_features: usize,
        in_features: usize,
        weight: &GpuLinearWeight,
        input_is_f16: bool,
        f32_input: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        if let Some(gw) = weight.as_ggml_weight() {
            let shape = GgmlLinearShape::new(gw.format, rows, out_features, in_features)?;
            if input_is_f16 {
                encode_ggml_linear_f16(
                    enc,
                    shape,
                    &self.scratch.linear_act,
                    gw,
                    out,
                    self.scratch.ggml_w_tiled.as_ref(),
                )?;
            } else {
                encode_ggml_linear(
                    enc,
                    shape,
                    f32_input,
                    gw,
                    out,
                    self.scratch.ggml_linear_scratch(),
                )?;
            }
            return Ok(());
        }
        let params = LinearParams::f32_out(rows, out_features, in_features);
        if input_is_f16 {
            let padded_rows = raw_f16_padded_rows(rows);
            let act = RawF16Act::new(
                self.scratch.linear_act.clone(),
                rows,
                padded_rows,
                in_features,
            )?;
            let ls = self.scratch.linear_scratch().with_activation(None);
            encode_linear_typed(
                enc,
                params,
                LinearInput::RawF16(act),
                weight.as_linear_weight(),
                out,
                ls,
            )?;
            Ok(())
        } else {
            encode_linear(
                enc,
                params,
                f32_input,
                weight.as_linear_weight(),
                out,
                self.scratch.linear_scratch(),
            )?;
            Ok(())
        }
    }

    fn encode_qkvg_proj(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        rows: usize,
        input_is_f16: bool,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        match &layer.qkvg {
            AttnQkvgWeights::Fused(w) => self.encode_linear_maybe_f16(
                enc,
                rows,
                qkvg_dim,
                tc.hidden_size,
                w,
                input_is_f16,
                &self.scratch.normed,
                &self.scratch.qkvg_out,
            ),
            AttnQkvgWeights::Separate(sep) => {
                self.encode_linear_maybe_f16(
                    enc,
                    rows,
                    q_dim,
                    tc.hidden_size,
                    &sep.q_proj,
                    input_is_f16,
                    &self.scratch.normed,
                    &self.scratch.q_contig,
                )?;
                self.encode_linear_maybe_f16(
                    enc,
                    rows,
                    kv_dim,
                    tc.hidden_size,
                    &sep.k_proj,
                    input_is_f16,
                    &self.scratch.normed,
                    &self.scratch.k_fallback,
                )?;
                self.encode_linear_maybe_f16(
                    enc,
                    rows,
                    kv_dim,
                    tc.hidden_size,
                    &sep.v_proj,
                    input_is_f16,
                    &self.scratch.normed,
                    &self.scratch.v_fallback,
                )?;
                self.encode_linear_maybe_f16(
                    enc,
                    rows,
                    q_dim,
                    tc.hidden_size,
                    &sep.gate_proj,
                    input_is_f16,
                    &self.scratch.normed,
                    &self.scratch.gate_fallback,
                )
            }
        }
    }

    fn encode_post_attn_o_proj_and_norm(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        rows: usize,
        o_input_is_f16: bool,
        force_f32_mlp: bool,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        // `o_proj` -> disjoint `sub_out` (`F32` output, NEVER fused residual add before `eps = 1e-8` sandwich post-norm!).
        self.encode_linear_maybe_f16(
            enc,
            rows,
            tc.hidden_size,
            tc.q_dim(),
            &layer.o_proj,
            o_input_is_f16,
            &self.scratch.attn_out,
            &self.scratch.sub_out,
        )?;
        match self.mlp_input_mode(layer, rows, force_f32_mlp) {
            MlpInputMode::MxuI8G64 => encode_rmsnorm_post_add_prenorm_to_i8_g64(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_attention_layernorm,
                &layer.pre_feedforward_layernorm,
                &self.scratch.linear_w4a8_codes,
                &self.scratch.linear_mxu_or_w4a8_scales,
                None,
                tc.hidden_size,
                rows,
                tc.post_norm_eps,
                tc.rms_norm_eps,
            ),
            MlpInputMode::MxuF16G64 => encode_rmsnorm_post_add_prenorm_to_f16_g64(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_attention_layernorm,
                &layer.pre_feedforward_layernorm,
                &self.scratch.linear_act,
                &self.scratch.linear_mxu_or_w4a8_scales,
                None,
                tc.hidden_size,
                rows,
                tc.post_norm_eps,
                tc.rms_norm_eps,
            ),
            MlpInputMode::RawF16 => encode_rmsnorm_post_add_prenorm_to_f16_f32(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_attention_layernorm,
                &layer.pre_feedforward_layernorm,
                &self.scratch.linear_act,
                tc.hidden_size,
                rows,
                raw_f16_padded_rows(rows),
                tc.post_norm_eps,
                tc.rms_norm_eps,
            ),
            MlpInputMode::F32 => encode_rmsnorm_post_add_prenorm_f32(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_attention_layernorm,
                &layer.pre_feedforward_layernorm,
                &self.scratch.normed,
                tc.hidden_size,
                rows,
                tc.post_norm_eps,
                tc.rms_norm_eps,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_pure_gpu<F>(
        &self,
        session: &MuseGlimmerSession,
        start_pos: usize,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
        with_logits: &F,
    ) -> Result<usize, MuseGlimmerModelError>
    where
        F: Fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let rows = token_ids.len();
        let tc = &self.config.text_config;
        let tok_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.scratch.tokens.clone().write_range(0, &tok_bytes)?;

        // If vision embeddings are provided, gather raw text embeddings first, scatter vision rows,
        // then apply the single weightless FP32 token RMSNorm ONCE over all rows before Layer 0!
        let enc = if let Some(vis) = vision {
            let prep = self.device.encode()?;
            encode_embed_gather(
                &prep,
                rows,
                tc.vocab_size,
                tc.hidden_size,
                self.embed_tokens.as_embed_weight(),
                &self.scratch.tokens,
                &self.scratch.residual_x,
            )?;
            prep.finish()?;

            // Overwrite only the injected vision row slices directly in unified memory
            // without reading the entire `rows * hidden_size` buffer back to the host.
            let row_bytes = tc.hidden_size * size_of::<f32>();
            let mut residual_x = self.scratch.residual_x.clone();
            let mut idx = 0usize;
            while idx < vis.token_positions.len() {
                let start_row = vis.token_positions[idx];
                let mut end_idx = idx + 1;
                while end_idx < vis.token_positions.len()
                    && vis.token_positions[end_idx] == start_row + (end_idx - idx)
                {
                    end_idx += 1;
                }
                let src = &vis.embeddings[idx * tc.hidden_size..end_idx * tc.hidden_size];
                residual_x.write_range(start_row * row_bytes, &f32_slice_to_bytes(src))?;
                idx = end_idx;
            }

            let enc = self.device.encode()?;
            // Single weightless FP32 token RMSNorm over BOTH text and injected vision rows!
            encode_rmsnorm_unit_f32(
                &enc,
                &self.scratch.residual_x,
                &self.scratch.residual_x,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
                1.0,
            )?;
            if self.layers[0].qkvg.accepts_raw_f16(&enc, rows) {
                encode_rmsnorm_to_f16(
                    &enc,
                    &self.scratch.residual_x,
                    &self.layers[0].input_layernorm,
                    &self.scratch.linear_act,
                    tc.hidden_size,
                    rows,
                    raw_f16_padded_rows(rows),
                    tc.rms_norm_eps,
                )?;
            } else {
                encode_rmsnorm(
                    &enc,
                    &self.scratch.residual_x,
                    &self.layers[0].input_layernorm,
                    &self.scratch.normed,
                    tc.hidden_size,
                    rows,
                    tc.rms_norm_eps,
                )?;
            }
            enc
        } else {
            let enc = self.device.encode()?;
            self.encode_input_embed_and_norm(&enc, rows, false)?;
            enc
        };

        for (i, layer) in self.layers.iter().enumerate() {
            let input_is_f16 = layer.qkvg.accepts_raw_f16(&enc, rows);
            self.encode_layer_attn(&enc, layer, session, start_pos, rows, input_is_f16, false)?;
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)?;
        }

        let (out_rows, logits_out) = self.encode_final_logits(&enc, rows, logit_mode)?;
        if let Some(logits_out) = logits_out.as_ref() {
            with_logits(&enc, logits_out)?;
        }
        enc.finish()?;
        Ok(out_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_with_ane<F>(
        &self,
        lane: &SharedExecutor,
        session: &MuseGlimmerSession,
        start_pos: usize,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
        with_logits: &F,
    ) -> Result<usize, AneFfnError>
    where
        F: Fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let rows = token_ids.len();
        let tc = &self.config.text_config;
        let tok_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.scratch
            .tokens
            .clone()
            .write_range(0, &tok_bytes)
            .map_err(|e| AneFfnError::new(e.to_string()))?;

        lane.begin_block()?;

        let enc = if let Some(vis) = vision {
            let prep = self
                .device
                .encode()
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            encode_embed_gather(
                &prep,
                rows,
                tc.vocab_size,
                tc.hidden_size,
                self.embed_tokens.as_embed_weight(),
                &self.scratch.tokens,
                &self.scratch.residual_x,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;
            prep.finish().map_err(|e| AneFfnError::new(e.to_string()))?;

            // Overwrite only the injected vision row slices directly in unified memory
            // without reading the entire `rows * hidden_size` buffer back to the host.
            let row_bytes = tc.hidden_size * size_of::<f32>();
            let mut residual_x = self.scratch.residual_x.clone();
            let mut idx = 0usize;
            while idx < vis.token_positions.len() {
                let start_row = vis.token_positions[idx];
                let mut end_idx = idx + 1;
                while end_idx < vis.token_positions.len()
                    && vis.token_positions[end_idx] == start_row + (end_idx - idx)
                {
                    end_idx += 1;
                }
                let src = &vis.embeddings[idx * tc.hidden_size..end_idx * tc.hidden_size];
                residual_x
                    .write_range(start_row * row_bytes, &f32_slice_to_bytes(src))
                    .map_err(|e| AneFfnError::new(e.to_string()))?;
                idx = end_idx;
            }

            let enc = self
                .device
                .encode()
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            encode_rmsnorm_unit_f32(
                &enc,
                &self.scratch.residual_x,
                &self.scratch.residual_x,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
                1.0,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;
            encode_rmsnorm(
                &enc,
                &self.scratch.residual_x,
                &self.layers[0].input_layernorm,
                &self.scratch.normed,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;
            enc
        } else {
            let enc = self
                .device
                .encode()
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            self.encode_input_embed_and_norm(&enc, rows, true)
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            enc
        };

        let gpu_channels = lane.gpu_channels();
        let linear_scratch = self.scratch.linear_scratch();
        let mut cur_input_is_f16 = false;

        for (i, layer) in self.layers.iter().enumerate() {
            let ane_layer = lane.supports_layer(i)
                && layer
                    .mlp
                    .row_major
                    .as_ref()
                    .and_then(|rm| rm.down_proj.as_ane_q4_triple())
                    .is_some();

            self.encode_layer_attn(
                &enc,
                layer,
                session,
                start_pos,
                rows,
                cur_input_is_f16,
                ane_layer,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;

            if ane_layer {
                let rm = layer
                    .mlp
                    .row_major
                    .as_ref()
                    .expect("ane_layer implies row_major");
                let down_q4 = rm
                    .down_proj
                    .as_ane_q4_triple()
                    .expect("ane_layer implies q4 down");
                lane.encode_input(&enc, i, &self.scratch.normed, rows)?;
                if gpu_channels > 0 {
                    let gate_params = LinearParams::f32_out(rows, gpu_channels, tc.hidden_size);
                    encode_linear(
                        &enc,
                        gate_params,
                        &self.scratch.normed,
                        rm.gate_proj.as_linear_weight(),
                        &self.scratch.mlp_gate,
                        linear_scratch,
                    )
                    .map_err(|e| AneFfnError::new(e.to_string()))?;
                    encode_linear(
                        &enc,
                        gate_params,
                        &self.scratch.normed,
                        rm.up_proj.as_linear_weight(),
                        &self.scratch.mlp_up,
                        linear_scratch,
                    )
                    .map_err(|e| AneFfnError::new(e.to_string()))?;
                    encode_swiglu(
                        &enc,
                        &self.scratch.mlp_gate,
                        &self.scratch.mlp_up,
                        &self.scratch.mlp_gate,
                        rows,
                        gpu_channels,
                    )
                    .map_err(|e| AneFfnError::new(e.to_string()))?;
                    encode_down_gpu(
                        &enc,
                        &self.scratch.mlp_gate,
                        &down_q4.packed,
                        &down_q4.scales,
                        &down_q4.biases,
                        &self.scratch.sub_out,
                        &DownParams {
                            tokens: rows as u32,
                            rows_out: tc.hidden_size as u32,
                            cols: gpu_channels as u32,
                            col_offset: 0,
                            words_per_row: (down_q4.input / 8) as u32,
                            groups_per_row: (down_q4.input / 64) as u32,
                            x_stride: gpu_channels as u32,
                            out_stride: tc.hidden_size as u32,
                        },
                    )
                    .map_err(|e| AneFfnError::new(e.to_string()))?;
                } else {
                    // Zero `sub_out` so `encode_join` accumulates into a clean disjoint FFN buffer.
                    let zeros = vec![0u8; rows * tc.hidden_size * size_of::<f32>()];
                    self.scratch
                        .sub_out
                        .clone()
                        .write_range(0, &zeros)
                        .map_err(|e| AneFfnError::new(e.to_string()))?;
                }
                lane.encode_stage(&enc, i + 1)?;
                let epilogue = if let Some(next_layer) = self.layers.get(i + 1) {
                    AneFfnEpilogue::PostNormResidualAddPrenorm {
                        ffn_out: &self.scratch.sub_out,
                        post_ffn_weight: &layer.post_feedforward_layernorm,
                        post_ffn_eps: tc.post_norm_eps,
                        next_input_weight: &next_layer.input_layernorm,
                        next_input_eps: tc.rms_norm_eps,
                        next_norm_out: &self.scratch.normed,
                    }
                } else {
                    AneFfnEpilogue::PostNormResidualAdd {
                        ffn_out: &self.scratch.sub_out,
                        post_ffn_weight: &layer.post_feedforward_layernorm,
                        post_ffn_eps: tc.post_norm_eps,
                    }
                };
                encode_ane_ffn_join_epilogue(
                    lane.as_ref(),
                    &enc,
                    &self.scratch.residual_x,
                    tc.hidden_size,
                    rows,
                    epilogue,
                )?;
                self.encode_capture_if_requested(&enc, i, rows, capture)
                    .map_err(|e| AneFfnError::new(e.to_string()))?;
                cur_input_is_f16 = false;
                continue;
            }
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            cur_input_is_f16 = self
                .layers
                .get(i + 1)
                .is_some_and(|next| next.qkvg.accepts_raw_f16(&enc, rows));
        }

        let (out_rows, logits_out) = self
            .encode_final_logits(&enc, rows, logit_mode)
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        if let Some(logits_out) = logits_out.as_ref() {
            with_logits(&enc, logits_out).map_err(|e| AneFfnError::new(e.to_string()))?;
        }
        let deferred = enc
            .finish_deferred()
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        lane.enqueue()?;
        deferred
            .wait()
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        lane.finish()?;
        Ok(out_rows)
    }

    fn encode_input_embed_and_norm(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        force_f32_norm: bool,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        encode_embed_gather(
            enc,
            rows,
            tc.vocab_size,
            tc.hidden_size,
            self.embed_tokens.as_embed_weight(),
            &self.scratch.tokens,
            &self.scratch.residual_x,
        )?;
        // Weightless FP32 input token RMSNorm before Layer 0 (`eps = 1e-5`, `scale = 1.0`).
        encode_rmsnorm_unit_f32(
            enc,
            &self.scratch.residual_x,
            &self.scratch.residual_x,
            tc.hidden_size,
            rows,
            tc.rms_norm_eps,
            1.0,
        )?;
        // Layer 0 input_layernorm (`eps = 1e-5`), directly writing tile-padded F16 when QKVG accepts RawF16.
        if !force_f32_norm && self.layers[0].qkvg.accepts_raw_f16(enc, rows) {
            encode_rmsnorm_to_f16(
                enc,
                &self.scratch.residual_x,
                &self.layers[0].input_layernorm,
                &self.scratch.linear_act,
                tc.hidden_size,
                rows,
                raw_f16_padded_rows(rows),
                tc.rms_norm_eps,
            )
        } else {
            encode_rmsnorm(
                enc,
                &self.scratch.residual_x,
                &self.layers[0].input_layernorm,
                &self.scratch.normed,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
            )
        }
    }

    /// Encode causal global paged attention for a single sequence slice into `out`.
    #[allow(clippy::too_many_arguments)]
    fn encode_global_attn_causal_single(
        &self,
        enc: &Encoder<'_>,
        global_ord: usize,
        session: &MuseGlimmerSession,
        start_pos: usize,
        rows: usize,
        q_buf: &Buffer,
        out_buf: &Buffer,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let layout = self.kv_pool.layout();
        let shape = AttentionShape {
            tokens: rows,
            qheads: tc.num_attention_heads,
            head_dim: tc.head_dim,
            kv_heads: tc.num_key_value_heads,
            offset: start_pos,
            capacity: session.max_context,
            scale: tc.attn_scale(),
        };
        let kv_len = start_pos + rows;
        if let Some(tables) = &self.hq_tables {
            let stride = tc.q_dim();
            metal::hq_kv::encode_hq_rot_q_f32(
                enc,
                tables,
                global_ord,
                rows,
                tc.num_attention_heads,
                q_buf,
                0,
                stride,
                q_buf,
                0,
                stride,
            )?;
            let use_hq_tensor = self.options.activation_format != ActivationFormat::Fp32
                && enc.supports_hq_kv_tensor();
            if use_hq_tensor {
                if rows >= 2 {
                    let base_tgs = metal::nn::hq_kv_tensor_prefill_base_tgs(
                        rows,
                        tc.num_attention_heads,
                        tc.num_key_value_heads,
                        tc.head_dim,
                    );
                    let (ns, sk) = metal::nn::hq_kv_tensor_split_plan(base_tgs, kv_len);
                    if ns == 1 {
                        metal::nn::encode_attn_prefill_tensor_paged_split_hqk4v3(
                            enc,
                            layout,
                            tables,
                            global_ord,
                            rows,
                            tc.num_attention_heads,
                            stride,
                            stride,
                            start_pos,
                            1,
                            sk,
                            tc.attn_scale(),
                            q_buf,
                            0,
                            self.kv_pool.buffer(),
                            &session.page_table_buf,
                            out_buf,
                            0,
                            None,
                        )?;
                    } else {
                        let (pb, sb) = metal::nn::hq_kv_tensor_split_scratch_bytes(
                            rows,
                            tc.num_attention_heads,
                            tc.head_dim,
                            ns,
                        )?;
                        let (partial, stats) =
                            self.scratch.ensure_split_attn(&self.device, pb, sb)?;
                        metal::nn::encode_attn_prefill_tensor_paged_split_hqk4v3(
                            enc,
                            layout,
                            tables,
                            global_ord,
                            rows,
                            tc.num_attention_heads,
                            stride,
                            stride,
                            start_pos,
                            ns,
                            sk,
                            tc.attn_scale(),
                            q_buf,
                            0,
                            self.kv_pool.buffer(),
                            &session.page_table_buf,
                            &partial,
                            0,
                            Some(&stats),
                        )?;
                        metal::nn::encode_attn_hqk4v3_tensor_split_combine_f32(
                            enc,
                            tc.num_attention_heads,
                            rows,
                            tc.head_dim,
                            ns,
                            stride,
                            &partial,
                            &stats,
                            out_buf,
                            0,
                        )?;
                    }
                } else {
                    let base_tgs = metal::nn::hq_kv_tensor_decode_base_tgs(
                        rows,
                        tc.num_attention_heads,
                        tc.num_key_value_heads,
                        tc.head_dim,
                    );
                    let (ns, sk) = metal::nn::hq_kv_tensor_split_plan(base_tgs, kv_len);
                    if ns == 1 {
                        metal::nn::encode_attn_decode_tensor_paged_split_hqk4v3(
                            enc,
                            layout,
                            tables,
                            global_ord,
                            rows,
                            tc.num_attention_heads,
                            stride,
                            stride,
                            start_pos,
                            1,
                            sk,
                            tc.attn_scale(),
                            q_buf,
                            0,
                            self.kv_pool.buffer(),
                            &session.page_table_buf,
                            out_buf,
                            0,
                            None,
                        )?;
                    } else {
                        let (pb, sb) = metal::nn::hq_kv_tensor_split_scratch_bytes(
                            rows,
                            tc.num_attention_heads,
                            tc.head_dim,
                            ns,
                        )?;
                        let (partial, stats) =
                            self.scratch.ensure_split_attn(&self.device, pb, sb)?;
                        metal::nn::encode_attn_decode_tensor_paged_split_hqk4v3(
                            enc,
                            layout,
                            tables,
                            global_ord,
                            rows,
                            tc.num_attention_heads,
                            stride,
                            stride,
                            start_pos,
                            ns,
                            sk,
                            tc.attn_scale(),
                            q_buf,
                            0,
                            self.kv_pool.buffer(),
                            &session.page_table_buf,
                            &partial,
                            0,
                            Some(&stats),
                        )?;
                        metal::nn::encode_attn_hqk4v3_tensor_split_combine_f32(
                            enc,
                            tc.num_attention_heads,
                            rows,
                            tc.head_dim,
                            ns,
                            stride,
                            &partial,
                            &stats,
                            out_buf,
                            0,
                        )?;
                    }
                }
            } else if rows == 1 && kv_len >= 512 {
                let splits = (kv_len / 256).clamp(2, 32);
                let chunk = kv_len.div_ceil(splits);
                let split_shape = AttentionSplitShape {
                    tokens: 1,
                    qheads: tc.num_attention_heads,
                    head_dim: tc.head_dim,
                    kv_heads: tc.num_key_value_heads,
                    offset: start_pos,
                    capacity: session.max_context,
                    scale: tc.attn_scale(),
                    splits,
                    chunk,
                };
                let (partial, meta) = self.scratch.ensure_split_attn(
                    &self.device,
                    splits * stride * size_of::<f32>(),
                    splits * tc.num_attention_heads * 2 * size_of::<f32>(),
                )?;
                metal::hq_kv::encode_attention_split_online_paged_hqk4v3(
                    enc,
                    layout,
                    tables,
                    global_ord,
                    1,
                    tc.num_attention_heads,
                    start_pos,
                    splits,
                    tc.attn_scale(),
                    q_buf,
                    0,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    &partial,
                    &meta,
                )?;
                encode_attention_combine(enc, split_shape, &partial, &meta, out_buf)?;
            } else {
                metal::hq_kv::encode_attention_paged_hqk4v3(
                    enc,
                    layout,
                    tables,
                    global_ord,
                    rows,
                    tc.num_attention_heads,
                    start_pos,
                    tc.attn_scale(),
                    q_buf,
                    0,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    out_buf,
                    0,
                )?;
            }
            return metal::hq_kv::encode_hq_inv_rot_out_f32(
                enc,
                tables,
                global_ord,
                rows,
                tc.num_attention_heads,
                out_buf,
                0,
                stride,
                out_buf,
                0,
                stride,
            );
        }
        let use_tensor =
            self.options.activation_format != ActivationFormat::Fp32 && enc.supports_w4a8_mxu();
        if rows == 1 {
            if use_tensor && uses_attention_decode_tensor_paged_split(layout, shape) {
                let plan = tensor_split_decode_attn_plan(layout, shape)?;
                let (partial, meta) = self.scratch.ensure_split_attn(
                    &self.device,
                    plan.partial_bytes,
                    plan.meta_bytes,
                )?;
                return encode_attention_decode_tensor_paged_split(
                    enc,
                    layout,
                    global_ord,
                    shape,
                    q_buf,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    &partial,
                    &meta,
                    out_buf,
                );
            }
            if kv_len >= 512 && tc.head_dim.is_multiple_of(128) {
                let splits = (kv_len / 256).clamp(2, 32);
                let chunk = kv_len.div_ceil(splits);
                let split_shape = AttentionSplitShape {
                    tokens: 1,
                    qheads: tc.num_attention_heads,
                    head_dim: tc.head_dim,
                    kv_heads: tc.num_key_value_heads,
                    offset: start_pos,
                    capacity: session.max_context,
                    scale: tc.attn_scale(),
                    splits,
                    chunk,
                };
                let (partial, meta) = self.scratch.ensure_split_attn(
                    &self.device,
                    splits * tc.q_dim() * size_of::<f32>(),
                    splits * tc.num_attention_heads * 2 * size_of::<f32>(),
                )?;
                encode_attention_split_online_paged(
                    enc,
                    layout,
                    global_ord,
                    split_shape,
                    q_buf,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    &partial,
                    &meta,
                )?;
                return encode_attention_combine(enc, split_shape, &partial, &meta, out_buf);
            }
            return encode_attention_paged(
                enc,
                layout,
                global_ord,
                shape,
                q_buf,
                self.kv_pool.buffer(),
                &session.page_table_buf,
                out_buf,
            );
        }

        // rows >= 2 causal prefill.
        if use_tensor && uses_attention_prefill_tensor_paged_split(layout, shape) {
            let plan = tensor_split_attn_plan(layout, shape)?;
            let (partial, meta) = self.scratch.ensure_split_attn(
                &self.device,
                plan.partial_bytes,
                plan.meta_bytes,
            )?;
            return encode_attention_prefill_tensor_paged_split(
                enc,
                layout,
                global_ord,
                shape,
                q_buf,
                self.kv_pool.buffer(),
                &session.page_table_buf,
                &partial,
                &meta,
                out_buf,
            );
        }
        if use_tensor && supports_attention_prefill_tensor_paged(layout, shape) {
            return encode_attention_prefill_tensor_paged(
                enc,
                layout,
                global_ord,
                shape,
                q_buf,
                self.kv_pool.buffer(),
                &session.page_table_buf,
                out_buf,
            );
        }
        encode_attention_paged(
            enc,
            layout,
            global_ord,
            shape,
            q_buf,
            self.kv_pool.buffer(),
            &session.page_table_buf,
            out_buf,
        )
    }

    /// Encode arbitrary tree-masked (`anc_masks`) global paged attention for one
    /// sequence slice (Invariant A: Apple10 Metal 4 Split-KV tree -> Metal 3 multirow tree -> paged tree).
    #[allow(clippy::too_many_arguments)]
    fn encode_global_attn_tree_single(
        &self,
        enc: &Encoder<'_>,
        global_ord: usize,
        session: &MuseGlimmerSession,
        start_pos: usize,
        rows: usize,
        anc_masks: &[u32],
        q_buf: &Buffer,
        out_buf: &Buffer,
    ) -> Result<(), GpuError> {
        if rows == 1 {
            return self.encode_global_attn_causal_single(
                enc, global_ord, session, start_pos, 1, q_buf, out_buf,
            );
        }
        let tc = &self.config.text_config;
        let layout = self.kv_pool.layout();
        let shape = AttentionShape {
            tokens: rows,
            qheads: tc.num_attention_heads,
            head_dim: tc.head_dim,
            kv_heads: tc.num_key_value_heads,
            offset: start_pos,
            capacity: session.max_context,
            scale: tc.attn_scale(),
        };
        if let Some(tables) = &self.hq_tables {
            let stride = tc.q_dim();
            let kv_len = start_pos + rows;
            metal::hq_kv::encode_hq_rot_q_f32(
                enc,
                tables,
                global_ord,
                rows,
                tc.num_attention_heads,
                q_buf,
                0,
                stride,
                q_buf,
                0,
                stride,
            )?;
            if self.options.activation_format != ActivationFormat::Fp32
                && enc.supports_hq_kv_tensor()
            {
                let base_tgs = metal::nn::hq_kv_tensor_prefill_base_tgs(
                    rows,
                    tc.num_attention_heads,
                    tc.num_key_value_heads,
                    tc.head_dim,
                );
                let (ns, sk) = metal::nn::hq_kv_tensor_split_plan(base_tgs, kv_len);
                if ns == 1 {
                    metal::nn::encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                        enc,
                        layout,
                        tables,
                        global_ord,
                        tc.num_attention_heads,
                        stride,
                        stride,
                        start_pos,
                        1,
                        sk,
                        tc.attn_scale(),
                        anc_masks,
                        q_buf,
                        0,
                        self.kv_pool.buffer(),
                        &session.page_table_buf,
                        out_buf,
                        0,
                        None,
                    )?;
                } else {
                    let (pb, sb) = metal::nn::hq_kv_tensor_split_scratch_bytes(
                        rows,
                        tc.num_attention_heads,
                        tc.head_dim,
                        ns,
                    )?;
                    let (partial, stats) = self.scratch.ensure_split_attn(&self.device, pb, sb)?;
                    metal::nn::encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                        enc,
                        layout,
                        tables,
                        global_ord,
                        tc.num_attention_heads,
                        stride,
                        stride,
                        start_pos,
                        ns,
                        sk,
                        tc.attn_scale(),
                        anc_masks,
                        q_buf,
                        0,
                        self.kv_pool.buffer(),
                        &session.page_table_buf,
                        &partial,
                        0,
                        Some(&stats),
                    )?;
                    metal::nn::encode_attn_hqk4v3_tensor_split_combine_f32(
                        enc,
                        tc.num_attention_heads,
                        rows,
                        tc.head_dim,
                        ns,
                        stride,
                        &partial,
                        &stats,
                        out_buf,
                        0,
                    )?;
                }
            } else {
                metal::hq_kv::encode_attention_paged_tree_hqk4v3(
                    enc,
                    layout,
                    tables,
                    global_ord,
                    tc.num_attention_heads,
                    start_pos,
                    tc.attn_scale(),
                    anc_masks,
                    q_buf,
                    0,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    out_buf,
                    0,
                )?;
            }
            return metal::hq_kv::encode_hq_inv_rot_out_f32(
                enc,
                tables,
                global_ord,
                rows,
                tc.num_attention_heads,
                out_buf,
                0,
                stride,
                out_buf,
                0,
                stride,
            );
        }
        if self.options.activation_format != ActivationFormat::Fp32
            && enc.supports_w4a8_mxu()
            && uses_attention_prefill_tensor_paged_split_tree(layout, shape)
        {
            let plan = tensor_split_attn_plan(layout, shape)?;
            let (partial, meta) = self.scratch.ensure_split_attn(
                &self.device,
                plan.partial_bytes,
                plan.meta_bytes,
            )?;
            return encode_attention_prefill_tensor_paged_split_tree(
                enc,
                layout,
                global_ord,
                shape,
                anc_masks,
                q_buf,
                self.kv_pool.buffer(),
                &session.page_table_buf,
                &partial,
                &meta,
                out_buf,
            );
        }
        // Metal 3 / short-KV / Fp32 tree fallback: prefer `attention_multirow_paged_tree`
        // when shape satisfies multirow plan constraints, else `attention_paged_tree`.
        if let Ok(plan) = multirow_attn_plan(shape, 512) {
            let need_p = if plan.splits > 1 {
                plan.partial_floats() * size_of::<f32>()
            } else {
                64
            };
            let need_m = if plan.splits > 1 {
                plan.meta_floats() * size_of::<f32>()
            } else {
                64
            };
            let (partial, meta) = self
                .scratch
                .ensure_split_attn(&self.device, need_p, need_m)?;
            return encode_attention_multirow_paged_tree(
                enc,
                layout,
                global_ord,
                shape,
                anc_masks,
                q_buf,
                self.kv_pool.buffer(),
                &session.page_table_buf,
                &partial,
                &meta,
                out_buf,
            );
        }
        encode_attention_paged_tree(
            enc,
            layout,
            global_ord,
            shape,
            anc_masks,
            q_buf,
            self.kv_pool.buffer(),
            &session.page_table_buf,
            out_buf,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_attn(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        session: &MuseGlimmerSession,
        start_pos: usize,
        rows: usize,
        input_is_f16: bool,
        force_f32_mlp: bool,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let fused = matches!(layer.qkvg, AttnQkvgWeights::Fused(_));
        self.encode_qkvg_proj(enc, layer, rows, input_is_f16)?;

        let rotary_dim = match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => tc.head_dim,
            MuseGlimmerLayerType::FullAttention => 0,
        };
        let o_f16 = weight_accepts_raw_f16(enc, &layer.o_proj, rows);
        let o_padded_rows = raw_f16_padded_rows(rows);

        let mut o_input_is_f16 = false;
        match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => {
                let (q_buf, k_buf, v_buf, gate_buf, q_stride, kv_stride, gate_stride, gate_col_off) =
                    if fused {
                        let k_off = q_dim * size_of::<f32>();
                        let v_off = (q_dim + kv_dim) * size_of::<f32>();
                        let g_off = (q_dim + 2 * kv_dim) * size_of::<f32>();
                        let total = self.scratch.qkvg_out.len();
                        (
                            self.scratch.qkvg_out.clone(),
                            self.device.buffer_view(
                                &self.scratch.qkvg_out,
                                k_off,
                                total - k_off,
                            )?,
                            self.device.buffer_view(
                                &self.scratch.qkvg_out,
                                v_off,
                                total - v_off,
                            )?,
                            self.device.buffer_view(
                                &self.scratch.qkvg_out,
                                g_off,
                                total - g_off,
                            )?,
                            qkvg_dim,
                            qkvg_dim,
                            qkvg_dim,
                            q_dim + 2 * kv_dim,
                        )
                    } else {
                        (
                            self.scratch.q_contig.clone(),
                            self.scratch.k_fallback.clone(),
                            self.scratch.v_fallback.clone(),
                            self.scratch.gate_fallback.clone(),
                            q_dim,
                            kv_dim,
                            q_dim,
                            0usize,
                        )
                    };

                let local_ord = layer
                    .local_ordinal
                    .expect("sliding layer has local ordinal");
                let ring = &session.swa_rings[local_ord];
                if self.use_gguf_norm_rope {
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &q_buf,
                        None,
                        tc.num_attention_heads,
                        tc.head_dim,
                        0,
                        rows,
                        q_stride,
                        start_pos,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_rope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: rows,
                            num_heads: tc.num_attention_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: start_pos,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: q_stride,
                        },
                        &q_buf,
                        &q_buf,
                    )?;
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &k_buf,
                        None,
                        tc.num_key_value_heads,
                        tc.head_dim,
                        0,
                        rows,
                        kv_stride,
                        start_pos,
                        tc.rms_norm_eps,
                        1.0,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_rope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: rows,
                            num_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: start_pos,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: kv_stride,
                        },
                        &k_buf,
                        &k_buf,
                    )?;
                    debug_assert_eq!(
                        kv_stride, kv_dim,
                        "GGUF SWA ring update expects contiguous K/V projections"
                    );
                    match session.swa_dtype {
                        SwaRingDtype::F32 => encode_swa_ring_update(
                            enc,
                            &k_buf,
                            &v_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            rows,
                            kv_dim,
                            session.swa_ring_capacity,
                            start_pos,
                        )?,
                        SwaRingDtype::Bf16 => encode_swa_ring_update_bf16(
                            enc,
                            &k_buf,
                            &v_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            rows,
                            kv_dim,
                            session.swa_ring_capacity,
                            start_pos,
                        )?,
                    }
                } else {
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &q_buf,
                        None,
                        tc.num_attention_heads,
                        tc.head_dim,
                        rotary_dim,
                        rows,
                        q_stride,
                        start_pos,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        layer.rope_theta,
                        self.options.round_qk_bf16,
                    )?;
                    encode_kv_rmsnorm_unit_scale_rope_ring(
                        enc,
                        &k_buf,
                        &v_buf,
                        &ring.k_ring,
                        &ring.v_ring,
                        None,
                        SwaRingKvPrepArgs {
                            dtype: session.swa_dtype,
                            num_kv_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            tokens: rows,
                            k_src_row_stride: kv_stride,
                            v_src_row_stride: kv_stride,
                            start_pos,
                            ring_capacity: session.swa_ring_capacity,
                            eps: tc.rms_norm_eps,
                            k_scale: 1.0,
                            rope_theta: layer.rope_theta,
                            round_bf16: self.options.round_qk_bf16,
                        },
                    )?;
                }
                let attn_args = SwaRingAttnArgs {
                    dtype: session.swa_dtype,
                    num_q_heads: tc.num_attention_heads,
                    num_kv_heads: tc.num_key_value_heads,
                    head_dim: tc.head_dim,
                    tokens: rows,
                    start_pos,
                    window_size: tc.sliding_window,
                    ring_capacity: session.swa_ring_capacity,
                    q_row_stride: q_stride,
                    gate_row_stride: gate_stride,
                    out_row_stride: q_dim,
                    scale: tc.attn_scale(),
                };
                if rows > 1
                    && tc.head_dim == 128
                    && session.swa_dtype == SwaRingDtype::Bf16
                    && enc.supports_swa_attn_tensor()
                {
                    if let Some(splits) = swa_ring_tensor_causal_split_plan(
                        tc.num_attention_heads,
                        tc.num_key_value_heads,
                        rows,
                        start_pos,
                        tc.sliding_window,
                        SWA_RING_MAX_SPLITS,
                    ) {
                        let (partial, meta) = self.scratch.ensure_split_attn(
                            &self.device,
                            splits * rows * q_dim * size_of::<f32>(),
                            splits * rows * tc.num_attention_heads * 2 * size_of::<f32>(),
                        )?;
                        let direct_f16 = o_f16 && o_padded_rows == rows;
                        if direct_f16 {
                            encode_swa_ring_attn_split_tensor_hd128_bf16(
                                enc,
                                &q_buf,
                                &ring.k_ring,
                                &ring.v_ring,
                                Some(&gate_buf),
                                &partial,
                                &meta,
                                &self.scratch.linear_act,
                                attn_args,
                                splits,
                                true,
                            )?;
                            o_input_is_f16 = true;
                        } else {
                            encode_swa_ring_attn_split_tensor_hd128_bf16(
                                enc,
                                &q_buf,
                                &ring.k_ring,
                                &ring.v_ring,
                                if o_f16 { None } else { Some(&gate_buf) },
                                &partial,
                                &meta,
                                &self.scratch.attn_out,
                                attn_args,
                                splits,
                                false,
                            )?;
                            if o_f16 {
                                let g_src = if fused {
                                    &self.scratch.qkvg_out
                                } else {
                                    &self.scratch.gate_fallback
                                };
                                encode_mul_sigmoid_strided_to_f16(
                                    enc,
                                    &self.scratch.attn_out,
                                    g_src,
                                    &self.scratch.linear_act,
                                    rows,
                                    q_dim,
                                    o_padded_rows,
                                    q_dim,
                                    gate_stride,
                                    gate_col_off,
                                    q_dim,
                                )?;
                                o_input_is_f16 = true;
                            }
                        }
                    } else {
                        encode_swa_ring_attn_tensor_hd128_bf16(
                            enc,
                            &q_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            if o_f16 { None } else { Some(&gate_buf) },
                            &self.scratch.attn_out,
                            attn_args,
                        )?;
                        if o_f16 {
                            let g_src = if fused {
                                &self.scratch.qkvg_out
                            } else {
                                &self.scratch.gate_fallback
                            };
                            encode_mul_sigmoid_strided_to_f16(
                                enc,
                                &self.scratch.attn_out,
                                g_src,
                                &self.scratch.linear_act,
                                rows,
                                q_dim,
                                o_padded_rows,
                                q_dim,
                                gate_stride,
                                gate_col_off,
                                q_dim,
                            )?;
                            o_input_is_f16 = true;
                        }
                    }
                } else if rows > 1 && tc.head_dim == 128 {
                    encode_swa_ring_attn_prefill_mma_hd128(
                        enc,
                        &q_buf,
                        &ring.k_ring,
                        &ring.v_ring,
                        if o_f16 { None } else { Some(&gate_buf) },
                        &self.scratch.attn_out,
                        attn_args,
                    )?;
                    if o_f16 {
                        let g_src = if fused {
                            &self.scratch.qkvg_out
                        } else {
                            &self.scratch.gate_fallback
                        };
                        encode_mul_sigmoid_strided_to_f16(
                            enc,
                            &self.scratch.attn_out,
                            g_src,
                            &self.scratch.linear_act,
                            rows,
                            q_dim,
                            o_padded_rows,
                            q_dim,
                            gate_stride,
                            gate_col_off,
                            q_dim,
                        )?;
                        o_input_is_f16 = true;
                    }
                } else {
                    encode_swa_ring_attn(
                        enc,
                        &q_buf,
                        &ring.k_ring,
                        &ring.v_ring,
                        if o_f16 { None } else { Some(&gate_buf) },
                        &self.scratch.attn_out,
                        attn_args,
                    )?;
                    if o_f16 {
                        let g_src = if fused {
                            &self.scratch.qkvg_out
                        } else {
                            &self.scratch.gate_fallback
                        };
                        encode_mul_sigmoid_strided_to_f16(
                            enc,
                            &self.scratch.attn_out,
                            g_src,
                            &self.scratch.linear_act,
                            rows,
                            q_dim,
                            o_padded_rows,
                            q_dim,
                            gate_stride,
                            gate_col_off,
                            q_dim,
                        )?;
                        o_input_is_f16 = true;
                    }
                }
            }
            MuseGlimmerLayerType::FullAttention => {
                let global_ord = layer.global_ordinal.expect("full layer has global ordinal");
                let q_buf = self.encode_full_attn_qkv_prep(
                    enc,
                    global_ord,
                    fused,
                    rows,
                    FullAttnQNormMode::Single {
                        start_pos,
                        depths: None,
                    },
                    &[FullAttnKvLane {
                        session,
                        row_off: 0,
                        tokens: rows,
                        start_pos,
                        depths: None,
                    }],
                )?;

                self.encode_global_attn_causal_single(
                    enc,
                    global_ord,
                    session,
                    start_pos,
                    rows,
                    &q_buf,
                    &self.scratch.attn_out,
                )?;

                o_input_is_f16 =
                    self.encode_full_attn_gate(enc, fused, rows, o_f16, o_padded_rows)?;
            }
        }

        self.encode_post_attn_o_proj_and_norm(enc, layer, rows, o_input_is_f16, force_f32_mlp)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_attn_tree(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        session: &MuseGlimmerSession,
        start_pos: usize,
        rows: usize,
        depths_buf: &Buffer,
        depths: &[u32],
        anc_masks: &[u32],
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let fused = matches!(layer.qkvg, AttnQkvgWeights::Fused(_));
        let input_is_f16 = layer.qkvg.accepts_raw_f16(enc, rows);
        self.encode_qkvg_proj(enc, layer, rows, input_is_f16)?;

        let rotary_dim = match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => tc.head_dim,
            MuseGlimmerLayerType::FullAttention => 0,
        };
        let o_f16 = weight_accepts_raw_f16(enc, &layer.o_proj, rows);
        let o_padded_rows = raw_f16_padded_rows(rows);

        let mut o_input_is_f16 = false;
        match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => {
                let (q_buf, k_buf, v_buf, gate_buf, q_stride, kv_stride, gate_stride, gate_col_off) =
                    if fused {
                        let k_off = q_dim * size_of::<f32>();
                        let v_off = (q_dim + kv_dim) * size_of::<f32>();
                        let g_off = (q_dim + 2 * kv_dim) * size_of::<f32>();
                        let total = self.scratch.qkvg_out.len();
                        (
                            self.scratch.qkvg_out.clone(),
                            self.device.buffer_view(
                                &self.scratch.qkvg_out,
                                k_off,
                                total - k_off,
                            )?,
                            self.device.buffer_view(
                                &self.scratch.qkvg_out,
                                v_off,
                                total - v_off,
                            )?,
                            self.device.buffer_view(
                                &self.scratch.qkvg_out,
                                g_off,
                                total - g_off,
                            )?,
                            qkvg_dim,
                            qkvg_dim,
                            qkvg_dim,
                            q_dim + 2 * kv_dim,
                        )
                    } else {
                        (
                            self.scratch.q_contig.clone(),
                            self.scratch.k_fallback.clone(),
                            self.scratch.v_fallback.clone(),
                            self.scratch.gate_fallback.clone(),
                            q_dim,
                            kv_dim,
                            q_dim,
                            0usize,
                        )
                    };

                let local_ord = layer
                    .local_ordinal
                    .expect("sliding layer has local ordinal");
                let ring = &session.swa_rings[local_ord];
                if self.use_gguf_norm_rope {
                    let mrope_pos = self.scratch.mrope_positions.as_ref().ok_or_else(|| {
                        GpuError::Encode("GGUF NORM RoPE requires mrope_positions scratch".into())
                    })?;
                    let mrope_sel = self.scratch.mrope_zero_selector.as_ref().ok_or_else(|| {
                        GpuError::Encode(
                            "GGUF NORM RoPE requires mrope_zero_selector scratch".into(),
                        )
                    })?;
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &q_buf,
                        Some(depths_buf),
                        tc.num_attention_heads,
                        tc.head_dim,
                        0,
                        rows,
                        q_stride,
                        start_pos,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_mrope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: rows,
                            num_heads: tc.num_attention_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: 0,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: q_stride,
                        },
                        &q_buf,
                        mrope_pos,
                        mrope_sel,
                        &q_buf,
                    )?;
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &k_buf,
                        Some(depths_buf),
                        tc.num_key_value_heads,
                        tc.head_dim,
                        0,
                        rows,
                        kv_stride,
                        start_pos,
                        tc.rms_norm_eps,
                        1.0,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_mrope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: rows,
                            num_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: 0,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: kv_stride,
                        },
                        &k_buf,
                        mrope_pos,
                        mrope_sel,
                        &k_buf,
                    )?;
                    debug_assert_eq!(
                        kv_stride, kv_dim,
                        "GGUF SWA tree ring update expects contiguous K/V projections"
                    );
                    match session.swa_dtype {
                        SwaRingDtype::F32 => encode_swa_ring_update(
                            enc,
                            &k_buf,
                            &v_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            rows,
                            kv_dim,
                            session.swa_ring_capacity,
                            start_pos,
                        )?,
                        SwaRingDtype::Bf16 => encode_swa_ring_update_bf16(
                            enc,
                            &k_buf,
                            &v_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            rows,
                            kv_dim,
                            session.swa_ring_capacity,
                            start_pos,
                        )?,
                    }
                } else {
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &q_buf,
                        Some(depths_buf),
                        tc.num_attention_heads,
                        tc.head_dim,
                        rotary_dim,
                        rows,
                        q_stride,
                        start_pos,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        layer.rope_theta,
                        self.options.round_qk_bf16,
                    )?;
                    encode_kv_rmsnorm_unit_scale_rope_ring(
                        enc,
                        &k_buf,
                        &v_buf,
                        &ring.k_ring,
                        &ring.v_ring,
                        Some(depths_buf),
                        SwaRingKvPrepArgs {
                            dtype: session.swa_dtype,
                            num_kv_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            tokens: rows,
                            k_src_row_stride: kv_stride,
                            v_src_row_stride: kv_stride,
                            start_pos,
                            ring_capacity: session.swa_ring_capacity,
                            eps: tc.rms_norm_eps,
                            k_scale: 1.0,
                            rope_theta: layer.rope_theta,
                            round_bf16: self.options.round_qk_bf16,
                        },
                    )?;
                }
                let tree_args = SwaRingTreeAttnArgs {
                    dtype: session.swa_dtype,
                    num_q_heads: tc.num_attention_heads,
                    num_kv_heads: tc.num_key_value_heads,
                    head_dim: tc.head_dim,
                    tokens: rows,
                    start_pos,
                    window_size: tc.sliding_window,
                    ring_capacity: session.swa_ring_capacity,
                    q_row_stride: q_stride,
                    gate_row_stride: gate_stride,
                    out_row_stride: q_dim,
                    scale: tc.attn_scale(),
                    depths,
                    anc_masks,
                };
                // Wave-geometry auto-routing (matching `encode_swa_ring_attn_tree_auto_bf16`):
                // Split-KV TensorOps at large KV (with direct gated F16 epilogue),
                // 1-pass `swa_ring_attn_tree_bf16` at small L2-resident KV.
                if rows >= 2
                    && tc.head_dim == 128
                    && session.swa_dtype == SwaRingDtype::Bf16
                    && enc.supports_swa_attn_tensor()
                {
                    if let Some(splits) = swa_ring_tensor_tree_split_plan(
                        tc.num_attention_heads,
                        tc.num_key_value_heads,
                        rows,
                        start_pos,
                        tc.sliding_window,
                        SWA_RING_MAX_SPLITS,
                    ) {
                        let (partial, meta) = self.scratch.ensure_split_attn(
                            &self.device,
                            splits * rows * q_dim * size_of::<f32>(),
                            splits * rows * tc.num_attention_heads * 2 * size_of::<f32>(),
                        )?;
                        let out_buf = if o_f16 {
                            &self.scratch.linear_act
                        } else {
                            &self.scratch.attn_out
                        };
                        encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                            enc,
                            &q_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            Some(&gate_buf),
                            &partial,
                            &meta,
                            out_buf,
                            tree_args,
                            splits,
                            o_f16,
                        )?;
                        o_input_is_f16 = o_f16;
                    } else {
                        encode_swa_ring_attn_tree(
                            enc,
                            &q_buf,
                            &ring.k_ring,
                            &ring.v_ring,
                            if o_f16 { None } else { Some(&gate_buf) },
                            &self.scratch.attn_out,
                            tree_args,
                        )?;
                        if o_f16 {
                            let g_src = if fused {
                                &self.scratch.qkvg_out
                            } else {
                                &self.scratch.gate_fallback
                            };
                            encode_mul_sigmoid_strided_to_f16(
                                enc,
                                &self.scratch.attn_out,
                                g_src,
                                &self.scratch.linear_act,
                                rows,
                                q_dim,
                                o_padded_rows,
                                q_dim,
                                gate_stride,
                                gate_col_off,
                                q_dim,
                            )?;
                            o_input_is_f16 = true;
                        }
                    }
                } else {
                    encode_swa_ring_attn_tree(
                        enc,
                        &q_buf,
                        &ring.k_ring,
                        &ring.v_ring,
                        if o_f16 { None } else { Some(&gate_buf) },
                        &self.scratch.attn_out,
                        tree_args,
                    )?;
                    if o_f16 {
                        let g_src = if fused {
                            &self.scratch.qkvg_out
                        } else {
                            &self.scratch.gate_fallback
                        };
                        encode_mul_sigmoid_strided_to_f16(
                            enc,
                            &self.scratch.attn_out,
                            g_src,
                            &self.scratch.linear_act,
                            rows,
                            q_dim,
                            o_padded_rows,
                            q_dim,
                            gate_stride,
                            gate_col_off,
                            q_dim,
                        )?;
                        o_input_is_f16 = true;
                    }
                }
            }
            MuseGlimmerLayerType::FullAttention => {
                let global_ord = layer.global_ordinal.expect("full layer has global ordinal");
                let q_buf = self.encode_full_attn_qkv_prep(
                    enc,
                    global_ord,
                    fused,
                    rows,
                    FullAttnQNormMode::Single {
                        start_pos,
                        depths: Some(depths_buf),
                    },
                    &[FullAttnKvLane {
                        session,
                        row_off: 0,
                        tokens: rows,
                        start_pos,
                        depths: Some(depths_buf.clone()),
                    }],
                )?;

                // Invariant A: arbitrary `anc_masks` across all 13 global NoPE layers!
                self.encode_global_attn_tree_single(
                    enc,
                    global_ord,
                    session,
                    start_pos,
                    rows,
                    anc_masks,
                    &q_buf,
                    &self.scratch.attn_out,
                )?;

                o_input_is_f16 =
                    self.encode_full_attn_gate(enc, fused, rows, o_f16, o_padded_rows)?;
            }
        }

        self.encode_post_attn_o_proj_and_norm(enc, layer, rows, o_input_is_f16, false)
    }

    fn encode_layer_attn_decode_batch(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        lanes: &[(&mut MuseGlimmerSession, u32)],
        start_positions: &[usize],
    ) -> Result<(), GpuError> {
        let rows = lanes.len();
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let fused = matches!(layer.qkvg, AttnQkvgWeights::Fused(_));
        let input_is_f16 = layer.qkvg.accepts_raw_f16(enc, rows);
        self.encode_qkvg_proj(enc, layer, rows, input_is_f16)?;

        let rotary_dim = match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => tc.head_dim,
            MuseGlimmerLayerType::FullAttention => 0,
        };
        let o_f16 = weight_accepts_raw_f16(enc, &layer.o_proj, rows);
        let o_padded_rows = raw_f16_padded_rows(rows);

        let mut o_input_is_f16 = false;
        match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => {
                let (q_all, q_stride, gate_src, gate_stride, gate_col_off) = if fused {
                    (
                        &self.scratch.qkvg_out,
                        qkvg_dim,
                        &self.scratch.qkvg_out,
                        qkvg_dim,
                        q_dim + 2 * kv_dim,
                    )
                } else {
                    (
                        &self.scratch.q_contig,
                        q_dim,
                        &self.scratch.gate_fallback,
                        q_dim,
                        0usize,
                    )
                };
                // Single batched dispatch across all `L` lanes using per-lane absolute positions!
                if self.use_gguf_norm_rope {
                    let mrope_pos = self.scratch.mrope_positions.as_ref().ok_or_else(|| {
                        GpuError::Encode("GGUF NORM RoPE requires mrope_positions scratch".into())
                    })?;
                    let mrope_sel = self.scratch.mrope_zero_selector.as_ref().ok_or_else(|| {
                        GpuError::Encode(
                            "GGUF NORM RoPE requires mrope_zero_selector scratch".into(),
                        )
                    })?;
                    encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                        enc,
                        q_all,
                        &self.scratch.positions,
                        tc.num_attention_heads,
                        tc.head_dim,
                        0,
                        rows,
                        q_stride,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_mrope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: rows,
                            num_heads: tc.num_attention_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: 0,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: q_stride,
                        },
                        q_all,
                        mrope_pos,
                        mrope_sel,
                        q_all,
                    )?;
                    debug_assert!(
                        !fused,
                        "GGUF decode batch uses separate contiguous K/V projections"
                    );
                    encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                        enc,
                        &self.scratch.k_fallback,
                        &self.scratch.positions,
                        tc.num_key_value_heads,
                        tc.head_dim,
                        0,
                        rows,
                        kv_dim,
                        tc.rms_norm_eps,
                        1.0,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_mrope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: rows,
                            num_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: 0,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: kv_dim,
                        },
                        &self.scratch.k_fallback,
                        mrope_pos,
                        mrope_sel,
                        &self.scratch.k_fallback,
                    )?;
                } else {
                    encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                        enc,
                        q_all,
                        &self.scratch.positions,
                        tc.num_attention_heads,
                        tc.head_dim,
                        rotary_dim,
                        rows,
                        q_stride,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        layer.rope_theta,
                        self.options.round_qk_bf16,
                    )?;
                }

                let local_ord = layer
                    .local_ordinal
                    .expect("sliding layer has local ordinal");
                for (l, ((session, _), &start_pos)) in
                    lanes.iter().zip(start_positions.iter()).enumerate()
                {
                    let ring = &session.swa_rings[local_ord];
                    let (q_l, k_l, v_l, g_l, kv_stride) = if fused {
                        let row_base = l * qkvg_dim * size_of::<f32>();
                        let total = self.scratch.qkvg_out.len();
                        let q_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            row_base,
                            total - row_base,
                        )?;
                        let k_off = row_base + q_dim * size_of::<f32>();
                        let k_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            k_off,
                            total - k_off,
                        )?;
                        let v_off = row_base + (q_dim + kv_dim) * size_of::<f32>();
                        let v_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            v_off,
                            total - v_off,
                        )?;
                        let g_off = row_base + (q_dim + 2 * kv_dim) * size_of::<f32>();
                        let g_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            g_off,
                            total - g_off,
                        )?;
                        (q_v, k_v, v_v, g_v, qkvg_dim)
                    } else {
                        let q_v = self.device.buffer_view(
                            &self.scratch.q_contig,
                            l * q_dim * size_of::<f32>(),
                            q_dim * size_of::<f32>(),
                        )?;
                        let k_v = self.device.buffer_view(
                            &self.scratch.k_fallback,
                            l * kv_dim * size_of::<f32>(),
                            kv_dim * size_of::<f32>(),
                        )?;
                        let v_v = self.device.buffer_view(
                            &self.scratch.v_fallback,
                            l * kv_dim * size_of::<f32>(),
                            kv_dim * size_of::<f32>(),
                        )?;
                        let g_v = self.device.buffer_view(
                            &self.scratch.gate_fallback,
                            l * q_dim * size_of::<f32>(),
                            q_dim * size_of::<f32>(),
                        )?;
                        (q_v, k_v, v_v, g_v, kv_dim)
                    };
                    let out_l = self.device.buffer_view(
                        &self.scratch.attn_out,
                        l * q_dim * size_of::<f32>(),
                        q_dim * size_of::<f32>(),
                    )?;
                    if self.use_gguf_norm_rope {
                        match session.swa_dtype {
                            SwaRingDtype::F32 => encode_swa_ring_update(
                                enc,
                                &k_l,
                                &v_l,
                                &ring.k_ring,
                                &ring.v_ring,
                                1,
                                kv_dim,
                                session.swa_ring_capacity,
                                start_pos,
                            )?,
                            SwaRingDtype::Bf16 => encode_swa_ring_update_bf16(
                                enc,
                                &k_l,
                                &v_l,
                                &ring.k_ring,
                                &ring.v_ring,
                                1,
                                kv_dim,
                                session.swa_ring_capacity,
                                start_pos,
                            )?,
                        }
                    } else {
                        encode_kv_rmsnorm_unit_scale_rope_ring(
                            enc,
                            &k_l,
                            &v_l,
                            &ring.k_ring,
                            &ring.v_ring,
                            None,
                            SwaRingKvPrepArgs {
                                dtype: session.swa_dtype,
                                num_kv_heads: tc.num_key_value_heads,
                                head_dim: tc.head_dim,
                                rotary_dim,
                                tokens: 1,
                                k_src_row_stride: kv_stride,
                                v_src_row_stride: kv_stride,
                                start_pos,
                                ring_capacity: session.swa_ring_capacity,
                                eps: tc.rms_norm_eps,
                                k_scale: 1.0,
                                rope_theta: layer.rope_theta,
                                round_bf16: self.options.round_qk_bf16,
                            },
                        )?;
                    }
                    encode_swa_ring_attn(
                        enc,
                        &q_l,
                        &ring.k_ring,
                        &ring.v_ring,
                        if o_f16 { None } else { Some(&g_l) },
                        &out_l,
                        SwaRingAttnArgs {
                            dtype: session.swa_dtype,
                            num_q_heads: tc.num_attention_heads,
                            num_kv_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            tokens: 1,
                            start_pos,
                            window_size: tc.sliding_window,
                            ring_capacity: session.swa_ring_capacity,
                            q_row_stride: q_stride,
                            gate_row_stride: gate_stride,
                            out_row_stride: q_dim,
                            scale: tc.attn_scale(),
                        },
                    )?;
                }
                if o_f16 {
                    encode_mul_sigmoid_strided_to_f16(
                        enc,
                        &self.scratch.attn_out,
                        gate_src,
                        &self.scratch.linear_act,
                        rows,
                        q_dim,
                        o_padded_rows,
                        q_dim,
                        gate_stride,
                        gate_col_off,
                        q_dim,
                    )?;
                    o_input_is_f16 = true;
                }
            }
            MuseGlimmerLayerType::FullAttention => {
                let global_ord = layer.global_ordinal.expect("full layer has global ordinal");
                let layout = self.kv_pool.layout();
                let kv_lanes: Vec<FullAttnKvLane<'_>> = lanes
                    .iter()
                    .zip(start_positions.iter())
                    .enumerate()
                    .map(|(l, ((session, _), &start_pos))| FullAttnKvLane {
                        session,
                        row_off: l,
                        tokens: 1,
                        start_pos,
                        depths: None,
                    })
                    .collect();
                let q_all = self.encode_full_attn_qkv_prep(
                    enc,
                    global_ord,
                    fused,
                    rows,
                    FullAttnQNormMode::Positions,
                    &kv_lanes,
                )?;

                if self.hq_tables.is_some()
                    && self.options.activation_format != ActivationFormat::Fp32
                    && enc.supports_hq_kv_tensor()
                {
                    let hq_lanes: Vec<HqMultiLaneSpec<'_>> = lanes
                        .iter()
                        .zip(start_positions.iter())
                        .enumerate()
                        .map(|(l, ((session, _), &start_pos))| HqMultiLaneSpec {
                            session,
                            row_off: l,
                            tokens: 1,
                            start_pos,
                            anc_masks: None,
                        })
                        .collect();
                    o_input_is_f16 = self.encode_global_attn_hqk4v3_multilane_overlapped_and_gate(
                        enc,
                        global_ord,
                        fused,
                        rows,
                        o_f16,
                        o_padded_rows,
                        &q_all,
                        &hq_lanes,
                    )?;
                } else {
                    // Overlapped `stage_at` + `combine_at` when all lanes qualify for Apple10 decode Split-KV!
                    let shapes: Vec<AttentionShape> = lanes
                        .iter()
                        .zip(start_positions.iter())
                        .map(|((session, _), &start_pos)| AttentionShape {
                            tokens: 1,
                            qheads: tc.num_attention_heads,
                            head_dim: tc.head_dim,
                            kv_heads: tc.num_key_value_heads,
                            offset: start_pos,
                            capacity: session.max_context,
                            scale: tc.attn_scale(),
                        })
                        .collect();
                    let all_split_decode = enc.supports_w4a8_mxu()
                        && shapes
                            .iter()
                            .all(|&s| uses_attention_decode_tensor_paged_split(layout, s));

                    if all_split_decode {
                        let mut plans = Vec::with_capacity(rows);
                        let mut p_offs = Vec::with_capacity(rows);
                        let mut m_offs = Vec::with_capacity(rows);
                        let mut p_total = 0usize;
                        let mut m_total = 0usize;
                        for &s in &shapes {
                            let plan = tensor_split_decode_attn_plan(layout, s)?;
                            p_offs.push(p_total);
                            m_offs.push(m_total);
                            p_total += plan.partial_bytes;
                            m_total += plan.meta_bytes;
                            plans.push(plan);
                        }
                        let (partial, meta) =
                            self.scratch
                                .ensure_split_attn(&self.device, p_total, m_total)?;
                        for (l, ((session, _), &s)) in lanes.iter().zip(shapes.iter()).enumerate() {
                            let q_off = if rows == 1 {
                                0
                            } else {
                                l * q_dim * size_of::<f32>()
                            };
                            encode_attention_decode_tensor_paged_split_stage_at(
                                enc,
                                layout,
                                global_ord,
                                s,
                                &q_all,
                                q_off,
                                self.kv_pool.buffer(),
                                &session.page_table_buf,
                                0,
                                &partial,
                                p_offs[l],
                                &meta,
                                m_offs[l],
                            )?;
                        }
                        for (l, (&s, &plan)) in shapes.iter().zip(plans.iter()).enumerate() {
                            encode_attention_tensor_split_combine_at(
                                enc,
                                layout,
                                global_ord,
                                s,
                                plan,
                                &partial,
                                p_offs[l],
                                &meta,
                                m_offs[l],
                                &self.scratch.attn_out,
                                l * q_dim * size_of::<f32>(),
                            )?;
                        }
                    } else {
                        for (l, ((session, _), &start_pos)) in
                            lanes.iter().zip(start_positions.iter()).enumerate()
                        {
                            let q_l = if rows == 1 {
                                q_all.clone()
                            } else {
                                self.device.buffer_view(
                                    &q_all,
                                    l * q_dim * size_of::<f32>(),
                                    q_dim * size_of::<f32>(),
                                )?
                            };
                            let out_l = self.device.buffer_view(
                                &self.scratch.attn_out,
                                l * q_dim * size_of::<f32>(),
                                q_dim * size_of::<f32>(),
                            )?;
                            self.encode_global_attn_causal_single(
                                enc, global_ord, session, start_pos, 1, &q_l, &out_l,
                            )?;
                        }
                    }

                    o_input_is_f16 =
                        self.encode_full_attn_gate(enc, fused, rows, o_f16, o_padded_rows)?;
                }
            }
        }

        self.encode_post_attn_o_proj_and_norm(enc, layer, rows, o_input_is_f16, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_attn_verify_lanes(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        lanes: &[MuseGlimmerVerifyLane<'_>],
        start_positions: &[usize],
        row_offsets: &[usize],
        total_rows: usize,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let fused = matches!(layer.qkvg, AttnQkvgWeights::Fused(_));
        let input_is_f16 = layer.qkvg.accepts_raw_f16(enc, total_rows);
        self.encode_qkvg_proj(enc, layer, total_rows, input_is_f16)?;

        let rotary_dim = match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => tc.head_dim,
            MuseGlimmerLayerType::FullAttention => 0,
        };
        let o_f16 = weight_accepts_raw_f16(enc, &layer.o_proj, total_rows);
        let o_padded_rows = raw_f16_padded_rows(total_rows);

        let mut o_input_is_f16 = false;
        match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => {
                let (q_all, q_stride, gate_src, gate_stride, gate_col_off) = if fused {
                    (
                        &self.scratch.qkvg_out,
                        qkvg_dim,
                        &self.scratch.qkvg_out,
                        qkvg_dim,
                        q_dim + 2 * kv_dim,
                    )
                } else {
                    (
                        &self.scratch.q_contig,
                        q_dim,
                        &self.scratch.gate_fallback,
                        q_dim,
                        0usize,
                    )
                };
                if self.use_gguf_norm_rope {
                    let mrope_pos = self.scratch.mrope_positions.as_ref().ok_or_else(|| {
                        GpuError::Encode("GGUF NORM RoPE requires mrope_positions scratch".into())
                    })?;
                    let mrope_sel = self.scratch.mrope_zero_selector.as_ref().ok_or_else(|| {
                        GpuError::Encode(
                            "GGUF NORM RoPE requires mrope_zero_selector scratch".into(),
                        )
                    })?;
                    encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                        enc,
                        q_all,
                        &self.scratch.positions,
                        tc.num_attention_heads,
                        tc.head_dim,
                        0,
                        total_rows,
                        q_stride,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_mrope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: total_rows,
                            num_heads: tc.num_attention_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: 0,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: q_stride,
                        },
                        q_all,
                        mrope_pos,
                        mrope_sel,
                        q_all,
                    )?;
                    debug_assert!(
                        !fused,
                        "GGUF verify lanes use separate contiguous K/V projections"
                    );
                    encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                        enc,
                        &self.scratch.k_fallback,
                        &self.scratch.positions,
                        tc.num_key_value_heads,
                        tc.head_dim,
                        0,
                        total_rows,
                        kv_dim,
                        tc.rms_norm_eps,
                        1.0,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    encode_mrope_trailing_interleaved_f32(
                        enc,
                        TrailingRopeShape {
                            tokens: total_rows,
                            num_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim,
                            pos_offset: 0,
                            theta: layer.rope_theta,
                            head_stride: tc.head_dim,
                            token_stride: kv_dim,
                        },
                        &self.scratch.k_fallback,
                        mrope_pos,
                        mrope_sel,
                        &self.scratch.k_fallback,
                    )?;
                } else {
                    encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                        enc,
                        q_all,
                        &self.scratch.positions,
                        tc.num_attention_heads,
                        tc.head_dim,
                        rotary_dim,
                        total_rows,
                        q_stride,
                        tc.rms_norm_eps,
                        tc.qk_scale_factor,
                        layer.rope_theta,
                        self.options.round_qk_bf16,
                    )?;
                }

                let local_ord = layer
                    .local_ordinal
                    .expect("sliding layer has local ordinal");
                let mut direct_single_f16 = false;
                for (l, lane) in lanes.iter().enumerate() {
                    let w = lane.token_ids.len();
                    let row_off = row_offsets[l];
                    let start_pos = start_positions[l];
                    let ring = &lane.session.swa_rings[local_ord];
                    let depths_view = self.device.buffer_view(
                        &self.scratch.depths,
                        row_off * size_of::<u32>(),
                        std::mem::size_of_val(lane.depths),
                    )?;
                    let (q_l, k_l, v_l, g_l, kv_stride) = if fused {
                        let row_base = row_off * qkvg_dim * size_of::<f32>();
                        let total = self.scratch.qkvg_out.len();
                        let q_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            row_base,
                            total - row_base,
                        )?;
                        let k_off = row_base + q_dim * size_of::<f32>();
                        let k_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            k_off,
                            total - k_off,
                        )?;
                        let v_off = row_base + (q_dim + kv_dim) * size_of::<f32>();
                        let v_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            v_off,
                            total - v_off,
                        )?;
                        let g_off = row_base + (q_dim + 2 * kv_dim) * size_of::<f32>();
                        let g_v = self.device.buffer_view(
                            &self.scratch.qkvg_out,
                            g_off,
                            total - g_off,
                        )?;
                        (q_v, k_v, v_v, g_v, qkvg_dim)
                    } else {
                        let q_v = self.device.buffer_view(
                            &self.scratch.q_contig,
                            row_off * q_dim * size_of::<f32>(),
                            w * q_dim * size_of::<f32>(),
                        )?;
                        let k_v = self.device.buffer_view(
                            &self.scratch.k_fallback,
                            row_off * kv_dim * size_of::<f32>(),
                            w * kv_dim * size_of::<f32>(),
                        )?;
                        let v_v = self.device.buffer_view(
                            &self.scratch.v_fallback,
                            row_off * kv_dim * size_of::<f32>(),
                            w * kv_dim * size_of::<f32>(),
                        )?;
                        let g_v = self.device.buffer_view(
                            &self.scratch.gate_fallback,
                            row_off * q_dim * size_of::<f32>(),
                            w * q_dim * size_of::<f32>(),
                        )?;
                        (q_v, k_v, v_v, g_v, kv_dim)
                    };
                    let out_l = self.device.buffer_view(
                        &self.scratch.attn_out,
                        row_off * q_dim * size_of::<f32>(),
                        w * q_dim * size_of::<f32>(),
                    )?;
                    if self.use_gguf_norm_rope {
                        match lane.session.swa_dtype {
                            SwaRingDtype::F32 => encode_swa_ring_update(
                                enc,
                                &k_l,
                                &v_l,
                                &ring.k_ring,
                                &ring.v_ring,
                                w,
                                kv_dim,
                                lane.session.swa_ring_capacity,
                                start_pos,
                            )?,
                            SwaRingDtype::Bf16 => encode_swa_ring_update_bf16(
                                enc,
                                &k_l,
                                &v_l,
                                &ring.k_ring,
                                &ring.v_ring,
                                w,
                                kv_dim,
                                lane.session.swa_ring_capacity,
                                start_pos,
                            )?,
                        }
                    } else {
                        encode_kv_rmsnorm_unit_scale_rope_ring(
                            enc,
                            &k_l,
                            &v_l,
                            &ring.k_ring,
                            &ring.v_ring,
                            Some(&depths_view),
                            SwaRingKvPrepArgs {
                                dtype: lane.session.swa_dtype,
                                num_kv_heads: tc.num_key_value_heads,
                                head_dim: tc.head_dim,
                                rotary_dim,
                                tokens: w,
                                k_src_row_stride: kv_stride,
                                v_src_row_stride: kv_stride,
                                start_pos,
                                ring_capacity: lane.session.swa_ring_capacity,
                                eps: tc.rms_norm_eps,
                                k_scale: 1.0,
                                rope_theta: layer.rope_theta,
                                round_bf16: self.options.round_qk_bf16,
                            },
                        )?;
                    }
                    let tree_args = SwaRingTreeAttnArgs {
                        dtype: lane.session.swa_dtype,
                        num_q_heads: tc.num_attention_heads,
                        num_kv_heads: tc.num_key_value_heads,
                        head_dim: tc.head_dim,
                        tokens: w,
                        start_pos,
                        window_size: tc.sliding_window,
                        ring_capacity: lane.session.swa_ring_capacity,
                        q_row_stride: q_stride,
                        gate_row_stride: gate_stride,
                        out_row_stride: q_dim,
                        scale: tc.attn_scale(),
                        depths: lane.depths,
                        anc_masks: lane.anc_masks,
                    };
                    if w >= 2
                        && tc.head_dim == 128
                        && lane.session.swa_dtype == SwaRingDtype::Bf16
                        && enc.supports_swa_attn_tensor()
                    {
                        if let Some(splits) = swa_ring_tensor_tree_split_plan(
                            tc.num_attention_heads,
                            tc.num_key_value_heads,
                            w,
                            start_pos,
                            tc.sliding_window,
                            SWA_RING_MAX_SPLITS,
                        ) {
                            let (partial, meta) = self.scratch.ensure_split_attn(
                                &self.device,
                                splits * w * q_dim * size_of::<f32>(),
                                splits * w * tc.num_attention_heads * 2 * size_of::<f32>(),
                            )?;
                            if lanes.len() == 1 && o_f16 && o_padded_rows == total_rows {
                                encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                                    enc,
                                    &q_l,
                                    &ring.k_ring,
                                    &ring.v_ring,
                                    Some(&g_l),
                                    &partial,
                                    &meta,
                                    &self.scratch.linear_act,
                                    tree_args,
                                    splits,
                                    true,
                                )?;
                                direct_single_f16 = true;
                            } else {
                                encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                                    enc,
                                    &q_l,
                                    &ring.k_ring,
                                    &ring.v_ring,
                                    if o_f16 { None } else { Some(&g_l) },
                                    &partial,
                                    &meta,
                                    &out_l,
                                    tree_args,
                                    splits,
                                    false,
                                )?;
                            }
                            continue;
                        }
                    }
                    encode_swa_ring_attn_tree(
                        enc,
                        &q_l,
                        &ring.k_ring,
                        &ring.v_ring,
                        if o_f16 { None } else { Some(&g_l) },
                        &out_l,
                        tree_args,
                    )?;
                }
                if direct_single_f16 {
                    o_input_is_f16 = true;
                } else if o_f16 {
                    encode_mul_sigmoid_strided_to_f16(
                        enc,
                        &self.scratch.attn_out,
                        gate_src,
                        &self.scratch.linear_act,
                        total_rows,
                        q_dim,
                        o_padded_rows,
                        q_dim,
                        gate_stride,
                        gate_col_off,
                        q_dim,
                    )?;
                    o_input_is_f16 = true;
                }
            }
            MuseGlimmerLayerType::FullAttention => {
                let global_ord = layer.global_ordinal.expect("full layer has global ordinal");
                let layout = self.kv_pool.layout();
                let mut kv_lanes = Vec::with_capacity(lanes.len());
                for (l, lane) in lanes.iter().enumerate() {
                    let row_off = row_offsets[l];
                    let depths_view = self.device.buffer_view(
                        &self.scratch.depths,
                        row_off * size_of::<u32>(),
                        std::mem::size_of_val(lane.depths),
                    )?;
                    kv_lanes.push(FullAttnKvLane {
                        session: lane.session,
                        row_off,
                        tokens: lane.token_ids.len(),
                        start_pos: start_positions[l],
                        depths: Some(depths_view),
                    });
                }
                let q_all = self.encode_full_attn_qkv_prep(
                    enc,
                    global_ord,
                    fused,
                    total_rows,
                    FullAttnQNormMode::Positions,
                    &kv_lanes,
                )?;

                if self.hq_tables.is_some()
                    && self.options.activation_format != ActivationFormat::Fp32
                    && enc.supports_hq_kv_tensor()
                {
                    let hq_lanes: Vec<HqMultiLaneSpec<'_>> = lanes
                        .iter()
                        .zip(start_positions.iter())
                        .enumerate()
                        .map(|(l, (lane, &start_pos))| HqMultiLaneSpec {
                            session: lane.session,
                            row_off: row_offsets[l],
                            tokens: lane.token_ids.len(),
                            start_pos,
                            anc_masks: if lane.token_ids.len() > 1 {
                                Some(lane.anc_masks)
                            } else {
                                None
                            },
                        })
                        .collect();
                    o_input_is_f16 = self.encode_global_attn_hqk4v3_multilane_overlapped_and_gate(
                        enc,
                        global_ord,
                        fused,
                        total_rows,
                        o_f16,
                        o_padded_rows,
                        &q_all,
                        &hq_lanes,
                    )?;
                } else {
                    // Overlapped Split-KV tree attention across all lanes when eligible on Apple10 Metal 4!
                    let shapes: Vec<AttentionShape> = lanes
                        .iter()
                        .zip(start_positions.iter())
                        .map(|(lane, &start_pos)| AttentionShape {
                            tokens: lane.token_ids.len(),
                            qheads: tc.num_attention_heads,
                            head_dim: tc.head_dim,
                            kv_heads: tc.num_key_value_heads,
                            offset: start_pos,
                            capacity: lane.session.max_context,
                            scale: tc.attn_scale(),
                        })
                        .collect();
                    let all_split_tree = self.options.activation_format != ActivationFormat::Fp32
                        && enc.supports_w4a8_mxu()
                        && shapes
                            .iter()
                            .all(|&s| uses_attention_prefill_tensor_paged_split_tree(layout, s));

                    if all_split_tree {
                        let mut plans = Vec::with_capacity(lanes.len());
                        let mut p_offs = Vec::with_capacity(lanes.len());
                        let mut m_offs = Vec::with_capacity(lanes.len());
                        let mut p_total = 0usize;
                        let mut m_total = 0usize;
                        for &s in &shapes {
                            let plan = tensor_split_attn_plan(layout, s)?;
                            p_offs.push(p_total);
                            m_offs.push(m_total);
                            p_total += plan.partial_bytes;
                            m_total += plan.meta_bytes;
                            plans.push(plan);
                        }
                        let (partial, meta) =
                            self.scratch
                                .ensure_split_attn(&self.device, p_total, m_total)?;
                        for (l, (lane, &s)) in lanes.iter().zip(shapes.iter()).enumerate() {
                            encode_attention_prefill_tensor_paged_split_tree_stage_at(
                                enc,
                                layout,
                                global_ord,
                                s,
                                lane.anc_masks,
                                &q_all,
                                row_offsets[l] * q_dim * size_of::<f32>(),
                                self.kv_pool.buffer(),
                                &lane.session.page_table_buf,
                                0,
                                &partial,
                                p_offs[l],
                                &meta,
                                m_offs[l],
                            )?;
                        }
                        for (l, (&s, &plan)) in shapes.iter().zip(plans.iter()).enumerate() {
                            encode_attention_tensor_split_combine_at(
                                enc,
                                layout,
                                global_ord,
                                s,
                                plan,
                                &partial,
                                p_offs[l],
                                &meta,
                                m_offs[l],
                                &self.scratch.attn_out,
                                row_offsets[l] * q_dim * size_of::<f32>(),
                            )?;
                        }
                    } else {
                        for (l, lane) in lanes.iter().enumerate() {
                            let w = lane.token_ids.len();
                            let row_off = row_offsets[l];
                            let q_l = if total_rows == 1 {
                                q_all.clone()
                            } else {
                                self.device.buffer_view(
                                    &q_all,
                                    row_off * q_dim * size_of::<f32>(),
                                    w * q_dim * size_of::<f32>(),
                                )?
                            };
                            let out_l = self.device.buffer_view(
                                &self.scratch.attn_out,
                                row_off * q_dim * size_of::<f32>(),
                                w * q_dim * size_of::<f32>(),
                            )?;
                            self.encode_global_attn_tree_single(
                                enc,
                                global_ord,
                                lane.session,
                                start_positions[l],
                                w,
                                lane.anc_masks,
                                &q_l,
                                &out_l,
                            )?;
                        }
                    }

                    o_input_is_f16 =
                        self.encode_full_attn_gate(enc, fused, total_rows, o_f16, o_padded_rows)?;
                }
            }
        }

        self.encode_post_attn_o_proj_and_norm(enc, layer, total_rows, o_input_is_f16, false)
    }

    /// Prepare Q (copying only the leading `q_dim` columns when `fused && total_rows >= 2`,
    /// avoiding dead writes to `k_fallback` and `gate_fallback`), apply weightless Q RMSNorm,
    /// and write K/V for every lane into the shared global `KvPagePool`.
    #[allow(clippy::too_many_arguments)]
    fn encode_full_attn_qkv_prep(
        &self,
        enc: &Encoder<'_>,
        global_ord: usize,
        fused: bool,
        total_rows: usize,
        q_norm: FullAttnQNormMode<'_>,
        kv_lanes: &[FullAttnKvLane<'_>],
    ) -> Result<Buffer, GpuError> {
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let layout = self.kv_pool.layout();

        let (q_buf, q_stride) = if fused && total_rows == 1 {
            (self.scratch.qkvg_out.clone(), qkvg_dim)
        } else {
            if fused {
                encode_slice_cols_f32(
                    enc,
                    &self.scratch.qkvg_out,
                    &self.scratch.q_contig,
                    total_rows,
                    qkvg_dim,
                    q_dim,
                )?;
            }
            (self.scratch.q_contig.clone(), q_dim)
        };

        match q_norm {
            FullAttnQNormMode::Single { start_pos, depths } => {
                encode_qk_rmsnorm_unit_scale_rope_f32(
                    enc,
                    &q_buf,
                    depths,
                    tc.num_attention_heads,
                    tc.head_dim,
                    0,
                    total_rows,
                    q_stride,
                    start_pos,
                    tc.rms_norm_eps,
                    tc.qk_scale_factor,
                    0.0,
                    self.options.round_qk_bf16,
                )?;
            }
            FullAttnQNormMode::Positions => {
                encode_qk_rmsnorm_unit_scale_rope_positions_f32(
                    enc,
                    &q_buf,
                    &self.scratch.positions,
                    tc.num_attention_heads,
                    tc.head_dim,
                    0,
                    total_rows,
                    q_stride,
                    tc.rms_norm_eps,
                    tc.qk_scale_factor,
                    0.0,
                    self.options.round_qk_bf16,
                )?;
            }
        }

        for lane in kv_lanes {
            let depths_ref = lane.depths.as_ref();
            if fused {
                let k_off = (lane.row_off * qkvg_dim + q_dim) * size_of::<f32>();
                let k_view = self.device.buffer_view(
                    &self.scratch.qkvg_out,
                    k_off,
                    self.scratch.qkvg_out.len() - k_off,
                )?;
                if let Some(tables) = &self.hq_tables {
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &k_view,
                        depths_ref,
                        tc.num_key_value_heads,
                        tc.head_dim,
                        0,
                        lane.tokens,
                        qkvg_dim,
                        lane.start_pos,
                        tc.rms_norm_eps,
                        1.0,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    metal::hq_kv::encode_rope_k_paged_hqk4v3(
                        enc,
                        layout,
                        tables,
                        global_ord,
                        &self.scratch.qkvg_out,
                        lane.row_off * qkvg_dim * size_of::<f32>(),
                        qkvg_dim,
                        q_dim,
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        lane.tokens,
                        lane.start_pos,
                        0,
                        lane.start_pos,
                        0.0,
                        None,
                    )?;
                    metal::hq_kv::encode_cache_write_v_paged_strided_hqk4v3(
                        enc,
                        layout,
                        tables,
                        global_ord,
                        &self.scratch.qkvg_out,
                        lane.row_off * qkvg_dim * size_of::<f32>(),
                        qkvg_dim,
                        q_dim + kv_dim,
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        lane.tokens,
                        lane.start_pos,
                        None,
                    )?;
                } else {
                    encode_k_rmsnorm_unit_scale_rope_paged(
                        enc,
                        layout,
                        &k_view,
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        depths_ref,
                        PagedKUnitNormArgs {
                            attn_layer: global_ord,
                            num_kv_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim: 0,
                            tokens: lane.tokens,
                            src_row_stride: qkvg_dim,
                            start_pos: lane.start_pos,
                            eps: tc.rms_norm_eps,
                            scale: 1.0,
                            rope_theta: 0.0,
                            round_bf16: self.options.round_qk_bf16,
                        },
                    )?;
                    encode_cache_write_v_paged_strided(
                        enc,
                        layout,
                        global_ord,
                        &self.scratch.qkvg_out,
                        lane.row_off * qkvg_dim * size_of::<f32>(),
                        qkvg_dim,
                        q_dim + kv_dim,
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        lane.tokens,
                        lane.start_pos,
                    )?;
                }
            } else {
                let k_view = if lane.row_off == 0 && lane.tokens == total_rows {
                    self.scratch.k_fallback.clone()
                } else {
                    self.device.buffer_view(
                        &self.scratch.k_fallback,
                        lane.row_off * kv_dim * size_of::<f32>(),
                        lane.tokens * kv_dim * size_of::<f32>(),
                    )?
                };
                if let Some(tables) = &self.hq_tables {
                    encode_qk_rmsnorm_unit_scale_rope_f32(
                        enc,
                        &k_view,
                        depths_ref,
                        tc.num_key_value_heads,
                        tc.head_dim,
                        0,
                        lane.tokens,
                        kv_dim,
                        lane.start_pos,
                        tc.rms_norm_eps,
                        1.0,
                        0.0,
                        self.options.round_qk_bf16,
                    )?;
                    metal::hq_kv::encode_rope_k_paged_hqk4v3(
                        enc,
                        layout,
                        tables,
                        global_ord,
                        &k_view,
                        0,
                        kv_dim,
                        0,
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        lane.tokens,
                        lane.start_pos,
                        0,
                        lane.start_pos,
                        0.0,
                        None,
                    )?;
                    metal::hq_kv::encode_cache_write_v_paged_hqk4v3(
                        enc,
                        layout,
                        tables,
                        global_ord,
                        &self.scratch.v_fallback,
                        lane.row_off * kv_dim * size_of::<f32>(),
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        lane.tokens,
                        lane.start_pos,
                    )?;
                } else {
                    encode_k_rmsnorm_unit_scale_rope_paged(
                        enc,
                        layout,
                        &k_view,
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        depths_ref,
                        PagedKUnitNormArgs {
                            attn_layer: global_ord,
                            num_kv_heads: tc.num_key_value_heads,
                            head_dim: tc.head_dim,
                            rotary_dim: 0,
                            tokens: lane.tokens,
                            src_row_stride: kv_dim,
                            start_pos: lane.start_pos,
                            eps: tc.rms_norm_eps,
                            scale: 1.0,
                            rope_theta: 0.0,
                            round_bf16: self.options.round_qk_bf16,
                        },
                    )?;
                    encode_cache_write_v_paged(
                        enc,
                        layout,
                        global_ord,
                        &self.scratch.v_fallback,
                        lane.row_off * kv_dim * size_of::<f32>(),
                        self.kv_pool.buffer(),
                        &lane.session.page_table_buf,
                        lane.tokens,
                        lane.start_pos,
                    )?;
                }
            }
        }

        Ok(q_buf)
    }

    /// Apple10+ Metal 4 overlapped multi-lane `HqK4V3` decode (`w == 1`) and tree verify
    /// (`w > 1`) attention plus output inverse rotation and sigmoid gating.
    ///
    /// Batches Q forward rotation across all lanes in one dispatch, overlaps all lanes'
    /// Split-KV stage dispatches into one shared 256B-aligned `(partial, stats)` scratch
    /// buffer followed by an overlapped combine wave, and fuses inverse rotation with
    /// sigmoid gating when `!o_f16` (avoiding double gating).
    #[allow(clippy::too_many_arguments)]
    fn encode_global_attn_hqk4v3_multilane_overlapped_and_gate(
        &self,
        enc: &Encoder<'_>,
        global_ord: usize,
        fused: bool,
        total_rows: usize,
        o_f16: bool,
        o_padded_rows: usize,
        q_all: &Buffer,
        lanes: &[HqMultiLaneSpec<'_>],
    ) -> Result<bool, GpuError> {
        let tables = self.hq_tables.as_ref().ok_or_else(|| {
            GpuError::Encode("HqK4V3 multi-lane attention requires hq_tables".into())
        })?;
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let layout = self.kv_pool.layout();

        // 1. Rotate all lanes' Q rows in one batched dispatch.
        metal::hq_kv::encode_hq_rot_q_f32(
            enc,
            tables,
            global_ord,
            total_rows,
            tc.num_attention_heads,
            q_all,
            0,
            q_dim,
            q_all,
            0,
            q_dim,
        )?;

        // 2. Plan Split-KV per lane and pack aligned offsets into one shared scratch pair.
        let decode_base_tgs = metal::nn::hq_kv_tensor_decode_base_tgs(
            1,
            tc.num_attention_heads,
            tc.num_key_value_heads,
            tc.head_dim,
        );
        let mut lane_plans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(lanes.len());
        let mut p_total = 0usize;
        let mut s_total = 0usize;
        for lane in lanes {
            let w = lane.tokens;
            let attend_cap = lane.start_pos + w;
            let base_tgs = if w == 1 {
                decode_base_tgs
            } else {
                metal::nn::hq_kv_tensor_prefill_base_tgs(
                    w,
                    tc.num_attention_heads,
                    tc.num_key_value_heads,
                    tc.head_dim,
                )
            };
            let (ns, sk) = metal::nn::hq_kv_tensor_split_plan(base_tgs, attend_cap);
            let (p_off, s_off) = if ns > 1 {
                let (pb, sb) = metal::nn::hq_kv_tensor_split_scratch_bytes(
                    w,
                    tc.num_attention_heads,
                    tc.head_dim,
                    ns,
                )?;
                let po = p_total;
                let so = s_total;
                p_total += metal::nn::align_hq_kv_tensor_split_offset(pb);
                s_total += metal::nn::align_hq_kv_tensor_split_offset(sb);
                (po, so)
            } else {
                (0, 0)
            };
            lane_plans.push((ns, sk, p_off, s_off));
        }
        let split_bufs = if p_total > 0 {
            Some(
                self.scratch
                    .ensure_split_attn(&self.device, p_total, s_total)?,
            )
        } else {
            None
        };

        // 3. Overlapped stage wave across all lanes.
        for (lane, &(ns, sk, p_off, s_off)) in lanes.iter().zip(lane_plans.iter()) {
            let q_off = lane.row_off * q_dim * size_of::<f32>();
            let (out_buf, out_off, stats_opt, stats_off) = if ns == 1 {
                (
                    &self.scratch.attn_out,
                    lane.row_off * q_dim * size_of::<f32>(),
                    None,
                    0,
                )
            } else {
                let (ref partial, ref stats) = split_bufs
                    .as_ref()
                    .expect("split_bufs allocated whenever any lane has ns > 1");
                (partial, p_off, Some(stats), s_off)
            };
            if lane.tokens == 1 {
                metal::nn::encode_attn_decode_tensor_paged_split_hqk4v3_stage_at(
                    enc,
                    layout,
                    tables,
                    global_ord,
                    1,
                    tc.num_attention_heads,
                    q_dim,
                    q_dim,
                    lane.start_pos,
                    ns,
                    sk,
                    tc.attn_scale(),
                    q_all,
                    q_off,
                    self.kv_pool.buffer(),
                    &lane.session.page_table_buf,
                    out_buf,
                    out_off,
                    stats_opt,
                    stats_off,
                )?;
            } else {
                let anc_masks = lane.anc_masks.ok_or_else(|| {
                    GpuError::Encode(
                        "HqK4V3 multi-lane tree attention requires anc_masks when tokens > 1"
                            .into(),
                    )
                })?;
                metal::nn::encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at(
                    enc,
                    layout,
                    tables,
                    global_ord,
                    tc.num_attention_heads,
                    q_dim,
                    q_dim,
                    lane.start_pos,
                    ns,
                    sk,
                    tc.attn_scale(),
                    anc_masks,
                    q_all,
                    q_off,
                    self.kv_pool.buffer(),
                    &lane.session.page_table_buf,
                    out_buf,
                    out_off,
                    stats_opt,
                    stats_off,
                )?;
            }
        }

        // 4. Overlapped combine wave for lanes that split across KV.
        if let Some((ref partial, ref stats)) = split_bufs {
            for (lane, &(ns, _sk, p_off, s_off)) in lanes.iter().zip(lane_plans.iter()) {
                if ns <= 1 {
                    continue;
                }
                metal::nn::encode_attn_hqk4v3_tensor_split_combine_at_f32(
                    enc,
                    tc.num_attention_heads,
                    lane.tokens,
                    tc.head_dim,
                    ns,
                    q_dim,
                    partial,
                    p_off,
                    stats,
                    s_off,
                    &self.scratch.attn_out,
                    lane.row_off * q_dim * size_of::<f32>(),
                )?;
            }
        }

        // 5. Batched inverse rotation + fused `!o_f16` gate (or inverse rotate + FP16 gate).
        if !o_f16 {
            let (gate_src, gate_stride, gate_col_off) = if fused {
                (&self.scratch.qkvg_out, qkvg_dim, q_dim + 2 * kv_dim)
            } else {
                (&self.scratch.gate_fallback, q_dim, 0usize)
            };
            metal::hq_kv::encode_hq_inv_rot_mul_sigmoid_f32(
                enc,
                tables,
                global_ord,
                total_rows,
                tc.num_attention_heads,
                &self.scratch.attn_out,
                0,
                q_dim,
                gate_src,
                gate_col_off * size_of::<f32>(),
                gate_stride,
                &self.scratch.attn_out,
                0,
                q_dim,
            )?;
            Ok(false)
        } else {
            metal::hq_kv::encode_hq_inv_rot_out_f32(
                enc,
                tables,
                global_ord,
                total_rows,
                tc.num_attention_heads,
                &self.scratch.attn_out,
                0,
                q_dim,
                &self.scratch.attn_out,
                0,
                q_dim,
            )?;
            self.encode_full_attn_gate(enc, fused, total_rows, o_f16, o_padded_rows)
        }
    }

    /// Apply output gating (`attn_out * sigmoid(gate)`) reading `gate` strided directly out
    /// of `qkvg_out` when `fused == true`, returning whether `linear_act` now holds FP16 O-proj
    /// input (`o_input_is_f16`).
    fn encode_full_attn_gate(
        &self,
        enc: &Encoder<'_>,
        fused: bool,
        rows: usize,
        o_f16: bool,
        o_padded_rows: usize,
    ) -> Result<bool, GpuError> {
        let tc = &self.config.text_config;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let qkvg_dim = 2 * q_dim + 2 * kv_dim;
        let (gate_src, gate_stride, gate_col_off) = if fused {
            (&self.scratch.qkvg_out, qkvg_dim, q_dim + 2 * kv_dim)
        } else {
            (&self.scratch.gate_fallback, q_dim, 0usize)
        };
        if o_f16 {
            encode_mul_sigmoid_strided_to_f16(
                enc,
                &self.scratch.attn_out,
                gate_src,
                &self.scratch.linear_act,
                rows,
                q_dim,
                o_padded_rows,
                q_dim,
                gate_stride,
                gate_col_off,
                q_dim,
            )?;
            Ok(true)
        } else {
            encode_mul_sigmoid_strided_f32(
                enc,
                &self.scratch.attn_out,
                gate_src,
                &self.scratch.attn_out,
                rows,
                q_dim,
                q_dim,
                gate_stride,
                gate_col_off,
                q_dim,
            )?;
            Ok(false)
        }
    }

    fn encode_layer_mlp_pure_gpu(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        layer: &DecoderLayerGpuWeights,
        rows: usize,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let ls = self.scratch.linear_scratch();

        // Dispatch FFN into disjoint `self.scratch.sub_out` (`MxuEpilogue::F32` only;
        // NEVER fuse residual add before `eps = 1e-8` sandwich post_feedforward_layernorm!).
        if let Some(mxu) = layer
            .mlp
            .mxu
            .as_ref()
            .filter(|_| self.options.activation_format != ActivationFormat::Fp32)
        {
            if rows == 1 {
                // `M = 1`: MXU GEMV on concatenated `gate_up` -> `swiglu_concat_f32` -> MXU GEMV on `down`.
                encode_q4_gemv_mxu(
                    enc,
                    1,
                    h,
                    &self.scratch.normed,
                    &mxu.gate_up,
                    &self.scratch.mlp_gate,
                    2 * inter,
                    None,
                    MxuEpilogue::F32,
                )?;
                encode_swiglu_concat_f32(
                    enc,
                    1,
                    inter,
                    &self.scratch.mlp_gate,
                    &self.scratch.mlp_up,
                )
                .map_err(|e| GpuError::Encode(e.to_string()))?;
                encode_q4_gemv_mxu(
                    enc,
                    1,
                    inter,
                    &self.scratch.mlp_up,
                    &mxu.down,
                    &self.scratch.sub_out,
                    h,
                    None,
                    MxuEpilogue::F32,
                )?;
            } else {
                let spread_k = rows <= 32 && (inter >= 12288 || h >= 12288);
                match self.options.activation_format {
                    ActivationFormat::Bf16 => {
                        if rows <= 16 {
                            encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                                enc,
                                rows,
                                inter,
                                h,
                                &self.scratch.linear_act,
                                &self.scratch.linear_mxu_or_w4a8_scales,
                                &mxu.gate_up,
                                &self.scratch.mlp_up,
                                &self.scratch.mlp_mid_scales,
                                spread_k,
                            )?;
                        } else {
                            encode_q4_matmul_w4a16_mxu(
                                enc,
                                rows,
                                h,
                                &self.scratch.linear_act,
                                &self.scratch.linear_mxu_or_w4a8_scales,
                                &mxu.gate_up,
                                &self.scratch.mlp_gate,
                                2 * inter,
                                None,
                                MxuEpilogue::Bf16,
                            )?;
                            encode_swiglu_concat_bf16_to_f16_g64(
                                enc,
                                rows,
                                inter,
                                &self.scratch.mlp_gate,
                                &self.scratch.mlp_up,
                                &self.scratch.mlp_mid_scales,
                            )?;
                        }
                        encode_q4_matmul_w4a16_mxu(
                            enc,
                            rows,
                            inter,
                            &self.scratch.mlp_up,
                            &self.scratch.mlp_mid_scales,
                            &mxu.down,
                            &self.scratch.sub_out,
                            h,
                            None,
                            MxuEpilogue::F32,
                        )?;
                    }
                    ActivationFormat::Auto | ActivationFormat::Int8 => {
                        if rows <= 16 {
                            encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8(
                                enc,
                                rows,
                                inter,
                                h,
                                &self.scratch.linear_w4a8_codes,
                                &self.scratch.linear_mxu_or_w4a8_scales,
                                &mxu.gate_up,
                                &self.scratch.mlp_up,
                                &self.scratch.mlp_mid_scales,
                                spread_k,
                            )?;
                        } else {
                            encode_q4_matmul_w4a8_mxu(
                                enc,
                                rows,
                                h,
                                &self.scratch.linear_w4a8_codes,
                                &self.scratch.linear_mxu_or_w4a8_scales,
                                &mxu.gate_up,
                                &self.scratch.mlp_gate,
                                2 * inter,
                                None,
                                MxuEpilogue::Bf16,
                                MxuSchedule::Auto,
                            )?;
                            encode_swiglu_concat_bf16_to_i8_g64(
                                enc,
                                rows,
                                inter,
                                &self.scratch.mlp_gate,
                                &self.scratch.mlp_up,
                                &self.scratch.mlp_mid_scales,
                            )?;
                        }
                        encode_q4_matmul_w4a8_mxu(
                            enc,
                            rows,
                            inter,
                            &self.scratch.mlp_up,
                            &self.scratch.mlp_mid_scales,
                            &mxu.down,
                            &self.scratch.sub_out,
                            h,
                            None,
                            MxuEpilogue::F32,
                            MxuSchedule::Auto,
                        )?;
                    }
                    ActivationFormat::Fp32 => unreachable!("filtered above"),
                }
            }
        } else {
            let rm = layer.mlp.row_major.as_ref().ok_or_else(|| {
                GpuError::Encode("MLP missing both MXU and row-major weights".into())
            })?;
            let mlp_input_is_f16 = matches!(
                self.mlp_input_mode(layer, rows, false),
                MlpInputMode::RawF16
            );
            if rows == 1 {
                if let (
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q4,
                        packed: gp,
                        scales: gs,
                        biases: gb,
                        ..
                    },
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q4,
                        packed: up,
                        scales: us,
                        biases: ub,
                        ..
                    },
                    GpuLinearWeight::Affine {
                        bits: QuantBits::Q4,
                        packed: dp,
                        scales: ds,
                        biases: db,
                        ..
                    },
                ) = (&rm.gate_proj, &rm.up_proj, &rm.down_proj)
                {
                    encode_q4_decode_g64_gate_up_swiglu_f32(
                        enc,
                        inter,
                        h,
                        &self.scratch.normed,
                        gp,
                        gs,
                        gb,
                        up,
                        us,
                        ub,
                        &self.scratch.mlp_gate,
                    )?;
                    encode_q4_decode_g64_f32(
                        enc,
                        h,
                        inter,
                        &self.scratch.mlp_gate,
                        dp,
                        ds,
                        db,
                        &self.scratch.sub_out,
                    )?;
                } else if let (Some(g), Some(u)) =
                    (rm.gate_proj.as_ggml_weight(), rm.up_proj.as_ggml_weight())
                {
                    if supports_ggml_gate_up_swiglu_pair(g.format, u.format) {
                        encode_ggml_gate_up_swiglu(
                            enc,
                            GgmlLinearShape::new(g.format, 1, inter, h)?,
                            &self.scratch.normed,
                            g,
                            u,
                            &self.scratch.mlp_gate,
                            None,
                            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
                            0.0,
                        )?;
                    } else {
                        self.encode_linear_maybe_f16(
                            enc,
                            1,
                            inter,
                            h,
                            &rm.gate_proj,
                            false,
                            &self.scratch.normed,
                            &self.scratch.mlp_gate,
                        )?;
                        self.encode_linear_maybe_f16(
                            enc,
                            1,
                            inter,
                            h,
                            &rm.up_proj,
                            false,
                            &self.scratch.normed,
                            &self.scratch.mlp_up,
                        )?;
                        encode_swiglu(
                            enc,
                            &self.scratch.mlp_gate,
                            &self.scratch.mlp_up,
                            &self.scratch.mlp_gate,
                            1,
                            inter,
                        )
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    }
                    self.encode_linear_maybe_f16(
                        enc,
                        1,
                        h,
                        inter,
                        &rm.down_proj,
                        false,
                        &self.scratch.mlp_gate,
                        &self.scratch.sub_out,
                    )?;
                } else {
                    self.encode_linear_maybe_f16(
                        enc,
                        1,
                        inter,
                        h,
                        &rm.gate_proj,
                        false,
                        &self.scratch.normed,
                        &self.scratch.mlp_gate,
                    )?;
                    self.encode_linear_maybe_f16(
                        enc,
                        1,
                        inter,
                        h,
                        &rm.up_proj,
                        false,
                        &self.scratch.normed,
                        &self.scratch.mlp_up,
                    )?;
                    encode_swiglu(
                        enc,
                        &self.scratch.mlp_gate,
                        &self.scratch.mlp_up,
                        &self.scratch.mlp_gate,
                        1,
                        inter,
                    )
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                    self.encode_linear_maybe_f16(
                        enc,
                        1,
                        h,
                        inter,
                        &rm.down_proj,
                        false,
                        &self.scratch.mlp_gate,
                        &self.scratch.sub_out,
                    )?;
                }
            } else {
                let fused_ggml_gate_up = if mlp_input_is_f16 && rows <= 8 {
                    match (rm.gate_proj.as_ggml_weight(), rm.up_proj.as_ggml_weight()) {
                        (Some(g), Some(u))
                            if supports_ggml_gate_up_swiglu_pair(g.format, u.format)
                                && g.format.block_elems() == 256
                                && u.format.block_elems() == 256 =>
                        {
                            encode_ggml_gate_up_swiglu_f16(
                                enc,
                                GgmlLinearShape::new(g.format, rows, inter, h)?,
                                &self.scratch.linear_act,
                                g,
                                u,
                                &self.scratch.mlp_gate,
                                GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
                                0.0,
                            )?;
                            true
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !fused_ggml_gate_up {
                    self.encode_linear_maybe_f16(
                        enc,
                        rows,
                        inter,
                        h,
                        &rm.gate_proj,
                        mlp_input_is_f16,
                        &self.scratch.normed,
                        &self.scratch.mlp_gate,
                    )?;
                    self.encode_linear_maybe_f16(
                        enc,
                        rows,
                        inter,
                        h,
                        &rm.up_proj,
                        mlp_input_is_f16,
                        &self.scratch.normed,
                        &self.scratch.mlp_up,
                    )?;
                    encode_swiglu(
                        enc,
                        &self.scratch.mlp_gate,
                        &self.scratch.mlp_up,
                        &self.scratch.mlp_gate,
                        rows,
                        inter,
                    )
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                }
                self.encode_linear_maybe_f16(
                    enc,
                    rows,
                    h,
                    inter,
                    &rm.down_proj,
                    false,
                    &self.scratch.mlp_gate,
                    &self.scratch.sub_out,
                )?;
            }
            let _ = ls;
        }

        if let Some(next_layer) = self.layers.get(layer_idx + 1) {
            if next_layer.qkvg.accepts_raw_f16(enc, rows) {
                encode_rmsnorm_post_add_prenorm_to_f16_f32(
                    enc,
                    &self.scratch.residual_x,
                    &self.scratch.sub_out,
                    &layer.post_feedforward_layernorm,
                    &next_layer.input_layernorm,
                    &self.scratch.linear_act,
                    h,
                    rows,
                    raw_f16_padded_rows(rows),
                    tc.post_norm_eps,
                    tc.rms_norm_eps,
                )?;
            } else {
                encode_rmsnorm_post_add_prenorm_f32(
                    enc,
                    &self.scratch.residual_x,
                    &self.scratch.sub_out,
                    &layer.post_feedforward_layernorm,
                    &next_layer.input_layernorm,
                    &self.scratch.normed,
                    h,
                    rows,
                    tc.post_norm_eps,
                    tc.rms_norm_eps,
                )?;
            }
        } else {
            encode_rmsnorm_post_add_f32(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_feedforward_layernorm,
                h,
                rows,
                tc.post_norm_eps,
            )?;
        }

        self.encode_capture_if_requested(enc, layer_idx, rows, capture)
    }

    fn encode_capture_if_requested(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        rows: usize,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<(), GpuError> {
        let Some(cap) = capture else {
            return Ok(());
        };
        let Some(slot_idx) = cap.slot_index(layer_idx) else {
            return Ok(());
        };
        let elems = rows * cap.hidden_size;
        let shape = StateCodecShape::packed_bf16(1, elems)?;
        // Round post-layer residual hidden state to IEEE BF16 RNE as stored, writing back to FP32 slot.
        encode_state_codec_f32_to_bf16(
            enc,
            shape,
            &self.scratch.residual_x,
            0,
            &cap.bf16_staging,
            0,
        )?;
        encode_state_codec_bf16_to_f32(enc, shape, &cap.bf16_staging, 0, &cap.slots[slot_idx], 0)
    }

    fn encode_final_logits(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        logit_mode: LogitMode,
    ) -> Result<(usize, Option<Buffer>), GpuError> {
        let tc = &self.config.text_config;
        let (norm_src, out_rows) = match logit_mode {
            LogitMode::None => return Ok((0, None)),
            LogitMode::AllTokens => (self.scratch.residual_x.clone(), rows),
            LogitMode::LastToken => {
                let row_bytes = tc.hidden_size * size_of::<f32>();
                let last_offset = (rows - 1) * row_bytes;
                let view =
                    self.device
                        .buffer_view(&self.scratch.residual_x, last_offset, row_bytes)?;
                (view, 1)
            }
        };
        let (logits_raw, logits_out) = self
            .scratch
            .ensure_logits(&self.device, out_rows * tc.vocab_size * size_of::<f32>())?;

        // Final norm is ALWAYS unshifted (`model.language_model.norm.weight`, `eps = 1e-5`).
        if weight_accepts_raw_f16(enc, &self.lm_head, out_rows) {
            let padded_rows = raw_f16_padded_rows(out_rows);
            encode_rmsnorm_to_f16(
                enc,
                &norm_src,
                &self.final_norm,
                &self.scratch.linear_act,
                tc.hidden_size,
                out_rows,
                padded_rows,
                tc.rms_norm_eps,
            )?;
            self.encode_linear_maybe_f16(
                enc,
                out_rows,
                tc.vocab_size,
                tc.hidden_size,
                &self.lm_head,
                true,
                &self.scratch.normed,
                &logits_raw,
            )?;
        } else {
            encode_rmsnorm(
                enc,
                &norm_src,
                &self.final_norm,
                &self.scratch.normed,
                tc.hidden_size,
                out_rows,
                tc.rms_norm_eps,
            )?;
            self.encode_linear_maybe_f16(
                enc,
                out_rows,
                tc.vocab_size,
                tc.hidden_size,
                &self.lm_head,
                false,
                &self.scratch.normed,
                &logits_raw,
            )?;
        }
        encode_logit_scale_softcap_f32(
            enc,
            &logits_raw,
            &logits_out,
            out_rows * tc.vocab_size,
            tc.output_multiplier,
            tc.final_logit_softcapping,
        )?;
        Ok((out_rows, Some(logits_out)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MlpInputMode {
    F32,
    RawF16,
    MxuI8G64,
    MxuF16G64,
}

impl AneFfnHost for MuseGlimmerModel {
    fn device(&self) -> &Device {
        &self.device
    }

    fn activation_format(&self) -> ActivationFormat {
        self.options.activation_format
    }

    fn ffn_dimensions(&self) -> (usize, usize) {
        (
            self.config.text_config.hidden_size,
            self.config.text_config.intermediate_size,
        )
    }

    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn ane_ffn_layer_weights(&self) -> Vec<Option<AneFfnLayerWeights>> {
        self.layers
            .iter()
            .map(|layer| {
                let rm = layer.mlp.row_major.as_ref()?;
                Some(AneFfnLayerWeights {
                    gate: rm.gate_proj.as_ane_q4_triple()?,
                    up: rm.up_proj.as_ane_q4_triple()?,
                    down: rm.down_proj.as_ane_q4_triple()?,
                })
            })
            .collect()
    }

    fn prefill_block_rows_limit(&self) -> usize {
        self.options.max_batch_tokens
    }

    fn install_ane_ffn(&mut self, executor: SharedExecutor) {
        self.ane_ffn = Some(executor);
    }
}

// ---------------------------------------------------------------------------
// Independent FP64 CPU Reference Oracle & Negative-Control Harness
// ---------------------------------------------------------------------------

/// Optional deliberate fault injection for negative-control parity verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OracleFaultMode {
    /// Exact upstream `modeling_muse_glimmer.py` math.
    #[default]
    Exact,
    /// Negative control: omit `output_multiplier` before softcap.
    DropOutputMultiplier,
    /// Negative control: omit `final_logit_softcapping`.
    DropSoftcap,
    /// Negative control: apply softcap BEFORE `output_multiplier` (swapped order).
    SwapMultiplierSoftcap,
    /// Negative control: erroneously add `+1.0` to final `model.language_model.norm.weight`.
    ShiftFinalNorm,
    /// Negative control: erroneously multiply K by `qk_scale_factor` too.
    ScaleKeyWithQkFactor,
    /// Negative control: use the wrong RoPE convention (NeoX on GGUF `NORM`, or `NORM` on HF NeoX).
    WrongRopeConventionOnGguf,
}

/// Numerical parity summary comparing two full-vocabulary logit distributions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitComparison {
    pub max_abs_diff: f64,
    pub kl_divergence: f64,
    pub ref_argmax: usize,
    pub cand_argmax: usize,
    pub greedy_match: bool,
}

/// Compare candidate logits against reference logits (full-vocab `max-abs`,
/// `D_KL(p_ref || p_cand)` in FP64, and greedy argmax match).
pub fn compare_logits(reference: &[f32], candidate: &[f32]) -> LogitComparison {
    assert_eq!(reference.len(), candidate.len(), "logit length mismatch");
    let mut max_abs_diff = 0.0f64;
    let mut ref_argmax = 0usize;
    let mut cand_argmax = 0usize;
    let mut ref_max = f64::NEG_INFINITY;
    let mut cand_max = f64::NEG_INFINITY;
    for (i, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
        let rf = f64::from(r);
        let cf = f64::from(c);
        let d = (rf - cf).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
        if rf > ref_max {
            ref_max = rf;
            ref_argmax = i;
        }
        if cf > cand_max {
            cand_max = cf;
            cand_argmax = i;
        }
    }
    let ref_z: f64 = reference
        .iter()
        .map(|&r| (f64::from(r) - ref_max).exp())
        .sum();
    let cand_z: f64 = candidate
        .iter()
        .map(|&c| (f64::from(c) - cand_max).exp())
        .sum();
    let log_ref_z = ref_max + ref_z.ln();
    let log_cand_z = cand_max + cand_z.ln();
    let mut kl = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let log_p = f64::from(r) - log_ref_z;
        let log_q = f64::from(c) - log_cand_z;
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    LogitComparison {
        max_abs_diff,
        kl_divergence: kl.max(0.0),
        ref_argmax,
        cand_argmax,
        greedy_match: ref_argmax == cand_argmax,
    }
}

struct CpuLayerWeights {
    layer_type: MuseGlimmerLayerType,
    rope_theta: f64,
    input_ln: Vec<f64>,
    post_attn_ln: Vec<f64>,
    pre_ffn_ln: Vec<f64>,
    post_ffn_ln: Vec<f64>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    o_proj: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
}

/// Exact FP64 CPU reference implementation of `modeling_muse_glimmer.py`.
pub struct MuseGlimmerCpuModel {
    pub config: MuseGlimmerConfig,
    embed_tokens: Vec<f32>,
    layers: Vec<CpuLayerWeights>,
    final_norm: Vec<f64>,
    lm_head: Vec<f32>,
    pub round_qk_bf16: bool,
    pub use_gguf_norm_rope: bool,
    pub fault_mode: OracleFaultMode,
}

/// KV cache for [`MuseGlimmerCpuModel`].
#[derive(Debug, Clone)]
pub struct MuseGlimmerCpuCache {
    pub seq_len: usize,
    k_layers: Vec<Vec<f64>>,
    v_layers: Vec<Vec<f64>>,
}

/// Per-forward output from [`MuseGlimmerCpuModel::forward`].
#[derive(Debug, Clone)]
pub struct MuseGlimmerCpuOutput {
    /// Post-multiplier + post-softcap logits (`[rows, vocab_size]`).
    pub logits: Vec<f32>,
    /// Post-layer residual hidden states (`[num_layers][rows * hidden_size]`).
    pub layer_hidden_states: Vec<Vec<f32>>,
}

impl MuseGlimmerCpuModel {
    /// Load an exact FP64 CPU reference model directly from a checkpoint directory.
    pub fn open(dir: &Path) -> Result<Self, MuseGlimmerModelError> {
        let config = MuseGlimmerConfig::from_dir(dir)?;
        let weights = MuseGlimmerWeights::open_dir(dir)?;
        let tc = &config.text_config;
        let layer_shift = f64::from(config.layer_norm_weight_centering().load_shift());

        let embed_tokens = read_linear_f32(
            &weights,
            &weights.text_key("embed_tokens"),
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let lm_head = read_linear_f32(
            &weights,
            &format!("{}lm_head", weights.prefixes.lm_head),
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let final_norm: Vec<f64> = weights
            .read_tensor_f32(&weights.text_key("norm.weight"))?
            .into_iter()
            .map(f64::from)
            .collect();

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let p = weights.text_key(&format!("layers.{i}."));
            let read_ln = |suffix: &str| -> Result<Vec<f64>, MuseGlimmerWeightError> {
                Ok(weights
                    .read_tensor_f32(&format!("{p}{suffix}"))?
                    .into_iter()
                    .map(|v| f64::from(v) + layer_shift)
                    .collect())
            };
            layers.push(CpuLayerWeights {
                layer_type: tc.layer_types[i],
                rope_theta: f64::from(tc.layer_rope_theta[i]),
                input_ln: read_ln("input_layernorm.weight")?,
                post_attn_ln: read_ln("post_attention_layernorm.weight")?,
                pre_ffn_ln: read_ln("pre_feedforward_layernorm.weight")?,
                post_ffn_ln: read_ln("post_feedforward_layernorm.weight")?,
                q_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.q_proj"),
                    tc.q_dim(),
                    tc.hidden_size,
                )?,
                k_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.k_proj"),
                    tc.kv_dim(),
                    tc.hidden_size,
                )?,
                v_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.v_proj"),
                    tc.kv_dim(),
                    tc.hidden_size,
                )?,
                gate_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.gate_proj"),
                    tc.q_dim(),
                    tc.hidden_size,
                )?,
                o_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.o_proj"),
                    tc.hidden_size,
                    tc.q_dim(),
                )?,
                mlp_gate: read_linear_f32(
                    &weights,
                    &format!("{p}mlp.gate_proj"),
                    tc.intermediate_size,
                    tc.hidden_size,
                )?,
                mlp_up: read_linear_f32(
                    &weights,
                    &format!("{p}mlp.up_proj"),
                    tc.intermediate_size,
                    tc.hidden_size,
                )?,
                mlp_down: read_linear_f32(
                    &weights,
                    &format!("{p}mlp.down_proj"),
                    tc.hidden_size,
                    tc.intermediate_size,
                )?,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            round_qk_bf16: true,
            use_gguf_norm_rope: false,
            fault_mode: OracleFaultMode::Exact,
        })
    }

    /// Load an exact FP64 CPU reference model directly from a `muse-glimmer`
    /// GGUF v3 backbone checkpoint (single file or sharded directory).
    pub fn open_gguf(path: &Path) -> Result<Self, MuseGlimmerModelError> {
        let gguf_weights = MuseGlimmerGgufWeights::open(path)?;
        let mut config = gguf_weights.config().clone();
        let shards = gguf_weights.shards();
        let mapped_shards: Vec<MappedShard> = shards
            .backbone_shards()
            .iter()
            .map(|s| {
                let p = s.path.as_deref().ok_or_else(|| {
                    MuseGlimmerModelError::InvalidInput(
                        "GGUF shard has no backing file path".into(),
                    )
                })?;
                MappedShard::open(p)
                    .map_err(MuseGlimmerWeightError::from)
                    .map_err(MuseGlimmerModelError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let read_matrix =
            |name: &str, out_f: usize, in_f: usize| -> Result<Vec<f32>, MuseGlimmerWeightError> {
                let t = shards
                    .tensor(name)
                    .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))?;
                let byte_len = usize::try_from(t.info.byte_len).map_err(|_| {
                    MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "tensor '{name}' byte_len overflow"
                    ))
                })?;
                let raw = mapped_shards[t.shard_index]
                    .slice(t.info.data_offset, byte_len)
                    .map_err(MuseGlimmerWeightError::from)?;
                dequantize_ggml_matrix_to_f32(t.info.ggml_type, raw, out_f, in_f).map_err(|msg| {
                    MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "CPU oracle dequant failed for '{name}': {msg}"
                    ))
                })
            };

        let read_norm = |name: &str,
                         expected_len: usize,
                         class: GgufNormClass|
         -> Result<Vec<f64>, MuseGlimmerWeightError> {
            let t = shards
                .tensor(name)
                .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))?;
            let vals = decode_gguf_1d_f32_from_shard(
                &mapped_shards[t.shard_index],
                name,
                t.info.ggml_type,
                t.info.data_offset,
                t.info.byte_len,
                expected_len,
            )?;
            validate_gguf_norm_values(name, class, &vals)?;
            Ok(vals.into_iter().map(f64::from).collect())
        };

        let tc = &config.text_config;
        let embed_tokens = read_matrix("token_embd.weight", tc.vocab_size, tc.hidden_size)?;
        let lm_head = read_matrix("output.weight", tc.vocab_size, tc.hidden_size)?;
        let final_norm = read_norm(
            "output_norm.weight",
            tc.hidden_size,
            GgufNormClass::SignedHighMagnitude,
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut extracted_q_scale: Option<f32> = None;
        for i in 0..tc.num_hidden_layers {
            let input_ln = read_norm(
                &format!("blk.{i}.attn_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;
            let post_attn_ln = read_norm(
                &format!("blk.{i}.post_attention_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;
            let pre_ffn_ln = read_norm(
                &format!("blk.{i}.ffn_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;
            let post_ffn_ln = read_norm(
                &format!("blk.{i}.post_ffw_norm.weight"),
                tc.hidden_size,
                GgufNormClass::UnitScalePositive,
            )?;

            let q_norm = read_norm(
                &format!("blk.{i}.attn_q_norm.weight"),
                tc.head_dim,
                GgufNormClass::UnitScalePositive,
            )?;
            let q_scale = q_norm[0] as f32;
            if let Some(prev) = extracted_q_scale {
                if (q_scale - prev).abs() > 1e-3 {
                    return Err(MuseGlimmerWeightError::InvalidNormStatistics {
                        tensor: format!("blk.{i}.attn_q_norm.weight"),
                        class: "UnitScalePositive",
                        detail: format!("scale {q_scale:.4} differs from layer 0 {prev:.4}"),
                    }
                    .into());
                }
            } else {
                extracted_q_scale = Some(q_scale);
            }
            let k_norm = read_norm(
                &format!("blk.{i}.attn_k_norm.weight"),
                tc.head_dim,
                GgufNormClass::UnitScalePositive,
            )?;
            for (idx, &v) in k_norm.iter().enumerate() {
                if (v - 1.0).abs() > 1e-3 {
                    return Err(MuseGlimmerWeightError::InvalidNormStatistics {
                        tensor: format!("blk.{i}.attn_k_norm.weight"),
                        class: "UnitScalePositive",
                        detail: format!("element [{idx}] = {v:.5} (expected uniform 1.0)"),
                    }
                    .into());
                }
            }

            layers.push(CpuLayerWeights {
                layer_type: tc.layer_types[i],
                rope_theta: f64::from(tc.layer_rope_theta[i]),
                input_ln,
                post_attn_ln,
                pre_ffn_ln,
                post_ffn_ln,
                q_proj: read_matrix(
                    &format!("blk.{i}.attn_q.weight"),
                    tc.q_dim(),
                    tc.hidden_size,
                )?,
                k_proj: read_matrix(
                    &format!("blk.{i}.attn_k.weight"),
                    tc.kv_dim(),
                    tc.hidden_size,
                )?,
                v_proj: read_matrix(
                    &format!("blk.{i}.attn_v.weight"),
                    tc.kv_dim(),
                    tc.hidden_size,
                )?,
                gate_proj: read_matrix(
                    &format!("blk.{i}.attn_gate.weight"),
                    tc.q_dim(),
                    tc.hidden_size,
                )?,
                o_proj: read_matrix(
                    &format!("blk.{i}.attn_output.weight"),
                    tc.hidden_size,
                    tc.q_dim(),
                )?,
                mlp_gate: read_matrix(
                    &format!("blk.{i}.ffn_gate.weight"),
                    tc.intermediate_size,
                    tc.hidden_size,
                )?,
                mlp_up: read_matrix(
                    &format!("blk.{i}.ffn_up.weight"),
                    tc.intermediate_size,
                    tc.hidden_size,
                )?,
                mlp_down: read_matrix(
                    &format!("blk.{i}.ffn_down.weight"),
                    tc.hidden_size,
                    tc.intermediate_size,
                )?,
            });
        }

        if let Some(q_scale) = extracted_q_scale {
            config.text_config.qk_scale_factor = q_scale;
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            round_qk_bf16: true,
            use_gguf_norm_rope: true,
            fault_mode: OracleFaultMode::Exact,
        })
    }

    pub fn new_cache(&self) -> MuseGlimmerCpuCache {
        let n = self.config.text_config.num_hidden_layers;
        MuseGlimmerCpuCache {
            seq_len: 0,
            k_layers: vec![Vec::new(); n],
            v_layers: vec![Vec::new(); n],
        }
    }

    /// Run exact FP64 forward pass over `token_ids` (plus optional raw `vision_projection` rows).
    pub fn forward(
        &self,
        cache: &mut MuseGlimmerCpuCache,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
    ) -> MuseGlimmerCpuOutput {
        let tc = &self.config.text_config;
        let rows = token_ids.len();
        let h = tc.hidden_size;
        let start_pos = cache.seq_len;

        // 1. Raw embed lookup + optional vision scatter + single weightless token RMSNorm.
        let mut x = vec![0.0f64; rows * h];
        for (r, &tid) in token_ids.iter().enumerate() {
            assert!(
                (tid as usize) < tc.vocab_size,
                "MuseGlimmerCpuModel::forward token id {tid} out of range for vocab_size {}",
                tc.vocab_size
            );
            let src = &self.embed_tokens[tid as usize * h..(tid as usize + 1) * h];
            for d in 0..h {
                x[r * h + d] = f64::from(src[d]);
            }
        }
        if let Some(vis) = vision {
            for (v_idx, &row_pos) in vis.token_positions.iter().enumerate() {
                let src = &vis.embeddings[v_idx * h..(v_idx + 1) * h];
                for d in 0..h {
                    x[row_pos * h + d] = f64::from(src[d]);
                }
            }
        }
        for r in 0..rows {
            let mut normed = vec![0.0f64; h];
            rms_norm_f64(
                &x[r * h..(r + 1) * h],
                None,
                f64::from(tc.rms_norm_eps),
                &mut normed,
            )
            .expect("valid rms_norm_f64");
            x[r * h..(r + 1) * h].copy_from_slice(&normed);
        }

        let mut layer_hidden_states = Vec::with_capacity(self.layers.len());
        let eps = f64::from(tc.rms_norm_eps);
        let post_eps = f64::from(tc.post_norm_eps);
        let qk_scale = f64::from(tc.qk_scale_factor);
        let k_scale = if self.fault_mode == OracleFaultMode::ScaleKeyWithQkFactor {
            qk_scale
        } else {
            1.0
        };
        let sdpa_scale = 1.0 / (tc.head_dim as f64).sqrt();

        for (li, layer) in self.layers.iter().enumerate() {
            let mut n_in = vec![0.0f64; rows * h];
            for r in 0..rows {
                rms_norm_f64(
                    &x[r * h..(r + 1) * h],
                    Some(&layer.input_ln),
                    eps,
                    &mut n_in[r * h..(r + 1) * h],
                )
                .expect("input_ln");
            }

            let mut q = cpu_matmul_nt(&n_in, &layer.q_proj, rows, tc.q_dim(), h);
            let mut k = cpu_matmul_nt(&n_in, &layer.k_proj, rows, tc.kv_dim(), h);
            let v = cpu_matmul_nt(&n_in, &layer.v_proj, rows, tc.kv_dim(), h);
            let gate = cpu_matmul_nt(&n_in, &layer.gate_proj, rows, tc.q_dim(), h);

            let use_rope = layer.layer_type == MuseGlimmerLayerType::SlidingAttention;
            let interleaved_rope = if self.fault_mode == OracleFaultMode::WrongRopeConventionOnGguf
            {
                !self.use_gguf_norm_rope
            } else {
                self.use_gguf_norm_rope
            };
            // Weightless per-head QK RMSNorm + Q-only qk_scale_factor + optional BF16 RNE + RoPE (NeoX or NORM).
            for r in 0..rows {
                let pos = (start_pos + r) as f64;
                for qh in 0..tc.num_attention_heads {
                    let off = r * tc.q_dim() + qh * tc.head_dim;
                    cpu_head_unit_norm_scale_rope(
                        &mut q[off..off + tc.head_dim],
                        eps,
                        qk_scale,
                        use_rope,
                        interleaved_rope,
                        layer.rope_theta,
                        pos,
                        self.round_qk_bf16,
                    );
                }
                for kh in 0..tc.num_key_value_heads {
                    let off = r * tc.kv_dim() + kh * tc.head_dim;
                    cpu_head_unit_norm_scale_rope(
                        &mut k[off..off + tc.head_dim],
                        eps,
                        k_scale,
                        use_rope,
                        interleaved_rope,
                        layer.rope_theta,
                        pos,
                        self.round_qk_bf16,
                    );
                }
            }

            cache.k_layers[li].extend_from_slice(&k);
            cache.v_layers[li].extend_from_slice(&v);

            let mut attn_out = vec![0.0f64; rows * tc.q_dim()];
            let gqa = tc.gqa_group_size();
            for r in 0..rows {
                let q_pos = start_pos + r;
                let k_lo = match layer.layer_type {
                    MuseGlimmerLayerType::SlidingAttention => {
                        (q_pos + 1).saturating_sub(tc.sliding_window)
                    }
                    MuseGlimmerLayerType::FullAttention => 0,
                };
                let k_hi = q_pos + 1;
                for qh in 0..tc.num_attention_heads {
                    let kh = qh / gqa;
                    let q_slice = &q[r * tc.q_dim() + qh * tc.head_dim
                        ..r * tc.q_dim() + (qh + 1) * tc.head_dim];
                    let mut scores = Vec::with_capacity(k_hi - k_lo);
                    let mut max_s = f64::NEG_INFINITY;
                    for kp in k_lo..k_hi {
                        let k_off = kp * tc.kv_dim() + kh * tc.head_dim;
                        let k_slice = &cache.k_layers[li][k_off..k_off + tc.head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..tc.head_dim {
                            dot += q_slice[d] * k_slice[d];
                        }
                        let s = dot * sdpa_scale;
                        scores.push(s);
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let o_off = r * tc.q_dim() + qh * tc.head_dim;
                    for d in 0..tc.head_dim {
                        let mut acc = 0.0f64;
                        for (idx, kp) in (k_lo..k_hi).enumerate() {
                            let v_off = kp * tc.kv_dim() + kh * tc.head_dim;
                            acc += (scores[idx] / denom) * cache.v_layers[li][v_off + d];
                        }
                        let g_sig = 1.0 / (1.0 + (-gate[o_off + d]).exp());
                        attn_out[o_off + d] = acc * g_sig;
                    }
                }
            }

            let o_proj_out = cpu_matmul_nt(&attn_out, &layer.o_proj, rows, h, tc.q_dim());
            for r in 0..rows {
                let mut post = vec![0.0f64; h];
                rms_norm_f64(
                    &o_proj_out[r * h..(r + 1) * h],
                    Some(&layer.post_attn_ln),
                    post_eps,
                    &mut post,
                )
                .expect("post_attn_ln");
                for d in 0..h {
                    x[r * h + d] += post[d];
                }
            }

            // MLP (SwiGLU) + sandwich post-FFN norm.
            let mut n_ffn = vec![0.0f64; rows * h];
            for r in 0..rows {
                rms_norm_f64(
                    &x[r * h..(r + 1) * h],
                    Some(&layer.pre_ffn_ln),
                    eps,
                    &mut n_ffn[r * h..(r + 1) * h],
                )
                .expect("pre_ffn_ln");
            }
            let mg = cpu_matmul_nt(&n_ffn, &layer.mlp_gate, rows, tc.intermediate_size, h);
            let mu = cpu_matmul_nt(&n_ffn, &layer.mlp_up, rows, tc.intermediate_size, h);
            let mut swiglu = vec![0.0f64; rows * tc.intermediate_size];
            for i in 0..swiglu.len() {
                let silu = mg[i] / (1.0 + (-mg[i]).exp());
                swiglu[i] = silu * mu[i];
            }
            let md = cpu_matmul_nt(&swiglu, &layer.mlp_down, rows, h, tc.intermediate_size);
            for r in 0..rows {
                let mut post = vec![0.0f64; h];
                rms_norm_f64(
                    &md[r * h..(r + 1) * h],
                    Some(&layer.post_ffn_ln),
                    post_eps,
                    &mut post,
                )
                .expect("post_ffn_ln");
                for d in 0..h {
                    x[r * h + d] += post[d];
                }
            }

            layer_hidden_states.push(x.iter().map(|&v| v as f32).collect());
        }

        cache.seq_len = start_pos + rows;

        // Final norm (ALWAYS unshifted unless fault_mode == ShiftFinalNorm) + lm_head + scale + softcap.
        let final_w: Vec<f64> = if self.fault_mode == OracleFaultMode::ShiftFinalNorm {
            self.final_norm.iter().map(|&w| w + 1.0).collect()
        } else {
            self.final_norm.clone()
        };
        let mut normed_final = vec![0.0f64; rows * h];
        for r in 0..rows {
            rms_norm_f64(
                &x[r * h..(r + 1) * h],
                Some(&final_w),
                eps,
                &mut normed_final[r * h..(r + 1) * h],
            )
            .expect("final_norm");
        }
        let raw_logits = cpu_matmul_nt(&normed_final, &self.lm_head, rows, tc.vocab_size, h);
        let mult = f64::from(tc.output_multiplier);
        let cap = f64::from(tc.final_logit_softcapping);
        let logits: Vec<f32> = raw_logits
            .into_iter()
            .map(|l| {
                let v = match self.fault_mode {
                    OracleFaultMode::Exact
                    | OracleFaultMode::ShiftFinalNorm
                    | OracleFaultMode::ScaleKeyWithQkFactor
                    | OracleFaultMode::WrongRopeConventionOnGguf => cap * ((l * mult) / cap).tanh(),
                    OracleFaultMode::DropOutputMultiplier => cap * (l / cap).tanh(),
                    OracleFaultMode::DropSoftcap => l * mult,
                    OracleFaultMode::SwapMultiplierSoftcap => (cap * (l / cap).tanh()) * mult,
                };
                v as f32
            })
            .collect();

        MuseGlimmerCpuOutput {
            logits,
            layer_hidden_states,
        }
    }
}

fn read_linear_f32(
    weights: &MuseGlimmerWeights,
    stem: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, MuseGlimmerWeightError> {
    let fmt = weights.detect_linear_format(stem, out_features, in_features)?;
    match fmt {
        WeightFormat::Bf16 | WeightFormat::F32 => {
            weights.read_tensor_f32(&format!("{stem}.weight"))
        }
        WeightFormat::Q4G64 | WeightFormat::Q5G64 | WeightFormat::Q6G64 | WeightFormat::Q8G64 => {
            let bits = match fmt {
                WeightFormat::Q4G64 => QuantBits::Q4,
                WeightFormat::Q5G64 => QuantBits::Q5,
                WeightFormat::Q6G64 => QuantBits::Q6,
                WeightFormat::Q8G64 => QuantBits::Q8,
                _ => unreachable!(),
            };
            let packed = weights.read_tensor_bytes(&format!("{stem}.weight"))?;
            let scales = weights.read_tensor_f32(&format!("{stem}.scales"))?;
            let biases = weights.read_tensor_f32(&format!("{stem}.biases"))?;
            dequantize_affine_g64_to_f32(bits, &packed, &scales, &biases, out_features, in_features)
        }
        other => Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
            "unsupported CPU oracle format {other:?} for '{stem}'"
        ))),
    }
}

fn cpu_matmul_nt(x: &[f64], w: &[f32], rows: usize, out_f: usize, in_f: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f64;
            for c in 0..in_f {
                acc += xr[c] * f64::from(wr[c]);
            }
            out[r * out_f + o] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_head_unit_norm_scale_rope(
    head: &mut [f64],
    eps: f64,
    scale: f64,
    use_rope: bool,
    interleaved_rope: bool,
    theta: f64,
    pos: f64,
    round_bf16: bool,
) {
    let d = head.len();
    let mean_sq = head.iter().map(|&v| v * v).sum::<f64>() / (d as f64);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for v in head.iter_mut() {
        let mut x = *v * inv * scale;
        if round_bf16 {
            x = f64::from(round_f32_to_bf16_f32(x as f32));
        }
        *v = x;
    }
    if use_rope && theta > 0.0 {
        let half = d / 2;
        for i in 0..half {
            let inv_freq = theta.powf(-2.0 * (i as f64) / (d as f64));
            let angle = pos * inv_freq;
            let c = angle.cos();
            let s = angle.sin();
            if interleaved_rope {
                let x0 = head[2 * i];
                let x1 = head[2 * i + 1];
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            } else {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

/// Pure helper used in `eps = 1e-8` stability tests to demonstrate why FP16
/// variance accumulation underflows whereas FP32 stays stable.
pub fn rms_norm_fp16_accum_negative_control(x: &[f32], eps: f32) -> Vec<f32> {
    // Emulate IEEE FP16 max-subnormal/normal flush (~6.1e-5 min normal, ~5.96e-8 min subnormal):
    // quantizing `eps = 1e-8` to FP16 rounds `1e-8` to exact `0.0`!
    let eps_fp16 = if eps < 5.96e-8 { 0.0f32 } else { eps };
    let mean_sq: f32 = x
        .iter()
        .map(|&v| {
            let s = v * v;
            if s < 5.96e-8 {
                0.0
            } else {
                s
            }
        })
        .sum::<f32>()
        / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps_fp16).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

// Re-export Dtype in tests/helpers if needed.
#[allow(dead_code)]
fn _check_dtype_linked(_: Dtype) {}

/// Initial split-attention scratch capacity (`split_partial` / `split_meta`)
/// allocated up front before on-demand growth via `ensure_split_attn`.
const INIT_SPLIT_ATTN_SLOTS: usize = 32;

/// Extra bytes that lazy `logits_raw` + `logits_out` buffers can grow beyond
/// their initial 1-row allocation when `ensure_logits` is called for up to
/// `max_rows` tokens.
fn worst_case_logits_growth_bytes(max_rows: usize, vocab_size: usize) -> usize {
    max_rows
        .saturating_sub(1)
        .saturating_mul(vocab_size)
        .saturating_mul(2 * size_of::<f32>())
}

/// Extra bytes that lazy `split_partial` + `split_meta` buffers can grow
/// beyond their initial `INIT_SPLIT_ATTN_SLOTS` allocation across single-row
/// and batched Split-KV decode (`<= MAX_TENSOR_INT8_ATTENTION_SPLITS` per row),
/// multi-row global split attention, and SWA causal/tree split attention
/// (`tiles = sliding_window.div_ceil(32)`), including `ensure_split_attn`'s
/// next-power-of-two capacity rounding.
fn worst_case_split_attn_growth_bytes(
    max_rows: usize,
    q_dim: usize,
    num_attention_heads: usize,
    head_dim: usize,
    sliding_window: usize,
) -> usize {
    let global_multirow_cap = if head_dim == 256 {
        MAX_TENSOR_INT8_ATTENTION_SPLITS
    } else {
        INIT_SPLIT_ATTN_SLOTS
    };
    let swa_multirow_cap = SWA_RING_MAX_SPLITS.min(sliding_window.div_ceil(32));
    // Batched Apple10 decode-split can reach `MAX_TENSOR_INT8_ATTENTION_SPLITS`
    // splits per row regardless of `head_dim`.
    let per_row_splits = global_multirow_cap
        .max(swa_multirow_cap)
        .max(MAX_TENSOR_INT8_ATTENTION_SPLITS);
    let peak_slots = per_row_splits
        .saturating_mul(max_rows)
        .max(MAX_TENSOR_INT8_ATTENTION_SPLITS);
    let init_partial = INIT_SPLIT_ATTN_SLOTS
        .saturating_mul(q_dim)
        .saturating_mul(size_of::<f32>());
    let init_meta = INIT_SPLIT_ATTN_SLOTS
        .saturating_mul(num_attention_heads)
        .saturating_mul(2 * size_of::<f32>());
    let peak_partial_need = peak_slots
        .saturating_mul(q_dim)
        .saturating_mul(size_of::<f32>());
    let peak_meta_need = peak_slots
        .saturating_mul(num_attention_heads)
        .saturating_mul(2 * size_of::<f32>());
    let peak_partial = peak_partial_need
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX);
    let peak_meta = peak_meta_need
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX);
    peak_partial
        .saturating_sub(init_partial)
        .saturating_add(peak_meta.saturating_sub(init_meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worst_case_logits_growth_accounts_for_both_logit_buffers() {
        assert_eq!(worst_case_logits_growth_bytes(0, 201_216), 0);
        assert_eq!(worst_case_logits_growth_bytes(1, 201_216), 0);
        assert_eq!(
            worst_case_logits_growth_bytes(1024, 201_216),
            1023 * 201_216 * 2 * size_of::<f32>()
        );
        assert_eq!(
            worst_case_logits_growth_bytes(usize::MAX, 201_216),
            usize::MAX
        );
    }

    #[test]
    fn worst_case_split_attn_growth_accounts_for_decode_and_multirow_splits() {
        let init_partial = INIT_SPLIT_ATTN_SLOTS * 4096 * size_of::<f32>();
        let init_meta = INIT_SPLIT_ATTN_SLOTS * 32 * 2 * size_of::<f32>();

        // Single-row decode grows up to MAX_TENSOR_INT8_ATTENTION_SPLITS (128).
        let peak_p1 =
            (MAX_TENSOR_INT8_ATTENTION_SPLITS * 4096 * size_of::<f32>()).next_power_of_two();
        let peak_m1 =
            (MAX_TENSOR_INT8_ATTENTION_SPLITS * 32 * 2 * size_of::<f32>()).next_power_of_two();
        assert_eq!(
            worst_case_split_attn_growth_bytes(1, 4096, 32, 128, 2048),
            (peak_p1 - init_partial) + (peak_m1 - init_meta)
        );

        // Multi-row batched decode-split can reach 128 splits per row + power-of-two rounding.
        let peak_p_batch =
            (MAX_TENSOR_INT8_ATTENTION_SPLITS * 1024 * 4096 * size_of::<f32>()).next_power_of_two();
        let peak_m_batch = (MAX_TENSOR_INT8_ATTENTION_SPLITS * 1024 * 32 * 2 * size_of::<f32>())
            .next_power_of_two();
        assert_eq!(
            worst_case_split_attn_growth_bytes(1024, 4096, 32, 128, 2048),
            (peak_p_batch - init_partial) + (peak_m_batch - init_meta)
        );

        // Non-power-of-two row count rounds up to next power of two.
        let peak_p3 =
            (MAX_TENSOR_INT8_ATTENTION_SPLITS * 3 * 4096 * size_of::<f32>()).next_power_of_two();
        let peak_m3 =
            (MAX_TENSOR_INT8_ATTENTION_SPLITS * 3 * 32 * 2 * size_of::<f32>()).next_power_of_two();
        assert_eq!(
            worst_case_split_attn_growth_bytes(3, 4096, 32, 128, 2048),
            (peak_p3 - init_partial) + (peak_m3 - init_meta)
        );

        assert_eq!(
            worst_case_split_attn_growth_bytes(usize::MAX, 4096, 32, 128, 2048),
            usize::MAX
        );
    }
}
