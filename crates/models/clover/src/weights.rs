#![forbid(unsafe_code)]

//! Mixed-precision, alignment-safe safetensors weight loader and structural
//! RMSNorm convention detector for `clover_moe` (`CloverMoeModelLM`).
//!
//! Key capabilities:
//! - Supports both raw Hugging Face `BF16` (`Diffuspace/Clover-35B-A3B-Preview`)
//!   and Genie MLX dynamic quantized checkpoints (`Q4G64`, `Q5G64`, `Q6G64`,
//!   `Q8G64`, `G128 -> G64` metadata expansion, `BF16`, `F32`).
//! - Detects shard/tensor alignment (`data_base % 16 != 0` or unaligned tensor
//!   offsets). When zero-copy Metal `new_buffer_no_copy` cannot satisfy 16-byte
//!   alignment, skips `MappedShard` retention (zero double-residency), emits a
//!   `genie: warning:` diagnostic naming the shard, and reads via `F_NOCACHE`
//!   `pread` into 16-byte-aligned Metal allocations.
//! - Structurally detects zero-centered `(1 + w)` vs one-centered `w` backbone
//!   RMSNorm weights while always keeping `linear_attn.norm.weight` one-centered.
//! - Resolves all 4 Clover BD-GDN tensor families (`conv_right_weight`,
//!   `bd_softmax_logit_scale`, `bd_softmax_history_bias`, `bd_softmax_history_c`)
//!   and both raw HF split-halves `experts.gate_up_proj` and MLX `switch_mlp`
//!   layouts, plus NVMe `MoeSlotPool` streaming metadata.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

pub use blocks::NormWeightCentering;
use blocks::{
    plan_moe_residency_context_first, ContextFirstResidencyInputs, ExpertHotsetProfile,
    ExpertResidencyPolicy, LayerExpertSpec, MoeCacheError, UmaResidencyPlan,
};
use metal::nn::moe_pool::MoeSlotPrecision;
use metal::nn::{Buffer, Device, GpuError};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::{
    CloverConfigError, CloverGenerationConfig, CloverLayerType, CloverMoeConfig, QUANT_GROUP_128,
    QUANT_GROUP_64,
};
use crate::mmap::{open_nocache_readonly, MappedShard};

/// Prefix of alignment-padding entries emitted by `tools/convert`.
pub const PAD_PREFIX: &str = "__genie_align_";

/// Required byte alignment for zero-copy GPU weight buffers (`uint4`/`float4`/`BF16`
/// vectorized loads in Metal linear, embedding, conv, and MoE kernels).
pub const WEIGHT_BUFFER_ALIGNMENT: usize = 16;

/// Required byte alignment for zero-copy GPU affine `scales`/`biases` buffers.
pub const SCALE_BUFFER_ALIGNMENT: usize = 4;

/// Version tag framing [`CloverWeights::weight_identity`].
const WEIGHT_IDENTITY_VERSION: &str = "genie.clover-weight-identity/1";

/// Maximum accepted safetensors JSON header length (`128 MiB`).
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;

/// Supported safetensors element dtypes for Clover checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    U32,
    I32,
    I64,
    F32,
    F16,
    Bf16,
    U8,
}

impl Dtype {
    /// Element byte width.
    pub const fn width(self) -> usize {
        match self {
            Self::I64 => 8,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }

    /// Parse a safetensors header dtype token.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "I64" => Some(Self::I64),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    /// Whether this dtype is a floating-point scalar type (`BF16`, `F16`, or `F32`).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Bf16 | Self::F16 | Self::F32)
    }

    /// Checked product of tensor dimensions.
    pub fn checked_elements(shape: &[usize]) -> Option<usize> {
        shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}

/// Supported affine quantization bit widths (`Q4`, `Q5`, `Q6`, `Q8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl QuantBits {
    /// Convert a numeric bit width (`4`, `5`, `6`, or `8`) into [`QuantBits`].
    pub const fn from_u32(bits: u32) -> Option<Self> {
        match bits {
            4 => Some(Self::Q4),
            5 => Some(Self::Q5),
            6 => Some(Self::Q6),
            8 => Some(Self::Q8),
            _ => None,
        }
    }

    /// Numeric bit width.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Q4 => 4,
            Self::Q5 => 5,
            Self::Q6 => 6,
            Self::Q8 => 8,
        }
    }

    /// Packed `u32` words per row for `in_features` (`in_features % 32 == 0`).
    pub const fn packed_words(self, in_features: usize) -> usize {
        (in_features * (self.bits() as usize)) / 32
    }
}

/// Errors produced while opening, validating, or reading Clover checkpoints.
#[derive(Debug)]
pub enum CloverWeightsError {
    Config(CloverConfigError),
    Io {
        path: String,
        source: std::io::Error,
    },
    Parse {
        path: String,
        reason: String,
    },
    MissingTensor {
        name: String,
    },
    ShapeMismatch {
        name: String,
        expected: String,
        actual: Vec<usize>,
    },
    DtypeMismatch {
        name: String,
        expected: String,
        actual: Dtype,
    },
    UnsupportedQuant {
        name: String,
        reason: String,
    },
    InvalidFile {
        path: String,
        reason: String,
    },
    Gpu(GpuError),
    MoeCache(MoeCacheError),
}

impl fmt::Display for CloverWeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "{err}"),
            Self::Io { path, source } => write!(f, "I/O error on '{path}': {source}"),
            Self::Parse { path, reason } => write!(f, "parse error in '{path}': {reason}"),
            Self::MissingTensor { name } => write!(f, "missing required tensor '{name}'"),
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{name}' shape mismatch: expected {expected}, got {actual:?}"
            ),
            Self::DtypeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{name}' dtype mismatch: expected {expected}, got {actual:?}"
            ),
            Self::UnsupportedQuant { name, reason } => {
                write!(f, "unsupported quantization for '{name}': {reason}")
            }
            Self::InvalidFile { path, reason } => write!(f, "invalid file '{path}': {reason}"),
            Self::Gpu(err) => write!(f, "Metal GPU error: {err}"),
            Self::MoeCache(err) => write!(f, "MoE cache error: {err}"),
        }
    }
}

impl std::error::Error for CloverWeightsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            Self::Io { source, .. } => Some(source),
            Self::Gpu(err) => Some(err),
            Self::MoeCache(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CloverConfigError> for CloverWeightsError {
    fn from(err: CloverConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<GpuError> for CloverWeightsError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl From<MoeCacheError> for CloverWeightsError {
    fn from(err: MoeCacheError) -> Self {
        Self::MoeCache(err)
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Validated metadata and byte span of one tensor inside a safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shard_index: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: usize,
}

impl TensorMeta {
    /// Total scalar element count in `self.shape`.
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Storage format of a linear projection or embedding weight matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    /// Unquantized dense `BF16` (`[out_features, in_features]`).
    Bf16,
    /// Unquantized dense `F32` (`[out_features, in_features]`).
    F32,
    /// Affine quantized (`U32` packed words + floating-point `scales` and `biases`).
    Affine {
        bits: QuantBits,
        group_size: usize,
        scale_dtype: Dtype,
    },
}

/// Resolved 2D linear weight specification (`[out_features, in_features]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearTensorSpec {
    pub module_key: String,
    pub out_features: usize,
    pub in_features: usize,
    pub format: LinearFormat,
    pub weight: TensorMeta,
    pub scales: Option<TensorMeta>,
    pub biases: Option<TensorMeta>,
}

/// Resolved 3D stacked linear weight specification (`[num_experts, out_features, in_features]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackedLinearSpec {
    pub module_key: String,
    pub num_experts: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub format: LinearFormat,
    pub weight: TensorMeta,
    pub scales: Option<TensorMeta>,
    pub biases: Option<TensorMeta>,
}

/// Row layout of fused `gate_up_proj` weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateUpSplitMode {
    /// Raw HF layout: rows `[0..I]` are `gate`, rows `[I..2I]` are `up`.
    SplitHalves,
    /// Pair-interleaved `[g0, u0, g1, u1, ...]`.
    Interleaved,
}

/// Resolved routed-expert storage layout for one MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloverMoeExpertLayout {
    /// Stacked `mlp.switch_mlp.{gate_proj,up_proj,down_proj}` (`[E, out, in]`).
    SwitchMlp {
        gate: Box<StackedLinearSpec>,
        up: Box<StackedLinearSpec>,
        down: Box<StackedLinearSpec>,
    },
    /// Fused `mlp.experts.gate_up_proj` (`[E, 2*I, H]`) + `mlp.experts.down_proj` (`[E, H, I]`).
    FusedGateUp {
        gate_up: Box<StackedLinearSpec>,
        down: Box<StackedLinearSpec>,
        split_mode: GateUpSplitMode,
    },
    /// Unstacked per-expert `mlp.experts.{0..E-1}.{gate_proj,up_proj,down_proj}`.
    PerExpert {
        gate: Vec<LinearTensorSpec>,
        up: Vec<LinearTensorSpec>,
        down: Vec<LinearTensorSpec>,
    },
}

/// Normalized GPU buffer layout descriptor for BD-GDN `conv_right_weight`.
///
/// On disk, Hugging Face checkpoints store `[gdn_conv_dim, 1, 3]` (for
/// `linear_conv_kernel_dim = 4`), while converted checkpoints may store
/// `[gdn_conv_dim, 3]` or `[gdn_conv_dim, 3, 1]`. All three are row-major
/// contiguous `[gdn_conv_dim, 3]` in memory (`normalized_shape`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverBdGdnConvLayout {
    pub meta: TensorMeta,
    pub normalized_shape: [usize; 2],
}

/// Complete resolved weights for one BD-GDN `linear_attention` layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverLinearAttnSpec {
    pub in_proj_qkv: LinearTensorSpec,
    pub in_proj_z: LinearTensorSpec,
    pub in_proj_a: LinearTensorSpec,
    pub in_proj_b: LinearTensorSpec,
    pub out_proj: LinearTensorSpec,
    pub conv1d_weight: TensorMeta,
    pub conv_right_weight: CloverBdGdnConvLayout,
    pub a_log: TensorMeta,
    pub dt_bias: TensorMeta,
    pub bd_softmax_logit_scale: TensorMeta,
    pub bd_softmax_history_bias: TensorMeta,
    pub bd_softmax_history_c: TensorMeta,
    pub norm_weight: TensorMeta,
}

/// Complete resolved weights for one GQA `full_attention` layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverFullAttnSpec {
    pub q_proj: LinearTensorSpec,
    pub k_proj: LinearTensorSpec,
    pub v_proj: LinearTensorSpec,
    pub o_proj: LinearTensorSpec,
    pub q_norm: TensorMeta,
    pub k_norm: TensorMeta,
}

/// Complete resolved weights for one MoE block (router + routed + optional shared expert).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverMoeLayerSpec {
    pub gate: LinearTensorSpec,
    pub experts: CloverMoeExpertLayout,
    pub shared_expert_gate_proj: Option<LinearTensorSpec>,
    pub shared_expert_up_proj: Option<LinearTensorSpec>,
    pub shared_expert_down_proj: Option<LinearTensorSpec>,
    pub shared_expert_gate: Option<LinearTensorSpec>,
}

/// Attention mechanism weight specification for a decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloverLayerAttnSpec {
    Linear(Box<CloverLinearAttnSpec>),
    Full(Box<CloverFullAttnSpec>),
}

/// Complete resolved weight specification for one decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverLayerSpec {
    pub layer_idx: usize,
    pub input_layernorm: TensorMeta,
    pub post_attention_layernorm: TensorMeta,
    pub attn: CloverLayerAttnSpec,
    pub moe: CloverMoeLayerSpec,
}

/// Exact disk byte span for one expert slice inside a safetensors shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskByteSpan {
    pub shard_index: usize,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Per-expert on-disk byte spans for NVMe `MoeSlotPool` streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverExpertDiskSpans {
    pub expert_idx: usize,
    pub gate: Option<DiskByteSpan>,
    pub up: Option<DiskByteSpan>,
    pub gate_up: Option<DiskByteSpan>,
    pub down: DiskByteSpan,
    pub gate_scales: Option<DiskByteSpan>,
    pub gate_biases: Option<DiskByteSpan>,
    pub up_scales: Option<DiskByteSpan>,
    pub up_biases: Option<DiskByteSpan>,
    pub gate_up_scales: Option<DiskByteSpan>,
    pub gate_up_biases: Option<DiskByteSpan>,
    pub down_scales: Option<DiskByteSpan>,
    pub down_biases: Option<DiskByteSpan>,
}

/// NVMe streaming metadata for one Clover MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverMoeLayerStreamSpec {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub precision: MoeSlotPrecision,
    pub bytes_per_expert: usize,
    pub total_expert_bytes: usize,
    pub expert_spans: Vec<CloverExpertDiskSpans>,
}

/// Loader options controlling expert-shard mmap behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CloverLoadOptions {
    /// When `true`, shards dominated by routed MoE experts skip `MappedShard`
    /// retention so experts stream via `F_NOCACHE` `pread` / `MoeSlotPool`.
    pub streaming_experts: bool,
}

/// Alignment and zero-copy eligibility report for one safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardAlignmentInfo {
    pub shard_name: String,
    pub data_base: u64,
    pub is_data_base_aligned: bool,
    pub gpu_aligned_bytes: u64,
    pub gpu_unaligned_bytes: u64,
    pub zero_copy_eligible: bool,
}

/// CPU-materialized bytes for a linear weight normalized to Genie's native
/// `BF16`, `F32`, or `Q{4,5,6,8}G64` (`BF16` scales/biases) layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadedLinearBytes {
    Bf16 {
        weight: Vec<u8>,
    },
    F32 {
        weight: Vec<u8>,
    },
    AffineG64 {
        bits: QuantBits,
        weight: Vec<u8>,
        scales_bf16: Vec<u8>,
        biases_bf16: Vec<u8>,
        expanded_from_g128: bool,
    },
}

/// Metal GPU buffers for an affine `G64` quantized linear projection.
pub struct GpuAffineWeight {
    pub bits: QuantBits,
    pub group_size: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub weight: Buffer,
    pub scales: Buffer,
    pub biases: Buffer,
    pub expanded_from_g128: bool,
}

impl fmt::Debug for GpuAffineWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuAffineWeight")
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("weight_bytes", &self.weight.len())
            .field("scales_bytes", &self.scales.len())
            .field("biases_bytes", &self.biases.len())
            .field("expanded_from_g128", &self.expanded_from_g128)
            .finish()
    }
}

/// Metal GPU weight handle for a linear projection (`BF16`, `F32`, or `Q{4,5,6,8}G64`).
pub enum GpuLinearWeight {
    Bf16 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
    F32 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
    AffineG64(GpuAffineWeight),
}

impl GpuLinearWeight {
    /// Logical `(out_features, in_features)` dimensions of this projection.
    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Bf16 {
                out_features,
                in_features,
                ..
            }
            | Self::F32 {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
            Self::AffineG64(aff) => (aff.out_features, aff.in_features),
        }
    }
}

impl fmt::Debug for GpuLinearWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bf16 {
                out_features,
                in_features,
                weight,
            } => f
                .debug_struct("GpuLinearWeight::Bf16")
                .field("out_features", out_features)
                .field("in_features", in_features)
                .field("weight_bytes", &weight.len())
                .finish(),
            Self::F32 {
                out_features,
                in_features,
                weight,
            } => f
                .debug_struct("GpuLinearWeight::F32")
                .field("out_features", out_features)
                .field("in_features", in_features)
                .field("weight_bytes", &weight.len())
                .finish(),
            Self::AffineG64(aff) => f
                .debug_tuple("GpuLinearWeight::AffineG64")
                .field(aff)
                .finish(),
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar conversion & loader-side G128 -> G64 metadata expansion helpers
// ---------------------------------------------------------------------------

/// Decode an IEEE-754 `BF16` bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Encode `f32` to `BF16` using round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Decode an IEEE-754 binary16 (`F16`) bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 0x1F {
        let f32_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f32_frac);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

#[inline]
fn decode_float_le(bytes: &[u8], dtype: Dtype) -> f32 {
    match dtype {
        Dtype::Bf16 => bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        Dtype::F16 => f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        Dtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => 0.0,
    }
}

#[inline]
fn decode_bf16_bits_le(bytes: &[u8], dtype: Dtype) -> u16 {
    match dtype {
        Dtype::Bf16 => u16::from_le_bytes([bytes[0], bytes[1]]),
        Dtype::F16 => f32_to_bf16_rne(f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))),
        Dtype::F32 => f32_to_bf16_rne(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        _ => 0,
    }
}

/// Convert `count` floating-point metadata scalars (`BF16`, `F16`, or `F32`)
/// into contiguous little-endian `BF16` bytes (`count * 2` bytes).
pub fn cast_metadata_to_bf16(
    raw: &[u8],
    dtype: Dtype,
    count: usize,
) -> Result<Vec<u8>, CloverWeightsError> {
    if !dtype.is_float() {
        return Err(CloverWeightsError::DtypeMismatch {
            name: "quant_metadata".to_owned(),
            expected: "BF16, F16, or F32".to_owned(),
            actual: dtype,
        });
    }
    let width = dtype.width();
    let expected_bytes =
        count
            .checked_mul(width)
            .ok_or_else(|| CloverWeightsError::UnsupportedQuant {
                name: "quant_metadata".to_owned(),
                reason: "metadata byte size overflow".to_owned(),
            })?;
    if raw.len() != expected_bytes {
        return Err(CloverWeightsError::ShapeMismatch {
            name: "quant_metadata".to_owned(),
            expected: format!("{expected_bytes} bytes"),
            actual: vec![raw.len()],
        });
    }
    if dtype == Dtype::Bf16 {
        return Ok(raw.to_vec());
    }
    let mut out = Vec::with_capacity(count * 2);
    for chunk in raw.chunks_exact(width) {
        out.extend_from_slice(&decode_bf16_bits_le(chunk, dtype).to_le_bytes());
    }
    Ok(out)
}

/// Expand `group_size = 128` scale/bias metadata `[rows, groups_128]` into
/// `group_size = 64` `BF16` metadata `[rows, groups_128 * 2]`.
pub fn expand_g128_metadata_to_g64_bf16(
    raw: &[u8],
    dtype: Dtype,
    rows: usize,
    groups_128: usize,
) -> Result<Vec<u8>, CloverWeightsError> {
    if !dtype.is_float() {
        return Err(CloverWeightsError::DtypeMismatch {
            name: "g128_metadata".to_owned(),
            expected: "BF16, F16, or F32".to_owned(),
            actual: dtype,
        });
    }
    let width = dtype.width();
    let total_src =
        rows.checked_mul(groups_128)
            .ok_or_else(|| CloverWeightsError::UnsupportedQuant {
                name: "g128_metadata".to_owned(),
                reason: "rows * groups_128 overflow".to_owned(),
            })?;
    let expected_bytes =
        total_src
            .checked_mul(width)
            .ok_or_else(|| CloverWeightsError::UnsupportedQuant {
                name: "g128_metadata".to_owned(),
                reason: "source byte length overflow".to_owned(),
            })?;
    if raw.len() != expected_bytes {
        return Err(CloverWeightsError::ShapeMismatch {
            name: "g128_metadata".to_owned(),
            expected: format!("{expected_bytes} bytes ({rows} x {groups_128} x {width})"),
            actual: vec![raw.len()],
        });
    }
    let out_bytes =
        total_src
            .checked_mul(4)
            .ok_or_else(|| CloverWeightsError::UnsupportedQuant {
                name: "g128_metadata".to_owned(),
                reason: "expanded byte length overflow".to_owned(),
            })?;
    let mut out = Vec::with_capacity(out_bytes);
    for chunk in raw.chunks_exact(width) {
        let bf16 = decode_bf16_bits_le(chunk, dtype).to_le_bytes();
        out.extend_from_slice(&bf16);
        out.extend_from_slice(&bf16);
    }
    Ok(out)
}

/// Dequantize a single affine quantized row into `dst` (`dst.len() == width`).
pub fn dequantize_affine_row_f32(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    bits: QuantBits,
    group_size: usize,
    scale_dtype: Dtype,
    dst: &mut [f32],
) -> Result<(), CloverWeightsError> {
    let width = dst.len();
    if width == 0 || !width.is_multiple_of(group_size) || !width.is_multiple_of(32) {
        return Err(CloverWeightsError::UnsupportedQuant {
            name: "affine_row".to_owned(),
            reason: format!("width {width} must be non-zero and divisible by 32 and {group_size}"),
        });
    }
    let b = bits.bits() as usize;
    let expected_packed_bytes = bits.packed_words(width) * 4;
    let groups = width / group_size;
    let meta_width = scale_dtype.width();
    let expected_meta_bytes = groups * meta_width;
    if packed_bytes.len() != expected_packed_bytes {
        return Err(CloverWeightsError::ShapeMismatch {
            name: "affine_row.weight".to_owned(),
            expected: format!("{expected_packed_bytes} bytes"),
            actual: vec![packed_bytes.len()],
        });
    }
    if scales_bytes.len() != expected_meta_bytes || biases_bytes.len() != expected_meta_bytes {
        return Err(CloverWeightsError::ShapeMismatch {
            name: "affine_row.scales_biases".to_owned(),
            expected: format!("{expected_meta_bytes} bytes"),
            actual: vec![scales_bytes.len(), biases_bytes.len()],
        });
    }

    let mask: u64 = (1u64 << b) - 1;
    let words_count = expected_packed_bytes / 4;
    for (g, out_group) in dst.chunks_exact_mut(group_size).enumerate() {
        let scale = decode_float_le(
            &scales_bytes[g * meta_width..(g + 1) * meta_width],
            scale_dtype,
        );
        let bias = decode_float_le(
            &biases_bytes[g * meta_width..(g + 1) * meta_width],
            scale_dtype,
        );
        let base_col = g * group_size;
        for (i, slot) in out_group.iter_mut().enumerate() {
            let col = base_col + i;
            let bit_pos = col * b;
            let word_idx = bit_pos >> 5;
            let bit_off = bit_pos & 31;
            let w0 = u32::from_le_bytes([
                packed_bytes[word_idx * 4],
                packed_bytes[word_idx * 4 + 1],
                packed_bytes[word_idx * 4 + 2],
                packed_bytes[word_idx * 4 + 3],
            ]);
            let q = if bit_off + b <= 32 {
                (u64::from(w0) >> bit_off) & mask
            } else {
                let w1 = if word_idx + 1 < words_count {
                    u32::from_le_bytes([
                        packed_bytes[(word_idx + 1) * 4],
                        packed_bytes[(word_idx + 1) * 4 + 1],
                        packed_bytes[(word_idx + 1) * 4 + 2],
                        packed_bytes[(word_idx + 1) * 4 + 3],
                    ])
                } else {
                    0
                };
                let combined = u64::from(w0) | (u64::from(w1) << 32);
                (combined >> bit_off) & mask
            };
            *slot = (q as f32) * scale + bias;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// CloverWeights & CloverUploadContext
// ---------------------------------------------------------------------------

/// Opened Clover checkpoint with validated config, alignment-checked shard
/// handles (zero-copy `MappedShard` only for aligned non-streamed shards,
/// `F_NOCACHE` `pread` without dual mmap residency for unaligned shards), and
/// structural RMSNorm convention detection.
#[derive(Debug)]
pub struct CloverWeights {
    dir: PathBuf,
    config: CloverMoeConfig,
    generation_config: Option<CloverGenerationConfig>,
    shard_paths: Vec<PathBuf>,
    shards: Vec<Option<Arc<MappedShard>>>,
    nocache_files: Vec<Option<File>>,
    shard_alignments: Vec<ShardAlignmentInfo>,
    tensors: BTreeMap<String, TensorMeta>,
    text_prefix: String,
    norm_weight_centering: NormWeightCentering,
    warnings: Vec<String>,
    gpu_weight_bytes: u64,
    weight_identity: String,
}

/// Reusable Metal buffer upload context derived from [`CloverWeights`].
///
/// Wraps alignment-eligible safetensors shards once via
/// `Device::buffer_zero_copy_readonly`. Unaligned shards (`data_base % 16 != 0`)
/// and streamed expert shards never hold a zero-copy `MTLBuffer` or `MappedShard`,
/// instead reading via `F_NOCACHE` `pread` into 16-byte-aligned Metal buffers with
/// zero double-residency.
pub struct CloverUploadContext<'a> {
    device: &'a Device,
    weights: &'a CloverWeights,
    shard_buffers: Vec<Option<Buffer>>,
    nocache_files: Vec<Option<File>>,
    warnings: Vec<String>,
    private_min_bytes: Option<usize>,
    private_staging: Mutex<Option<Buffer>>,
}

impl<'a> CloverUploadContext<'a> {
    /// Build an upload context bound to `device`.
    pub fn new(device: &'a Device, weights: &'a CloverWeights) -> Self {
        let shard_count = weights.shard_paths.len();
        let mut shard_buffers = Vec::with_capacity(shard_count);
        let mut nocache_files = Vec::with_capacity(shard_count);
        let mut warnings = weights.warnings.clone();

        for idx in 0..shard_count {
            let shard_name = weights
                .shard_alignments
                .get(idx)
                .map(|a| a.shard_name.as_str())
                .unwrap_or("<shard>");
            let eligible = weights
                .shard_alignments
                .get(idx)
                .is_some_and(|a| a.zero_copy_eligible);

            let buf = if eligible {
                if let Some(Some(mapped)) = weights.shards.get(idx) {
                    let aligned_len = mapped.aligned_mapping_len();
                    if aligned_len == 0 {
                        let msg = format!(
                            "genie: warning: clover: shard {shard_name} has zero aligned mapping length; falling back to F_NOCACHE pread"
                        );
                        metal::log_warn!(
                            metal::log::LogDomain::Metal,
                            model = crate::MODEL_TYPE,
                            "{msg}"
                        );
                        warnings.push(msg);
                        None
                    } else {
                        let mapping = mapped.mapping_clone();
                        match NonNull::new(mapping.as_ptr() as *mut c_void) {
                            Some(ptr) => {
                                let slot = Mutex::new(Some(mapping));
                                match device.buffer_zero_copy_readonly(
                                    ptr,
                                    aligned_len,
                                    move |_, _| {
                                        if let Ok(mut guard) = slot.lock() {
                                            *guard = None;
                                        }
                                    },
                                ) {
                                    Ok(buf) => Some(buf),
                                    Err(err) => {
                                        let msg = format!(
                                            "genie: warning: clover: shard {shard_name} zero-copy mmap failed ({err}); falling back to F_NOCACHE pread into 16-byte aligned allocations"
                                        );
                                        metal::log_warn!(
                                            metal::log::LogDomain::Metal,
                                            model = crate::MODEL_TYPE,
                                            "{msg}"
                                        );
                                        warnings.push(msg);
                                        None
                                    }
                                }
                            }
                            None => {
                                let msg = format!(
                                    "genie: warning: clover: shard {shard_name} has null mmap pointer; falling back to F_NOCACHE pread"
                                );
                                metal::log_warn!(
                                    metal::log::LogDomain::Metal,
                                    model = crate::MODEL_TYPE,
                                    "{msg}"
                                );
                                warnings.push(msg);
                                None
                            }
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let nocache = weights.shard_paths.get(idx).and_then(|path| {
                match open_nocache_readonly(path) {
                    Ok(file) => Some(file),
                    Err(err) => {
                        let msg = format!(
                            "genie: warning: could not open '{}' with F_NOCACHE ({err}); falling back to plain file reads",
                            path.display()
                        );
                        metal::log_warn!(
                            metal::log::LogDomain::Metal,
                            model = crate::MODEL_TYPE,
                            "{msg}"
                        );
                        warnings.push(msg);
                        None
                    }
                }
            });
            shard_buffers.push(buf);
            nocache_files.push(nocache);
        }

        Self {
            device,
            weights,
            shard_buffers,
            nocache_files,
            warnings,
            private_min_bytes: None,
            private_staging: Mutex::new(None),
        }
    }

    /// Route copied GPU-only weight tensors of at least `min_bytes` bytes into
    /// `StorageModePrivate` allocations through a reusable untracked staging buffer.
    pub fn with_private_weights(mut self, min_bytes: usize) -> Self {
        self.private_min_bytes = Some(min_bytes);
        self
    }

    /// Whether shard `shard_index` is backed by a zero-copy read-only Metal buffer.
    pub fn is_shard_zero_copy(&self, shard_index: usize) -> bool {
        self.shard_buffers
            .get(shard_index)
            .is_some_and(Option::is_some)
    }

    /// Diagnostic warnings emitted while inspecting/mapping shards.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub(crate) fn upload_bytes(&self, bytes: &[u8]) -> Result<Buffer, CloverWeightsError> {
        const PRIVATE_STAGING_BYTES: usize = 64 * 1024 * 1024;
        if self
            .private_min_bytes
            .is_some_and(|min_b| bytes.len() >= min_b)
        {
            let mut guard = self
                .private_staging
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let staging = match guard.as_mut() {
                Some(buf) => buf,
                None => {
                    let buf = self.device.buffer_untracked(PRIVATE_STAGING_BYTES)?;
                    guard.insert(buf)
                }
            };
            return Ok(self.device.upload_private_with_staging(staging, bytes)?);
        }
        Ok(self.device.buffer_from_bytes(bytes)?)
    }

    /// Read raw tensor bytes via `F_NOCACHE` `pread` when available, falling back
    /// to [`CloverWeights::read_tensor_bytes`].
    pub fn read_tensor_bytes<'b>(
        &'b self,
        meta: &TensorMeta,
    ) -> Result<Cow<'b, [u8]>, CloverWeightsError> {
        #[cfg(unix)]
        if let Some(Some(file)) = self.nocache_files.get(meta.shard_index) {
            use std::os::unix::fs::FileExt;
            let mut buf = vec![0u8; meta.byte_len];
            file.read_exact_at(&mut buf, meta.file_offset)
                .map_err(|source| CloverWeightsError::Io {
                    path: self
                        .weights
                        .shard_paths
                        .get(meta.shard_index)
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| meta.name.clone()),
                    source,
                })?;
            return Ok(Cow::Owned(buf));
        }
        self.weights.read_tensor_bytes(meta)
    }

    /// Return a zero-copy GPU buffer view over `meta` when its shard is zero-copy
    /// mapped and `meta.file_offset` satisfies `alignment`, or fall back cleanly
    /// to reading via `F_NOCACHE` `pread` into a fresh aligned Metal buffer.
    pub fn upload_raw(
        &self,
        meta: &TensorMeta,
        alignment: usize,
    ) -> Result<Buffer, CloverWeightsError> {
        if meta.byte_len > 0 {
            if let Ok(offset) = usize::try_from(meta.file_offset) {
                if alignment == 0 || offset.is_multiple_of(alignment) {
                    if let Some(Some(parent)) = self.shard_buffers.get(meta.shard_index) {
                        return Ok(self.device.buffer_view(parent, offset, meta.byte_len)?);
                    }
                }
            }
        }
        let raw = self.read_tensor_bytes(meta)?;
        self.upload_bytes(&raw)
    }

    /// Upload a floating-point tensor (`BF16`, `F16`, or `F32`) normalized to `F32`
    /// inside an aligned Metal buffer (used for BD-GDN `bd_softmax_*` scalars and norms).
    pub fn upload_float_as_f32(&self, meta: &TensorMeta) -> Result<Buffer, CloverWeightsError> {
        if !meta.dtype.is_float() {
            return Err(CloverWeightsError::DtypeMismatch {
                name: meta.name.clone(),
                expected: "BF16, F16, or F32".to_owned(),
                actual: meta.dtype,
            });
        }
        if meta.dtype == Dtype::F32 {
            return self.upload_raw(meta, WEIGHT_BUFFER_ALIGNMENT);
        }
        let raw = self.read_tensor_bytes(meta)?;
        let width = meta.dtype.width();
        let mut f32_bytes = Vec::with_capacity(meta.elements() * 4);
        for chunk in raw.chunks_exact(width) {
            f32_bytes.extend_from_slice(&decode_float_le(chunk, meta.dtype).to_le_bytes());
        }
        self.upload_bytes(&f32_bytes)
    }

    /// Upload BD-GDN `conv_right_weight` normalized to row-major `[gdn_conv_dim, 3]` `F32` bytes.
    pub fn upload_bd_gdn_conv_right(
        &self,
        layout: &CloverBdGdnConvLayout,
    ) -> Result<Buffer, CloverWeightsError> {
        self.upload_float_as_f32(&layout.meta)
    }

    /// Upload a resolved 2D linear weight onto Metal (`BF16`, `F32`, or `Q{4,5,6,8}G64`).
    pub fn upload_linear(
        &self,
        spec: &LinearTensorSpec,
    ) -> Result<GpuLinearWeight, CloverWeightsError> {
        match spec.format {
            LinearFormat::Bf16 => {
                let weight = self.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
                Ok(GpuLinearWeight::Bf16 {
                    out_features: spec.out_features,
                    in_features: spec.in_features,
                    weight,
                })
            }
            LinearFormat::F32 => {
                let weight = self.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
                Ok(GpuLinearWeight::F32 {
                    out_features: spec.out_features,
                    in_features: spec.in_features,
                    weight,
                })
            }
            LinearFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            } => {
                let s_meta =
                    spec.scales
                        .as_ref()
                        .ok_or_else(|| CloverWeightsError::MissingTensor {
                            name: format!("{}.scales", spec.module_key),
                        })?;
                let b_meta =
                    spec.biases
                        .as_ref()
                        .ok_or_else(|| CloverWeightsError::MissingTensor {
                            name: format!("{}.biases", spec.module_key),
                        })?;
                let weight = self.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
                match group_size {
                    QUANT_GROUP_64 => {
                        let (scales, biases) = if scale_dtype == Dtype::Bf16 {
                            (
                                self.upload_raw(s_meta, SCALE_BUFFER_ALIGNMENT)?,
                                self.upload_raw(b_meta, SCALE_BUFFER_ALIGNMENT)?,
                            )
                        } else {
                            let s_raw = self.read_tensor_bytes(s_meta)?;
                            let b_raw = self.read_tensor_bytes(b_meta)?;
                            let s_bf16 =
                                cast_metadata_to_bf16(&s_raw, scale_dtype, s_meta.elements())?;
                            let b_bf16 =
                                cast_metadata_to_bf16(&b_raw, scale_dtype, b_meta.elements())?;
                            (self.upload_bytes(&s_bf16)?, self.upload_bytes(&b_bf16)?)
                        };
                        Ok(GpuLinearWeight::AffineG64(GpuAffineWeight {
                            bits,
                            group_size: QUANT_GROUP_64,
                            out_features: spec.out_features,
                            in_features: spec.in_features,
                            weight,
                            scales,
                            biases,
                            expanded_from_g128: false,
                        }))
                    }
                    QUANT_GROUP_128 => {
                        let groups_128 = spec.in_features / QUANT_GROUP_128;
                        let s_raw = self.read_tensor_bytes(s_meta)?;
                        let b_raw = self.read_tensor_bytes(b_meta)?;
                        let s_exp = expand_g128_metadata_to_g64_bf16(
                            &s_raw,
                            scale_dtype,
                            spec.out_features,
                            groups_128,
                        )?;
                        let b_exp = expand_g128_metadata_to_g64_bf16(
                            &b_raw,
                            scale_dtype,
                            spec.out_features,
                            groups_128,
                        )?;
                        Ok(GpuLinearWeight::AffineG64(GpuAffineWeight {
                            bits,
                            group_size: QUANT_GROUP_64,
                            out_features: spec.out_features,
                            in_features: spec.in_features,
                            weight,
                            scales: self.upload_bytes(&s_exp)?,
                            biases: self.upload_bytes(&b_exp)?,
                            expanded_from_g128: true,
                        }))
                    }
                    other => Err(CloverWeightsError::UnsupportedQuant {
                        name: spec.module_key.clone(),
                        reason: format!(
                            "GPU linear kernels support group_size 64 or 128, got {other}"
                        ),
                    }),
                }
            }
        }
    }
}

impl CloverWeights {
    /// Open a Clover checkpoint directory with default options (`streaming_experts = false`).
    pub fn open(dir: &Path) -> Result<Self, CloverWeightsError> {
        Self::open_with_options(dir, CloverLoadOptions::default())
    }

    /// Open a Clover checkpoint directory, validate `config.json`, optional
    /// `generation_config.json`, and all safetensors headers, and retain `MappedShard`
    /// handles ONLY for alignment-eligible non-streamed shards (zero double-residency
    /// for unaligned `data_base % 16 != 0` shards).
    pub fn open_with_options(
        dir: &Path,
        options: CloverLoadOptions,
    ) -> Result<Self, CloverWeightsError> {
        let config = CloverMoeConfig::from_dir(dir)?;
        let generation_config = CloverGenerationConfig::from_dir(dir)?;
        if let Some(gen) = &generation_config {
            gen.validate(config.vocab_size)?;
        }

        let shard_names = discover_shards(dir)?;
        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut nocache_files = Vec::with_capacity(shard_names.len());
        let mut shard_alignments = Vec::with_capacity(shard_names.len());
        let mut tensors = BTreeMap::new();
        let mut warnings = Vec::new();
        let mut format_markers = Vec::new();

        let mut identity_hasher = Sha256::new();
        identity_hasher.update(WEIGHT_IDENTITY_VERSION.as_bytes());
        let cfg_bytes =
            fs::read(dir.join("config.json")).map_err(|source| CloverWeightsError::Io {
                path: dir.join("config.json").display().to_string(),
                source,
            })?;
        identity_hasher.update((cfg_bytes.len() as u64).to_le_bytes());
        identity_hasher.update(&cfg_bytes);

        for (shard_index, shard_rel) in shard_names.iter().enumerate() {
            let shard_path = dir.join(shard_rel);
            let parsed = parse_safetensors_header(&shard_path, shard_index)?;
            identity_hasher.update((shard_rel.len() as u64).to_le_bytes());
            identity_hasher.update(shard_rel.as_bytes());
            identity_hasher.update((parsed.header_bytes.len() as u64).to_le_bytes());
            identity_hasher.update(&parsed.header_bytes);

            if let Some(fmt) = parsed.format_marker {
                format_markers.push(fmt);
            }

            let is_data_base_aligned = parsed
                .data_base
                .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64);
            let mut gpu_aligned_bytes = 0u64;
            let mut gpu_unaligned_bytes = 0u64;
            let mut expert_bytes = 0u64;
            let mut non_expert_bytes = 0u64;

            for meta in &parsed.entries {
                if is_pad_tensor_name(&meta.name) {
                    continue;
                }
                let len = meta.byte_len as u64;
                if is_routed_expert_tensor_name(&meta.name) {
                    expert_bytes = expert_bytes.saturating_add(len);
                } else {
                    non_expert_bytes = non_expert_bytes.saturating_add(len);
                }
                if meta.name.ends_with(".scales") || meta.name.ends_with(".biases") {
                    if meta.dtype == Dtype::Bf16
                        && meta
                            .file_offset
                            .is_multiple_of(SCALE_BUFFER_ALIGNMENT as u64)
                    {
                        gpu_aligned_bytes = gpu_aligned_bytes.saturating_add(len);
                    } else {
                        gpu_unaligned_bytes = gpu_unaligned_bytes.saturating_add(len);
                    }
                } else if !is_scalar_or_1d_norm_exempt(&meta.name, &meta.shape) {
                    if meta
                        .file_offset
                        .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                    {
                        gpu_aligned_bytes = gpu_aligned_bytes.saturating_add(len);
                    } else {
                        gpu_unaligned_bytes = gpu_unaligned_bytes.saturating_add(len);
                    }
                }
            }

            let streamed_expert_shard =
                options.streaming_experts && expert_bytes > non_expert_bytes;
            let zero_copy_eligible = is_data_base_aligned
                && !streamed_expert_shard
                && (gpu_aligned_bytes > 0 || gpu_unaligned_bytes == 0)
                && gpu_aligned_bytes >= gpu_unaligned_bytes;

            if !zero_copy_eligible && !streamed_expert_shard {
                let msg = format!(
                    "genie: warning: clover: shard {shard_rel} is unaligned (data_base={}, mod16={}, aligned_bytes={}, unaligned_bytes={}); skipping zero-copy mmap and falling back to F_NOCACHE pread into 16-byte aligned allocations",
                    parsed.data_base,
                    parsed.data_base % 16,
                    gpu_aligned_bytes,
                    gpu_unaligned_bytes
                );
                metal::log_warn!(
                    metal::log::LogDomain::Metal,
                    model = crate::MODEL_TYPE,
                    "{msg}"
                );
                warnings.push(msg);
            }

            // Retain `MappedShard` ONLY when zero-copy eligible; unaligned and streamed
            // shards open an `F_NOCACHE` file handle instead so zero dual residency occurs.
            let (mapped_opt, nocache_opt) = if zero_copy_eligible {
                let mapped =
                    MappedShard::open(&shard_path).map_err(|source| CloverWeightsError::Io {
                        path: shard_path.display().to_string(),
                        source,
                    })?;
                let nocache = open_nocache_readonly(&shard_path).ok();
                (Some(Arc::new(mapped)), nocache)
            } else {
                let nocache = open_nocache_readonly(&shard_path).map_err(|source| {
                    CloverWeightsError::Io {
                        path: shard_path.display().to_string(),
                        source,
                    }
                })?;
                (None, Some(nocache))
            };

            for meta in parsed.entries {
                let end = meta
                    .file_offset
                    .checked_add(meta.byte_len as u64)
                    .ok_or_else(|| CloverWeightsError::InvalidFile {
                        path: shard_path.display().to_string(),
                        reason: format!("tensor '{}' offset overflow", meta.name),
                    })?;
                if end > parsed.file_len {
                    return Err(CloverWeightsError::InvalidFile {
                        path: shard_path.display().to_string(),
                        reason: format!(
                            "tensor '{}' end offset {end} exceeds shard size {}",
                            meta.name, parsed.file_len
                        ),
                    });
                }
                tensors.insert(meta.name.clone(), meta);
            }

            shard_alignments.push(ShardAlignmentInfo {
                shard_name: shard_rel.clone(),
                data_base: parsed.data_base,
                is_data_base_aligned,
                gpu_aligned_bytes,
                gpu_unaligned_bytes,
                zero_copy_eligible,
            });
            shard_paths.push(shard_path);
            shards.push(mapped_opt);
            nocache_files.push(nocache_opt);
        }

        let text_prefix = detect_text_prefix(&tensors);
        let norm_weight_centering =
            detect_norm_weight_centering(&config, &tensors, &format_markers);

        let mut gpu_weight_bytes = 0u64;
        for meta in tensors.values() {
            if !is_pad_tensor_name(&meta.name) {
                gpu_weight_bytes = gpu_weight_bytes.saturating_add(meta.byte_len as u64);
            }
        }

        let digest = identity_hasher.finalize();
        let weight_identity = hex_lower(&digest);

        let weights = Self {
            dir: dir.to_path_buf(),
            config,
            generation_config,
            shard_paths,
            shards,
            nocache_files,
            shard_alignments,
            tensors,
            text_prefix,
            norm_weight_centering,
            warnings,
            gpu_weight_bytes,
            weight_identity,
        };

        let mut weights = weights;
        if let Some(norm_warn) = weights.norm_weight_centering_warning() {
            metal::log_warn!(
                metal::log::LogDomain::Metal,
                model = crate::MODEL_TYPE,
                "{norm_warn}"
            );
            weights.warnings.push(norm_warn);
        }
        Ok(weights)
    }

    /// Checkpoint directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Parsed and validated [`CloverMoeConfig`].
    pub fn config(&self) -> &CloverMoeConfig {
        &self.config
    }

    /// Optional parsed and validated [`CloverGenerationConfig`].
    pub fn generation_config(&self) -> Option<&CloverGenerationConfig> {
        self.generation_config.as_ref()
    }

    /// Number of safetensors shards backing this checkpoint.
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// Full filesystem paths of all shards in stable order.
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Per-shard alignment & zero-copy eligibility metadata.
    pub fn shard_alignments(&self) -> &[ShardAlignmentInfo] {
        &self.shard_alignments
    }

    /// Whether `shard_index` holds a retained `MappedShard`.
    pub fn is_shard_mapped(&self, shard_index: usize) -> bool {
        self.shards.get(shard_index).is_some_and(Option::is_some)
    }

    /// Count of retained `MappedShard` instances across all shards.
    pub fn retained_mmap_count(&self) -> usize {
        self.shards.iter().filter(|s| s.is_some()).count()
    }

    /// Diagnostic warnings collected at load time (alignment fallbacks, norm centering).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Structurally detected backbone RMSNorm storage convention (`input_layernorm`,
    /// `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`).
    pub const fn norm_weight_centering(&self) -> NormWeightCentering {
        self.norm_weight_centering
    }

    /// Effective RMSNorm storage convention for `tensor_name`.
    ///
    /// Always returns [`NormWeightCentering::OneCentered`] for GDN output
    /// `linear_attn.norm.weight` (never zero-centered), and returns
    /// [`Self::norm_weight_centering`] for all backbone RMSNorm families.
    pub fn norm_weight_centering_for_tensor(&self, tensor_name: &str) -> NormWeightCentering {
        if tensor_name.ends_with(".linear_attn.norm.weight") {
            NormWeightCentering::OneCentered
        } else {
            self.norm_weight_centering
        }
    }

    /// Sample representative backbone RMSNorm tensors across multiple layers
    /// (explicitly excluding `linear_attn.norm.weight`) and return a `genie: warning:`
    /// string if their aggregate mean contradicts [`Self::norm_weight_centering`].
    pub fn norm_weight_centering_warning(&self) -> Option<String> {
        let mut suffixes = Vec::new();
        let num_layers = self.config.num_hidden_layers;
        if num_layers > 0 {
            let mut layer_indices = vec![
                0,
                num_layers / 4,
                num_layers / 2,
                (3 * num_layers) / 4,
                num_layers - 1,
            ];
            layer_indices.sort_unstable();
            layer_indices.dedup();
            for layer_idx in layer_indices {
                suffixes.push(format!("layers.{layer_idx}.input_layernorm.weight"));
                suffixes.push(format!(
                    "layers.{layer_idx}.post_attention_layernorm.weight"
                ));
                if self.config.is_full_attention_layer(layer_idx) {
                    suffixes.push(format!("layers.{layer_idx}.self_attn.q_norm.weight"));
                    suffixes.push(format!("layers.{layer_idx}.self_attn.k_norm.weight"));
                }
            }
        }
        suffixes.push("norm.weight".to_owned());

        let mut sample_means = Vec::new();
        for suffix in &suffixes {
            if let Some(meta) = self.resolve_tensor(suffix) {
                if let Ok(values) = self.read_tensor_f32(meta) {
                    if !values.is_empty() {
                        let mean = (values.iter().map(|&v| f64::from(v)).sum::<f64>()
                            / (values.len() as f64)) as f32;
                        sample_means.push(mean);
                    }
                }
            }
        }

        blocks::norm_weight_centering_warning("clover", self.norm_weight_centering, &sample_means)
    }

    /// Borrow all parsed tensor metadata entries.
    pub fn tensors(&self) -> &BTreeMap<String, TensorMeta> {
        &self.tensors
    }

    /// Total non-padding tensor bytes in this checkpoint.
    pub const fn gpu_weight_bytes(&self) -> u64 {
        self.gpu_weight_bytes
    }

    /// Deterministic SHA-256 identity derived from `config.json` and safetensors headers.
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    /// Create a Metal upload context bound to `device`.
    pub fn upload_context<'a>(&'a self, device: &'a Device) -> CloverUploadContext<'a> {
        CloverUploadContext::new(device, self)
    }

    /// Resolve a tensor by relative suffix (e.g. `"layers.0.linear_attn.conv_right_weight"`).
    pub fn resolve_tensor(&self, suffix: &str) -> Option<&TensorMeta> {
        let primary = format!("{}{suffix}", self.text_prefix);
        if let Some(meta) = self.tensors.get(&primary) {
            return Some(meta);
        }
        for prefix in [
            "model.language_model.",
            "language_model.model.",
            "model.",
            "language_model.",
            "",
        ] {
            let key = format!("{prefix}{suffix}");
            if let Some(meta) = self.tensors.get(&key) {
                return Some(meta);
            }
        }
        None
    }

    /// Read raw tensor bytes (zero-copy borrow when `MappedShard` is retained, or
    /// `F_NOCACHE` `pread` when unaligned/streamed).
    pub fn read_tensor_bytes<'a>(
        &'a self,
        meta: &TensorMeta,
    ) -> Result<Cow<'a, [u8]>, CloverWeightsError> {
        if let Some(Some(shard)) = self.shards.get(meta.shard_index) {
            let start =
                usize::try_from(meta.file_offset).map_err(|_| CloverWeightsError::InvalidFile {
                    path: meta.name.clone(),
                    reason: "file_offset overflows usize".to_owned(),
                })?;
            let end = start.checked_add(meta.byte_len).ok_or_else(|| {
                CloverWeightsError::InvalidFile {
                    path: meta.name.clone(),
                    reason: "tensor byte span overflow".to_owned(),
                }
            })?;
            let slice = shard.as_slice();
            if end > slice.len() {
                return Err(CloverWeightsError::InvalidFile {
                    path: meta.name.clone(),
                    reason: format!(
                        "tensor span {start}..{end} exceeds mapped len {}",
                        slice.len()
                    ),
                });
            }
            return Ok(Cow::Borrowed(&slice[start..end]));
        }

        #[cfg(unix)]
        if let Some(Some(file)) = self.nocache_files.get(meta.shard_index) {
            use std::os::unix::fs::FileExt;
            let mut buf = vec![0u8; meta.byte_len];
            file.read_exact_at(&mut buf, meta.file_offset)
                .map_err(|source| CloverWeightsError::Io {
                    path: self
                        .shard_paths
                        .get(meta.shard_index)
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| meta.name.clone()),
                    source,
                })?;
            return Ok(Cow::Owned(buf));
        }

        let shard_path = self.shard_paths.get(meta.shard_index).ok_or_else(|| {
            CloverWeightsError::InvalidFile {
                path: meta.name.clone(),
                reason: format!("invalid shard_index {}", meta.shard_index),
            }
        })?;
        let mut file = File::open(shard_path).map_err(|source| CloverWeightsError::Io {
            path: shard_path.display().to_string(),
            source,
        })?;
        file.seek(SeekFrom::Start(meta.file_offset))
            .map_err(|source| CloverWeightsError::Io {
                path: shard_path.display().to_string(),
                source,
            })?;
        let mut buf = vec![0u8; meta.byte_len];
        file.read_exact(&mut buf)
            .map_err(|source| CloverWeightsError::Io {
                path: shard_path.display().to_string(),
                source,
            })?;
        Ok(Cow::Owned(buf))
    }

    /// Decode a `BF16`, `F16`, or `F32` tensor into `Vec<f32>`.
    pub fn read_tensor_f32(&self, meta: &TensorMeta) -> Result<Vec<f32>, CloverWeightsError> {
        if !meta.dtype.is_float() {
            return Err(CloverWeightsError::DtypeMismatch {
                name: meta.name.clone(),
                expected: "BF16, F16, or F32".to_owned(),
                actual: meta.dtype,
            });
        }
        let raw = self.read_tensor_bytes(meta)?;
        let width = meta.dtype.width();
        let mut out = Vec::with_capacity(meta.elements());
        for chunk in raw.chunks_exact(width) {
            out.push(decode_float_le(chunk, meta.dtype));
        }
        Ok(out)
    }

    /// Decode BD-GDN `conv_right_weight` normalized to row-major `[gdn_conv_dim, right_width]` `f32`.
    pub fn read_bd_gdn_conv_right_f32(
        &self,
        layout: &CloverBdGdnConvLayout,
    ) -> Result<Vec<f32>, CloverWeightsError> {
        self.read_tensor_f32(&layout.meta)
    }

    /// Resolve `embed_tokens` (`[vocab_size, hidden_size]`).
    pub fn resolve_embed_tokens(&self) -> Result<LinearTensorSpec, CloverWeightsError> {
        self.resolve_linear_exact(
            "embed_tokens",
            self.config.vocab_size,
            self.config.hidden_size,
        )
    }

    /// Resolve `lm_head` across `"lm_head"`, `"model.lm_head"`, `"language_model.lm_head"`,
    /// falling back to `embed_tokens` when `tie_word_embeddings == true`.
    pub fn resolve_lm_head(&self) -> Result<LinearTensorSpec, CloverWeightsError> {
        let out = self.config.vocab_size;
        let inp = self.config.hidden_size;
        for base in ["lm_head", "model.lm_head", "language_model.lm_head"] {
            if self.tensors.contains_key(&format!("{base}.weight")) {
                return self.resolve_linear_by_base(base, out, inp);
            }
        }
        if self.config.tie_word_embeddings {
            return self.resolve_embed_tokens();
        }
        Err(CloverWeightsError::MissingTensor {
            name: "lm_head.weight".to_owned(),
        })
    }

    /// Resolve final `model.norm.weight` (`[hidden_size]`).
    pub fn resolve_final_norm(&self) -> Result<TensorMeta, CloverWeightsError> {
        self.resolve_1d_float("norm.weight", self.config.hidden_size)
    }

    /// Resolve all tensors (including all 4 BD-GDN tensor families) for a
    /// `linear_attention` layer.
    pub fn resolve_linear_attn_layer(
        &self,
        layer_idx: usize,
    ) -> Result<CloverLinearAttnSpec, CloverWeightsError> {
        if !self.config.is_linear_attention_layer(layer_idx) {
            return Err(CloverWeightsError::InvalidFile {
                path: self.dir.display().to_string(),
                reason: format!("layer {layer_idx} is not linear_attention"),
            });
        }
        let prefix = format!("layers.{layer_idx}.linear_attn");
        let h = self.config.hidden_size;
        let conv_dim = self.config.gdn_conv_dim();
        let val_dim = self.config.gdn_value_dim();
        let vh = self.config.linear_num_value_heads;
        let vd = self.config.linear_value_head_dim;
        let k_dim = self.config.linear_conv_kernel_dim;
        let right_w = self.config.gdn_right_conv_width();

        let in_proj_qkv =
            self.resolve_linear_exact(&format!("{prefix}.in_proj_qkv"), conv_dim, h)?;
        let in_proj_z = self.resolve_linear_exact(&format!("{prefix}.in_proj_z"), val_dim, h)?;
        let in_proj_a = self.resolve_linear_exact(&format!("{prefix}.in_proj_a"), vh, h)?;
        let in_proj_b = self.resolve_linear_exact(&format!("{prefix}.in_proj_b"), vh, h)?;
        let out_proj = self.resolve_linear_exact(&format!("{prefix}.out_proj"), h, val_dim)?;

        let conv1d_weight = self.resolve_required_tensor(&format!("{prefix}.conv1d.weight"))?;
        if !conv1d_weight.dtype.is_float() {
            return Err(CloverWeightsError::DtypeMismatch {
                name: conv1d_weight.name.clone(),
                expected: "BF16, F16, or F32".to_owned(),
                actual: conv1d_weight.dtype,
            });
        }
        if conv1d_weight.shape != [conv_dim, 1, k_dim]
            && conv1d_weight.shape != [conv_dim, k_dim, 1]
        {
            return Err(CloverWeightsError::ShapeMismatch {
                name: conv1d_weight.name.clone(),
                expected: format!("[{conv_dim}, 1, {k_dim}] or [{conv_dim}, {k_dim}, 1]"),
                actual: conv1d_weight.shape.clone(),
            });
        }

        let conv_right_meta =
            self.resolve_required_tensor(&format!("{prefix}.conv_right_weight"))?;
        if !conv_right_meta.dtype.is_float() {
            return Err(CloverWeightsError::DtypeMismatch {
                name: conv_right_meta.name.clone(),
                expected: "BF16, F16, or F32".to_owned(),
                actual: conv_right_meta.dtype,
            });
        }
        if conv_right_meta.shape != [conv_dim, 1, right_w]
            && conv_right_meta.shape != [conv_dim, right_w, 1]
            && conv_right_meta.shape != [conv_dim, right_w]
        {
            return Err(CloverWeightsError::ShapeMismatch {
                name: conv_right_meta.name.clone(),
                expected: format!(
                    "[{conv_dim}, 1, {right_w}], [{conv_dim}, {right_w}, 1], or [{conv_dim}, {right_w}]"
                ),
                actual: conv_right_meta.shape.clone(),
            });
        }

        let a_log = self.resolve_1d_float(&format!("{prefix}.A_log"), vh)?;
        let dt_bias = self.resolve_1d_float(&format!("{prefix}.dt_bias"), vh)?;
        let bd_softmax_logit_scale =
            self.resolve_1d_float(&format!("{prefix}.bd_softmax_logit_scale"), vh)?;
        let bd_softmax_history_bias =
            self.resolve_1d_float(&format!("{prefix}.bd_softmax_history_bias"), vh)?;
        let bd_softmax_history_c =
            self.resolve_1d_float(&format!("{prefix}.bd_softmax_history_c"), vh)?;
        let norm_weight = self.resolve_1d_float(&format!("{prefix}.norm.weight"), vd)?;

        Ok(CloverLinearAttnSpec {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            out_proj,
            conv1d_weight: conv1d_weight.clone(),
            conv_right_weight: CloverBdGdnConvLayout {
                meta: conv_right_meta.clone(),
                normalized_shape: [conv_dim, right_w],
            },
            a_log,
            dt_bias,
            bd_softmax_logit_scale,
            bd_softmax_history_bias,
            bd_softmax_history_c,
            norm_weight,
        })
    }

    /// Resolve all tensors for a GQA `full_attention` layer.
    pub fn resolve_full_attn_layer(
        &self,
        layer_idx: usize,
    ) -> Result<CloverFullAttnSpec, CloverWeightsError> {
        if !self.config.is_full_attention_layer(layer_idx) {
            return Err(CloverWeightsError::InvalidFile {
                path: self.dir.display().to_string(),
                reason: format!("layer {layer_idx} is not full_attention"),
            });
        }
        let prefix = format!("layers.{layer_idx}.self_attn");
        let h = self.config.hidden_size;
        let q_mult = if self.config.attn_output_gate { 2 } else { 1 };
        let q_out = self.config.num_attention_heads * self.config.head_dim * q_mult;
        let kv_out = self.config.num_key_value_heads * self.config.head_dim;
        let o_in = self.config.num_attention_heads * self.config.head_dim;

        let q_proj = self.resolve_linear_exact(&format!("{prefix}.q_proj"), q_out, h)?;
        let k_proj = self.resolve_linear_exact(&format!("{prefix}.k_proj"), kv_out, h)?;
        let v_proj = self.resolve_linear_exact(&format!("{prefix}.v_proj"), kv_out, h)?;
        let o_proj = self.resolve_linear_exact(&format!("{prefix}.o_proj"), h, o_in)?;
        let q_norm =
            self.resolve_1d_float(&format!("{prefix}.q_norm.weight"), self.config.head_dim)?;
        let k_norm =
            self.resolve_1d_float(&format!("{prefix}.k_norm.weight"), self.config.head_dim)?;

        Ok(CloverFullAttnSpec {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        })
    }

    /// Resolve only the routed MoE experts (`switch_mlp`, fused `experts.gate_up_proj`,
    /// or per-expert) for decoder layer `layer_idx`.
    pub fn resolve_moe_experts(
        &self,
        layer_idx: usize,
    ) -> Result<CloverMoeExpertLayout, CloverWeightsError> {
        let e = self.config.num_experts;
        let h = self.config.hidden_size;
        let inter = self.config.moe_intermediate_size;
        let mlp_prefix = format!("layers.{layer_idx}.mlp");

        if self
            .resolve_tensor(&format!("{mlp_prefix}.switch_mlp.gate_proj.weight"))
            .is_some()
        {
            let gate = self.resolve_stacked_text_linear(
                &format!("{mlp_prefix}.switch_mlp.gate_proj"),
                e,
                inter,
                h,
            )?;
            let up = self.resolve_stacked_text_linear(
                &format!("{mlp_prefix}.switch_mlp.up_proj"),
                e,
                inter,
                h,
            )?;
            let down = self.resolve_stacked_text_linear(
                &format!("{mlp_prefix}.switch_mlp.down_proj"),
                e,
                h,
                inter,
            )?;
            Ok(CloverMoeExpertLayout::SwitchMlp {
                gate: Box::new(gate),
                up: Box::new(up),
                down: Box::new(down),
            })
        } else if self
            .resolve_tensor(&format!("{mlp_prefix}.switch_mlp.gate_up_proj.weight"))
            .is_some()
        {
            let gate_up = self.resolve_stacked_fused_expert(
                &format!("{mlp_prefix}.switch_mlp.gate_up_proj"),
                e,
                2 * inter,
                h,
            )?;
            let down = self.resolve_stacked_fused_expert(
                &format!("{mlp_prefix}.switch_mlp.down_proj"),
                e,
                h,
                inter,
            )?;
            Ok(CloverMoeExpertLayout::FusedGateUp {
                gate_up: Box::new(gate_up),
                down: Box::new(down),
                split_mode: GateUpSplitMode::SplitHalves,
            })
        } else if self
            .resolve_tensor(&format!("{mlp_prefix}.experts.gate_up_proj.weight"))
            .is_some()
            || self
                .resolve_tensor(&format!("{mlp_prefix}.experts.gate_up_proj"))
                .is_some()
        {
            let gate_up = self.resolve_stacked_fused_expert(
                &format!("{mlp_prefix}.experts.gate_up_proj"),
                e,
                2 * inter,
                h,
            )?;
            let down = self.resolve_stacked_fused_expert(
                &format!("{mlp_prefix}.experts.down_proj"),
                e,
                h,
                inter,
            )?;
            Ok(CloverMoeExpertLayout::FusedGateUp {
                gate_up: Box::new(gate_up),
                down: Box::new(down),
                split_mode: GateUpSplitMode::SplitHalves,
            })
        } else if self
            .resolve_tensor(&format!("{mlp_prefix}.experts.0.gate_proj.weight"))
            .is_some()
        {
            let mut eg = Vec::with_capacity(e);
            let mut eu = Vec::with_capacity(e);
            let mut ed = Vec::with_capacity(e);
            for expert_idx in 0..e {
                eg.push(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.experts.{expert_idx}.gate_proj"),
                    inter,
                    h,
                )?);
                eu.push(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.experts.{expert_idx}.up_proj"),
                    inter,
                    h,
                )?);
                ed.push(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.experts.{expert_idx}.down_proj"),
                    h,
                    inter,
                )?);
            }
            Ok(CloverMoeExpertLayout::PerExpert {
                gate: eg,
                up: eu,
                down: ed,
            })
        } else {
            Err(CloverWeightsError::MissingTensor {
                name: format!(
                    "{}{mlp_prefix}.switch_mlp.gate_proj.weight (or experts.gate_up_proj)",
                    self.text_prefix
                ),
            })
        }
    }

    /// Resolve router, routed experts (`switch_mlp`, fused `experts.gate_up_proj`, or
    /// per-expert), and optional shared expert for decoder layer `layer_idx`.
    pub fn resolve_moe_layer(
        &self,
        layer_idx: usize,
    ) -> Result<CloverMoeLayerSpec, CloverWeightsError> {
        let e = self.config.num_experts;
        let h = self.config.hidden_size;
        let mlp_prefix = format!("layers.{layer_idx}.mlp");

        let gate = self.resolve_linear_exact(&format!("{mlp_prefix}.gate"), e, h)?;
        let experts = self.resolve_moe_experts(layer_idx)?;

        let (
            shared_expert_gate_proj,
            shared_expert_up_proj,
            shared_expert_down_proj,
            shared_expert_gate,
        ) = if self.config.num_shared_experts > 0 {
            let s_inter = self.config.shared_expert_intermediate_size;
            (
                Some(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.shared_expert.gate_proj"),
                    s_inter,
                    h,
                )?),
                Some(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.shared_expert.up_proj"),
                    s_inter,
                    h,
                )?),
                Some(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.shared_expert.down_proj"),
                    h,
                    s_inter,
                )?),
                Some(self.resolve_linear_exact(
                    &format!("{mlp_prefix}.shared_expert_gate"),
                    1,
                    h,
                )?),
            )
        } else {
            (None, None, None, None)
        };

        Ok(CloverMoeLayerSpec {
            gate,
            experts,
            shared_expert_gate_proj,
            shared_expert_up_proj,
            shared_expert_down_proj,
            shared_expert_gate,
        })
    }

    /// Resolve all tensors for decoder layer `layer_idx`.
    pub fn resolve_layer(&self, layer_idx: usize) -> Result<CloverLayerSpec, CloverWeightsError> {
        let layer_type = self.config.layer_types.get(layer_idx).ok_or_else(|| {
            CloverWeightsError::InvalidFile {
                path: self.dir.display().to_string(),
                reason: format!(
                    "layer_idx {layer_idx} >= num_hidden_layers {}",
                    self.config.num_hidden_layers
                ),
            }
        })?;
        let h = self.config.hidden_size;
        let input_layernorm =
            self.resolve_1d_float(&format!("layers.{layer_idx}.input_layernorm.weight"), h)?;
        let post_attention_layernorm = self.resolve_1d_float(
            &format!("layers.{layer_idx}.post_attention_layernorm.weight"),
            h,
        )?;
        let attn = match layer_type {
            CloverLayerType::LinearAttention => {
                CloverLayerAttnSpec::Linear(Box::new(self.resolve_linear_attn_layer(layer_idx)?))
            }
            CloverLayerType::FullAttention => {
                CloverLayerAttnSpec::Full(Box::new(self.resolve_full_attn_layer(layer_idx)?))
            }
        };
        let moe = self.resolve_moe_layer(layer_idx)?;
        Ok(CloverLayerSpec {
            layer_idx,
            input_layernorm,
            post_attention_layernorm,
            attn,
            moe,
        })
    }

    /// Build NVMe `MoeSlotPool` streaming metadata (per-expert disk spans +
    /// [`MoeSlotPrecision`]) across all decoder layers.
    pub fn moe_stream_specs(&self) -> Result<Vec<CloverMoeLayerStreamSpec>, CloverWeightsError> {
        let mut specs = Vec::with_capacity(self.config.num_hidden_layers);
        for layer_idx in 0..self.config.num_hidden_layers {
            let experts = self.resolve_moe_experts(layer_idx)?;
            let e = self.config.num_experts;
            let h = self.config.hidden_size;
            let inter = self.config.moe_intermediate_size;
            let (precision, expert_spans) = build_layer_stream_spans(&experts, e, h, inter)?;
            let bytes_per_expert = precision.bytes_per_expert()?;
            let total_expert_bytes = bytes_per_expert.saturating_mul(e);
            specs.push(CloverMoeLayerStreamSpec {
                layer_idx,
                num_experts: e,
                top_k: self.config.num_experts_per_tok,
                hidden_size: h,
                intermediate_size: inter,
                precision,
                bytes_per_expert,
                total_expert_bytes,
                expert_spans,
            });
        }
        Ok(specs)
    }

    /// Compute Context-First Default-Lazy MoE residency plan via
    /// `blocks::plan_moe_residency_context_first`.
    pub fn plan_expert_residency(
        &self,
        recommended_max_working_set_bytes: u64,
        total_uma_bytes: u64,
        fixed_non_expert_bytes: usize,
        shared_staging_bytes: usize,
        policy: ExpertResidencyPolicy,
    ) -> Result<UmaResidencyPlan, CloverWeightsError> {
        self.plan_expert_residency_context_first(
            recommended_max_working_set_bytes,
            total_uma_bytes,
            fixed_non_expert_bytes,
            shared_staging_bytes,
            policy,
            None,
            None,
        )
    }

    /// Compute Context-First Default-Lazy MoE residency plan with an optional
    /// [`ExpertResidencyPolicy::Auto`]-only pool byte cap and optional v2
    /// [`ExpertHotsetProfile`] for concave marginal-miss-bytes slot allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_expert_residency_context_first(
        &self,
        recommended_max_working_set_bytes: u64,
        total_uma_bytes: u64,
        fixed_non_expert_bytes: usize,
        shared_staging_bytes: usize,
        policy: ExpertResidencyPolicy,
        auto_expert_pool_cap_bytes: Option<usize>,
        hotset_profile: Option<&ExpertHotsetProfile>,
    ) -> Result<UmaResidencyPlan, CloverWeightsError> {
        let stream_specs = self.moe_stream_specs()?;
        let layer_specs: Vec<LayerExpertSpec> = stream_specs
            .iter()
            .map(|s| LayerExpertSpec {
                num_experts: s.num_experts,
                top_k: s.top_k,
                bytes_per_expert: s.bytes_per_expert,
                visit_weight: 1,
            })
            .collect();
        let inputs = ContextFirstResidencyInputs::new(
            recommended_max_working_set_bytes,
            total_uma_bytes,
            fixed_non_expert_bytes,
            shared_staging_bytes,
            layer_specs,
            policy,
        )
        .with_auto_expert_pool_cap_bytes(auto_expert_pool_cap_bytes)
        .with_hotset_profile(hotset_profile);
        Ok(plan_moe_residency_context_first(&inputs)?)
    }

    /// Resolve a 2D linear module by relative suffix (e.g. `"layers.0.self_attn.q_proj"`).
    pub fn resolve_linear_exact(
        &self,
        module_suffix: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<LinearTensorSpec, CloverWeightsError> {
        let weight = self
            .resolve_tensor(&format!("{module_suffix}.weight"))
            .ok_or_else(|| CloverWeightsError::MissingTensor {
                name: format!("{}{module_suffix}.weight", self.text_prefix),
            })?;
        let base = weight
            .name
            .strip_suffix(".weight")
            .unwrap_or(&weight.name)
            .to_owned();
        self.resolve_linear_by_base(&base, expected_out, expected_in)
    }

    /// Materialize CPU bytes for a 2D linear weight normalized to `BF16`, `F32`, or
    /// `Q{4,5,6,8}G64` (`BF16` scales/biases), expanding `G128 -> G64` when needed.
    pub fn load_linear_g64_bytes(
        &self,
        spec: &LinearTensorSpec,
    ) -> Result<LoadedLinearBytes, CloverWeightsError> {
        match spec.format {
            LinearFormat::Bf16 => Ok(LoadedLinearBytes::Bf16 {
                weight: self.read_tensor_bytes(&spec.weight)?.into_owned(),
            }),
            LinearFormat::F32 => Ok(LoadedLinearBytes::F32 {
                weight: self.read_tensor_bytes(&spec.weight)?.into_owned(),
            }),
            LinearFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            } => {
                let s_meta =
                    spec.scales
                        .as_ref()
                        .ok_or_else(|| CloverWeightsError::MissingTensor {
                            name: format!("{}.scales", spec.module_key),
                        })?;
                let b_meta =
                    spec.biases
                        .as_ref()
                        .ok_or_else(|| CloverWeightsError::MissingTensor {
                            name: format!("{}.biases", spec.module_key),
                        })?;
                let weight = self.read_tensor_bytes(&spec.weight)?.into_owned();
                let s_raw = self.read_tensor_bytes(s_meta)?;
                let b_raw = self.read_tensor_bytes(b_meta)?;
                match group_size {
                    QUANT_GROUP_64 => Ok(LoadedLinearBytes::AffineG64 {
                        bits,
                        weight,
                        scales_bf16: cast_metadata_to_bf16(&s_raw, scale_dtype, s_meta.elements())?,
                        biases_bf16: cast_metadata_to_bf16(&b_raw, scale_dtype, b_meta.elements())?,
                        expanded_from_g128: false,
                    }),
                    QUANT_GROUP_128 => {
                        let groups_128 = spec.in_features / QUANT_GROUP_128;
                        Ok(LoadedLinearBytes::AffineG64 {
                            bits,
                            weight,
                            scales_bf16: expand_g128_metadata_to_g64_bf16(
                                &s_raw,
                                scale_dtype,
                                spec.out_features,
                                groups_128,
                            )?,
                            biases_bf16: expand_g128_metadata_to_g64_bf16(
                                &b_raw,
                                scale_dtype,
                                spec.out_features,
                                groups_128,
                            )?,
                            expanded_from_g128: true,
                        })
                    }
                    other => Err(CloverWeightsError::UnsupportedQuant {
                        name: spec.module_key.clone(),
                        reason: format!("unsupported group_size {other}"),
                    }),
                }
            }
        }
    }

    fn resolve_required_tensor(&self, suffix: &str) -> Result<&TensorMeta, CloverWeightsError> {
        self.resolve_tensor(suffix)
            .ok_or_else(|| CloverWeightsError::MissingTensor {
                name: format!("{}{suffix}", self.text_prefix),
            })
    }

    fn resolve_1d_float(
        &self,
        suffix: &str,
        expected_len: usize,
    ) -> Result<TensorMeta, CloverWeightsError> {
        let meta = self.resolve_required_tensor(suffix)?;
        if !meta.dtype.is_float() {
            return Err(CloverWeightsError::DtypeMismatch {
                name: meta.name.clone(),
                expected: "BF16, F16, or F32".to_owned(),
                actual: meta.dtype,
            });
        }
        if meta.shape != [expected_len] {
            return Err(CloverWeightsError::ShapeMismatch {
                name: meta.name.clone(),
                expected: format!("[{expected_len}]"),
                actual: meta.shape.clone(),
            });
        }
        Ok(meta.clone())
    }

    fn resolve_linear_by_base(
        &self,
        base: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<LinearTensorSpec, CloverWeightsError> {
        let weight = self
            .tensors
            .get(&format!("{base}.weight"))
            .ok_or_else(|| CloverWeightsError::MissingTensor {
                name: format!("{base}.weight"),
            })?
            .clone();
        let scales = self.tensors.get(&format!("{base}.scales")).cloned();
        let biases = self.tensors.get(&format!("{base}.biases")).cloned();

        if scales.is_none() && biases.is_none() {
            let format = match weight.dtype {
                Dtype::Bf16 => LinearFormat::Bf16,
                Dtype::F32 => LinearFormat::F32,
                other => {
                    return Err(CloverWeightsError::DtypeMismatch {
                        name: weight.name,
                        expected: "BF16 or F32".to_owned(),
                        actual: other,
                    });
                }
            };
            if weight.shape != [expected_out, expected_in] {
                return Err(CloverWeightsError::ShapeMismatch {
                    name: weight.name,
                    expected: format!("[{expected_out}, {expected_in}]"),
                    actual: weight.shape,
                });
            }
            return Ok(LinearTensorSpec {
                module_key: base.to_owned(),
                out_features: expected_out,
                in_features: expected_in,
                format,
                weight,
                scales: None,
                biases: None,
            });
        }

        if weight.dtype != Dtype::U32 {
            return Err(CloverWeightsError::DtypeMismatch {
                name: weight.name,
                expected: "U32 (affine quantized)".to_owned(),
                actual: weight.dtype,
            });
        }
        let s_meta = scales.ok_or_else(|| CloverWeightsError::MissingTensor {
            name: format!("{base}.scales"),
        })?;
        let b_meta = biases.ok_or_else(|| CloverWeightsError::MissingTensor {
            name: format!("{base}.biases"),
        })?;
        let (bits, group_size, scale_dtype) = infer_and_validate_affine(
            base,
            &weight.shape,
            &s_meta,
            &b_meta,
            &[expected_out],
            expected_in,
        )?;
        Ok(LinearTensorSpec {
            module_key: base.to_owned(),
            out_features: expected_out,
            in_features: expected_in,
            format: LinearFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            },
            weight,
            scales: Some(s_meta),
            biases: Some(b_meta),
        })
    }

    fn resolve_stacked_text_linear(
        &self,
        module_suffix: &str,
        num_experts: usize,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<StackedLinearSpec, CloverWeightsError> {
        let weight = self
            .resolve_tensor(&format!("{module_suffix}.weight"))
            .ok_or_else(|| CloverWeightsError::MissingTensor {
                name: format!("{}{module_suffix}.weight", self.text_prefix),
            })?
            .clone();
        let base = weight
            .name
            .strip_suffix(".weight")
            .unwrap_or(&weight.name)
            .to_owned();
        let scales = self.tensors.get(&format!("{base}.scales")).cloned();
        let biases = self.tensors.get(&format!("{base}.biases")).cloned();
        self.build_stacked_spec(
            base,
            weight,
            scales,
            biases,
            num_experts,
            expected_out,
            expected_in,
        )
    }

    fn resolve_stacked_fused_expert(
        &self,
        module_suffix: &str,
        num_experts: usize,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<StackedLinearSpec, CloverWeightsError> {
        let (weight, base) =
            if let Some(w) = self.resolve_tensor(&format!("{module_suffix}.weight")) {
                let b = w.name.strip_suffix(".weight").unwrap_or(&w.name).to_owned();
                (w.clone(), b)
            } else if let Some(w) = self.resolve_tensor(module_suffix) {
                (w.clone(), w.name.clone())
            } else {
                return Err(CloverWeightsError::MissingTensor {
                    name: format!("{}{module_suffix}", self.text_prefix),
                });
            };
        let scales = self
            .tensors
            .get(&format!("{base}.scales"))
            .or_else(|| self.tensors.get(&format!("{base}_scales")))
            .cloned();
        let biases = self
            .tensors
            .get(&format!("{base}.biases"))
            .or_else(|| self.tensors.get(&format!("{base}_biases")))
            .cloned();
        self.build_stacked_spec(
            base,
            weight,
            scales,
            biases,
            num_experts,
            expected_out,
            expected_in,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_stacked_spec(
        &self,
        base: String,
        weight: TensorMeta,
        scales: Option<TensorMeta>,
        biases: Option<TensorMeta>,
        num_experts: usize,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<StackedLinearSpec, CloverWeightsError> {
        if scales.is_none() && biases.is_none() {
            let format = match weight.dtype {
                Dtype::Bf16 => LinearFormat::Bf16,
                Dtype::F32 => LinearFormat::F32,
                other => {
                    return Err(CloverWeightsError::DtypeMismatch {
                        name: weight.name,
                        expected: "BF16 or F32".to_owned(),
                        actual: other,
                    });
                }
            };
            if weight.shape != [num_experts, expected_out, expected_in] {
                return Err(CloverWeightsError::ShapeMismatch {
                    name: weight.name,
                    expected: format!("[{num_experts}, {expected_out}, {expected_in}]"),
                    actual: weight.shape,
                });
            }
            return Ok(StackedLinearSpec {
                module_key: base,
                num_experts,
                out_features: expected_out,
                in_features: expected_in,
                format,
                weight,
                scales: None,
                biases: None,
            });
        }
        if weight.dtype != Dtype::U32 {
            return Err(CloverWeightsError::DtypeMismatch {
                name: weight.name,
                expected: "U32 (affine quantized)".to_owned(),
                actual: weight.dtype,
            });
        }
        let s_meta = scales.ok_or_else(|| CloverWeightsError::MissingTensor {
            name: format!("{base}.scales"),
        })?;
        let b_meta = biases.ok_or_else(|| CloverWeightsError::MissingTensor {
            name: format!("{base}.biases"),
        })?;
        let (bits, group_size, scale_dtype) = infer_and_validate_affine(
            &base,
            &weight.shape,
            &s_meta,
            &b_meta,
            &[num_experts, expected_out],
            expected_in,
        )?;
        Ok(StackedLinearSpec {
            module_key: base,
            num_experts,
            out_features: expected_out,
            in_features: expected_in,
            format: LinearFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            },
            weight,
            scales: Some(s_meta),
            biases: Some(b_meta),
        })
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct ParsedHeader {
    header_bytes: Vec<u8>,
    data_base: u64,
    file_len: u64,
    format_marker: Option<String>,
    entries: Vec<TensorMeta>,
}

fn slice_expert_span(
    meta: &TensorMeta,
    num_experts: usize,
    expert_idx: usize,
) -> Result<DiskByteSpan, CloverWeightsError> {
    if num_experts == 0 || !meta.byte_len.is_multiple_of(num_experts) {
        return Err(CloverWeightsError::ShapeMismatch {
            name: meta.name.clone(),
            expected: format!("byte_len divisible by num_experts ({num_experts})"),
            actual: vec![meta.byte_len],
        });
    }
    let stride = meta.byte_len / num_experts;
    let file_offset = meta
        .file_offset
        .checked_add((expert_idx * stride) as u64)
        .ok_or_else(|| CloverWeightsError::InvalidFile {
            path: meta.name.clone(),
            reason: "expert file_offset overflow".to_owned(),
        })?;
    Ok(DiskByteSpan {
        shard_index: meta.shard_index,
        file_offset,
        byte_len: stride,
    })
}

fn whole_tensor_span(meta: &TensorMeta) -> DiskByteSpan {
    DiskByteSpan {
        shard_index: meta.shard_index,
        file_offset: meta.file_offset,
        byte_len: meta.byte_len,
    }
}

fn format_to_slot_precision(
    format: LinearFormat,
    hidden_size: usize,
    intermediate_size: usize,
) -> Result<MoeSlotPrecision, CloverWeightsError> {
    match format {
        LinearFormat::Bf16 => Ok(MoeSlotPrecision::from_bf16_geometry(
            hidden_size,
            intermediate_size,
        )?),
        LinearFormat::F32 => Ok(MoeSlotPrecision::from_f32_geometry(
            hidden_size,
            intermediate_size,
        )?),
        LinearFormat::Affine { bits, .. } => Ok(MoeSlotPrecision::from_affine_geometry(
            bits.bits(),
            hidden_size,
            intermediate_size,
        )?),
    }
}

fn build_layer_stream_spans(
    layout: &CloverMoeExpertLayout,
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> Result<(MoeSlotPrecision, Vec<CloverExpertDiskSpans>), CloverWeightsError> {
    match layout {
        CloverMoeExpertLayout::SwitchMlp { gate, up, down } => {
            let precision = format_to_slot_precision(gate.format, hidden_size, intermediate_size)?;
            let mut spans = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                spans.push(CloverExpertDiskSpans {
                    expert_idx: e,
                    gate: Some(slice_expert_span(&gate.weight, num_experts, e)?),
                    up: Some(slice_expert_span(&up.weight, num_experts, e)?),
                    gate_up: None,
                    down: slice_expert_span(&down.weight, num_experts, e)?,
                    gate_scales: gate
                        .scales
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    gate_biases: gate
                        .biases
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    up_scales: up
                        .scales
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    up_biases: up
                        .biases
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    gate_up_scales: None,
                    gate_up_biases: None,
                    down_scales: down
                        .scales
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    down_biases: down
                        .biases
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                });
            }
            Ok((precision, spans))
        }
        CloverMoeExpertLayout::FusedGateUp {
            gate_up,
            down,
            split_mode: _,
        } => {
            let precision =
                format_to_slot_precision(gate_up.format, hidden_size, intermediate_size)?;
            let mut spans = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                spans.push(CloverExpertDiskSpans {
                    expert_idx: e,
                    gate: None,
                    up: None,
                    gate_up: Some(slice_expert_span(&gate_up.weight, num_experts, e)?),
                    down: slice_expert_span(&down.weight, num_experts, e)?,
                    gate_scales: None,
                    gate_biases: None,
                    up_scales: None,
                    up_biases: None,
                    gate_up_scales: gate_up
                        .scales
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    gate_up_biases: gate_up
                        .biases
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    down_scales: down
                        .scales
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                    down_biases: down
                        .biases
                        .as_ref()
                        .map(|m| slice_expert_span(m, num_experts, e))
                        .transpose()?,
                });
            }
            Ok((precision, spans))
        }
        CloverMoeExpertLayout::PerExpert { gate, up, down } => {
            let first = gate
                .first()
                .ok_or_else(|| CloverWeightsError::MissingTensor {
                    name: "experts.0.gate_proj.weight".to_owned(),
                })?;
            let precision = format_to_slot_precision(first.format, hidden_size, intermediate_size)?;
            let mut spans = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                spans.push(CloverExpertDiskSpans {
                    expert_idx: e,
                    gate: Some(whole_tensor_span(&gate[e].weight)),
                    up: Some(whole_tensor_span(&up[e].weight)),
                    gate_up: None,
                    down: whole_tensor_span(&down[e].weight),
                    gate_scales: gate[e].scales.as_ref().map(whole_tensor_span),
                    gate_biases: gate[e].biases.as_ref().map(whole_tensor_span),
                    up_scales: up[e].scales.as_ref().map(whole_tensor_span),
                    up_biases: up[e].biases.as_ref().map(whole_tensor_span),
                    gate_up_scales: None,
                    gate_up_biases: None,
                    down_scales: down[e].scales.as_ref().map(whole_tensor_span),
                    down_biases: down[e].biases.as_ref().map(whole_tensor_span),
                });
            }
            Ok((precision, spans))
        }
    }
}

fn infer_and_validate_affine(
    base: &str,
    weight_shape: &[usize],
    scales: &TensorMeta,
    biases: &TensorMeta,
    leading_dims: &[usize],
    expected_in: usize,
) -> Result<(QuantBits, usize, Dtype), CloverWeightsError> {
    let rank = leading_dims.len() + 1;
    if weight_shape.len() != rank || &weight_shape[..leading_dims.len()] != leading_dims {
        return Err(CloverWeightsError::ShapeMismatch {
            name: format!("{base}.weight"),
            expected: format!("{leading_dims:?} + [packed_cols]"),
            actual: weight_shape.to_vec(),
        });
    }
    if scales.shape.len() != rank || &scales.shape[..leading_dims.len()] != leading_dims {
        return Err(CloverWeightsError::ShapeMismatch {
            name: scales.name.clone(),
            expected: format!("{leading_dims:?} + [groups]"),
            actual: scales.shape.clone(),
        });
    }
    if biases.shape != scales.shape {
        return Err(CloverWeightsError::ShapeMismatch {
            name: biases.name.clone(),
            expected: format!("{:?}", scales.shape),
            actual: biases.shape.clone(),
        });
    }
    if !scales.dtype.is_float() {
        return Err(CloverWeightsError::DtypeMismatch {
            name: scales.name.clone(),
            expected: "BF16, F16, or F32".to_owned(),
            actual: scales.dtype,
        });
    }
    if biases.dtype != scales.dtype {
        return Err(CloverWeightsError::DtypeMismatch {
            name: biases.name.clone(),
            expected: format!("{:?} (matching scales)", scales.dtype),
            actual: biases.dtype,
        });
    }

    let groups = scales.shape[leading_dims.len()];
    if groups == 0 || !expected_in.is_multiple_of(groups) {
        return Err(CloverWeightsError::UnsupportedQuant {
            name: base.to_owned(),
            reason: format!("in_features {expected_in} not divisible by scale groups {groups}"),
        });
    }
    let group_size = expected_in / groups;
    if group_size != QUANT_GROUP_64 && group_size != QUANT_GROUP_128 {
        return Err(CloverWeightsError::UnsupportedQuant {
            name: base.to_owned(),
            reason: format!("unsupported affine group_size {group_size}, expected 64 or 128"),
        });
    }

    let packed_cols = weight_shape[leading_dims.len()];
    let bits = [QuantBits::Q4, QuantBits::Q5, QuantBits::Q6, QuantBits::Q8]
        .into_iter()
        .find(|b| expected_in.is_multiple_of(32) && b.packed_words(expected_in) == packed_cols)
        .ok_or_else(|| CloverWeightsError::UnsupportedQuant {
            name: base.to_owned(),
            reason: format!(
                "packed weight cols {packed_cols} do not match Q4/Q5/Q6/Q8 for in_features={expected_in}"
            ),
        })?;

    Ok((bits, group_size, scales.dtype))
}

fn is_pad_tensor_name(name: &str) -> bool {
    name.starts_with(PAD_PREFIX)
}

fn is_routed_expert_tensor_name(name: &str) -> bool {
    name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.")
}

fn is_scalar_or_1d_norm_exempt(name: &str, shape: &[usize]) -> bool {
    shape.len() == 1
        && (name.ends_with(".A_log")
            || name.ends_with(".dt_bias")
            || name.ends_with(".bd_softmax_logit_scale")
            || name.ends_with(".bd_softmax_history_bias")
            || name.ends_with(".bd_softmax_history_c")
            || name.ends_with("_norm.weight")
            || name.ends_with(".layernorm.weight")
            || name.ends_with(".norm.weight"))
}

fn detect_text_prefix(tensors: &BTreeMap<String, TensorMeta>) -> String {
    for prefix in [
        "model.language_model.",
        "language_model.model.",
        "model.",
        "language_model.",
    ] {
        let probe_embed = format!("{prefix}embed_tokens.weight");
        let probe_layer = format!("{prefix}layers.0.");
        if tensors.contains_key(&probe_embed) || tensors.keys().any(|k| k.starts_with(&probe_layer))
        {
            return prefix.to_owned();
        }
    }
    "model.".to_owned()
}

fn detect_norm_weight_centering(
    config: &CloverMoeConfig,
    tensors: &BTreeMap<String, TensorMeta>,
    format_markers: &[String],
) -> NormWeightCentering {
    if let Some(explicit) = config.norm_weight_centering.as_deref() {
        match explicit {
            "one_centered" | "OneCentered" => return NormWeightCentering::OneCentered,
            "zero_centered" | "ZeroCentered" => return NormWeightCentering::ZeroCentered,
            _ => {}
        }
    }
    for marker in format_markers {
        if marker == "one_centered" || marker == "mlx" {
            return NormWeightCentering::OneCentered;
        }
        if marker == "zero_centered" {
            return NormWeightCentering::ZeroCentered;
        }
    }
    // Check `conv1d.weight` axis layout: `[C, K, 1]` indicates MLX/Genie converted
    // checkpoints (`OneCentered`); `[C, 1, K]` indicates raw HF PyTorch layout (`ZeroCentered`).
    for (k, meta) in tensors {
        if k.ends_with(".linear_attn.conv1d.weight") && meta.shape.len() == 3 {
            if meta.shape[2] == 1 && meta.shape[1] > 1 {
                return NormWeightCentering::OneCentered;
            }
            if meta.shape[1] == 1 && meta.shape[2] > 1 {
                return NormWeightCentering::ZeroCentered;
            }
        }
    }
    // Fallback structural signals when `conv1d.weight` is absent.
    if tensors.keys().any(|k| k.contains(".mlp.switch_mlp.")) {
        return NormWeightCentering::OneCentered;
    }
    if tensors.keys().any(|k| k.contains(".mlp.experts.")) {
        return NormWeightCentering::ZeroCentered;
    }
    if config.quantization.is_some() || tensors.keys().any(|k| k.ends_with(".scales")) {
        return NormWeightCentering::OneCentered;
    }
    NormWeightCentering::ZeroCentered
}

fn discover_shards(dir: &Path) -> Result<Vec<String>, CloverWeightsError> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path).map_err(|source| CloverWeightsError::Io {
            path: index_path.display().to_string(),
            source,
        })?;
        let index: SafetensorsIndex =
            serde_json::from_str(&raw).map_err(|err| CloverWeightsError::Parse {
                path: index_path.display().to_string(),
                reason: err.to_string(),
            })?;
        let mut unique = BTreeSet::new();
        for shard in index.weight_map.values() {
            validate_relative_shard_name(shard, &index_path)?;
            unique.insert(shard.clone());
        }
        if unique.is_empty() {
            return Err(CloverWeightsError::InvalidFile {
                path: index_path.display().to_string(),
                reason: "weight_map is empty".to_owned(),
            });
        }
        return Ok(unique.into_iter().collect());
    }
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec!["model.safetensors".to_owned()]);
    }
    Err(CloverWeightsError::InvalidFile {
        path: dir.display().to_string(),
        reason: "expected model.safetensors.index.json or model.safetensors".to_owned(),
    })
}

fn validate_relative_shard_name(name: &str, index_path: &Path) -> Result<(), CloverWeightsError> {
    let p = Path::new(name);
    if name.is_empty() || p.is_absolute() {
        return Err(CloverWeightsError::InvalidFile {
            path: index_path.display().to_string(),
            reason: format!("invalid shard path '{name}'"),
        });
    }
    for comp in p.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(CloverWeightsError::InvalidFile {
                path: index_path.display().to_string(),
                reason: format!("disallowed path component in shard '{name}'"),
            });
        }
    }
    Ok(())
}

fn parse_safetensors_header(
    path: &Path,
    shard_index: usize,
) -> Result<ParsedHeader, CloverWeightsError> {
    let path_str = path.display().to_string();
    let mut file = File::open(path).map_err(|source| CloverWeightsError::Io {
        path: path_str.clone(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| CloverWeightsError::Io {
            path: path_str.clone(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(CloverWeightsError::InvalidFile {
            path: path_str,
            reason: "file shorter than 8-byte safetensors header length".to_owned(),
        });
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| CloverWeightsError::Io {
            path: path_str.clone(),
            source,
        })?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len =
        usize::try_from(header_len_u64).map_err(|_| CloverWeightsError::InvalidFile {
            path: path_str.clone(),
            reason: "header length overflows usize".to_owned(),
        })?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES || 8u64 + header_len_u64 > file_len {
        return Err(CloverWeightsError::InvalidFile {
            path: path_str,
            reason: format!(
                "invalid safetensors header length {header_len_u64} (file_len={file_len})"
            ),
        });
    }
    let mut header_bytes = vec![0u8; header_len];
    file.seek(SeekFrom::Start(8))
        .map_err(|source| CloverWeightsError::Io {
            path: path_str.clone(),
            source,
        })?;
    file.read_exact(&mut header_bytes)
        .map_err(|source| CloverWeightsError::Io {
            path: path_str.clone(),
            source,
        })?;

    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|err| CloverWeightsError::Parse {
            path: path_str.clone(),
            reason: err.to_string(),
        })?;
    let data_base = 8u64 + header_len_u64;
    let payload_len = file_len - data_base;
    let mut format_marker = None;
    let mut entries = Vec::with_capacity(raw_map.len());

    for (name, val) in raw_map {
        if name == "__metadata__" {
            if let Some(obj) = val.as_object() {
                if let Some(marker) = obj
                    .get("norm_weight_centering")
                    .or_else(|| obj.get("format"))
                    .and_then(|v| v.as_str())
                {
                    format_marker = Some(marker.to_owned());
                }
            }
            continue;
        }
        let raw: RawHeaderEntry =
            serde_json::from_value(val).map_err(|err| CloverWeightsError::Parse {
                path: path_str.clone(),
                reason: format!("tensor '{name}': {err}"),
            })?;
        let dtype = Dtype::parse(&raw.dtype).ok_or_else(|| CloverWeightsError::Parse {
            path: path_str.clone(),
            reason: format!("tensor '{name}' has unsupported dtype '{}'", raw.dtype),
        })?;
        let [start, end] = raw.data_offsets;
        if end < start || end > payload_len {
            return Err(CloverWeightsError::InvalidFile {
                path: path_str.clone(),
                reason: format!(
                    "tensor '{name}' offsets [{start}, {end}] out of payload range 0..={payload_len}"
                ),
            });
        }
        let byte_len =
            usize::try_from(end - start).map_err(|_| CloverWeightsError::InvalidFile {
                path: path_str.clone(),
                reason: format!("tensor '{name}' byte_len overflows usize"),
            })?;
        let elements =
            Dtype::checked_elements(&raw.shape).ok_or_else(|| CloverWeightsError::InvalidFile {
                path: path_str.clone(),
                reason: format!("tensor '{name}' shape {:?} overflows usize", raw.shape),
            })?;
        let expected_bytes =
            elements
                .checked_mul(dtype.width())
                .ok_or_else(|| CloverWeightsError::InvalidFile {
                    path: path_str.clone(),
                    reason: format!("tensor '{name}' byte count overflows usize"),
                })?;
        if byte_len != expected_bytes {
            return Err(CloverWeightsError::InvalidFile {
                path: path_str.clone(),
                reason: format!(
                    "tensor '{name}' byte length {byte_len} disagrees with shape {:?} * {:?} ({expected_bytes})",
                    raw.shape, dtype
                ),
            });
        }
        entries.push(TensorMeta {
            name,
            shard_index,
            dtype,
            shape: raw.shape,
            file_offset: data_base + start,
            byte_len,
        });
    }

    Ok(ParsedHeader {
        header_bytes,
        data_base,
        file_len,
        format_marker,
        entries,
    })
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}
