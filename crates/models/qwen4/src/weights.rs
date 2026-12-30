#![forbid(unsafe_code)]

//! Zero-copy safetensors weight loader for `qwen4_moe` / `qwen4_moe_text`.
//!
//! Key capabilities:
//! - Resolves all observed key prefix layouts (`model.*`,
//!   `model.language_model.*`, `language_model.model.*`).
//! - Supports `BF16` and affine `Q4`/`Q5`/`Q6`/`Q8` weights with native
//!   `group_size = 64` as well as loader-side `G128 -> G64` 2x scale/bias
//!   expansion (zero repacking of `U32` weight words, `F32`/`F16` -> `BF16`
//!   cast as needed).
//! - Resolves both folded (`input_mix_weight_down [hc_lowrank + hc_count, hc*H]`)
//!   and separate (`input_mix_weight_down [hc_lowrank, hc*H]` +
//!   `block_inject_weight [hc_count, hc*H]`) hyper-connection checkpoints.
//! - Resolves `switch_mlp.*`, fused `experts.gate_up_proj`/`experts.down_proj`,
//!   and per-expert `experts.{e}.*` MoE layouts.
//! - Keeps multi-gigabyte Per-Layer N-gram Embedding (`PLE`) tables lazily
//!   memory-mapped on disk (`PleMmapTable`) across sharded-flat, per-head, and
//!   single-flat layouts (`BF16`, `F16`, `F32`, or affine `Q4/Q5/Q6/Q8` with
//!   `group_size` in `{32, 64, 128}`) and accounts `ple_disk_bytes` separately
//!   from `gpu_weight_bytes`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use blocks::gguf::{
    discover_gguf_shards_with_auxiliary, GgmlType, GgufError, GgufShardSet, GgufShardTensor,
    PLE_TENSOR_NAME,
};
pub use blocks::NormWeightCentering;
use metal::io::ShardReadSpan;
use metal::nn::gated_hc::{RowCacheAffineBits, RowCacheAffineG64Format, RowCacheScaleDtype};
use metal::nn::ggml_linear::{GgmlWeight, GgmlWeightFormat};
use metal::nn::linear_dispatch::{HardwareTier, LinearWeight};
use metal::nn::moe::GgmlMoeFormat;
use metal::nn::moe_pool::MoeSlotPrecision;
use metal::nn::quant_tensor::{
    encode_bf16_repack_planar_g64, encode_q6_repack_planar_g64, encode_q8_repack_planar_g64,
    planar_bf16_layout, planar_q6_layout, planar_q8_layout, repack_bf16_planar_cpu,
    repack_bf16_to_planar, repack_q6_planar_cpu, repack_q6_to_planar, repack_q8_planar_cpu,
    repack_q8_to_planar, PlanarAffineWeight, PlanarBf16Weight, PlanarQ6Weight, PlanarQ8Weight,
    PlanarSiblingWeight, BF16_PLANAR_GEMV_R1_F32_KERNEL, BF16_REPACK_PLANAR_G64_KERNEL,
    Q6_REPACK_PLANAR_G64_KERNEL, Q8_REPACK_PLANAR_G64_KERNEL,
};
use metal::nn::{Buffer, Device, Encoder, GpuError, MxuQ4Weight};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::{
    Qwen4Config, Qwen4ConfigError, Qwen4LayerType, QUANT_GROUP_128, QUANT_GROUP_32, QUANT_GROUP_64,
};
use crate::mmap::{open_nocache_readonly, MappedShard};
use crate::ple::{GgufPleFormat, GgufPleTensor, PleError, PleHashSpec};

/// Prefix of alignment-padding entries emitted by `tools/convert`.
pub const PAD_PREFIX: &str = "__genie_align_";

/// Required byte alignment for zero-copy GPU weight buffers (`uint4`/`float4`/BF16
/// vectorized loads in Metal linear, embedding, and MoE kernels).
pub const WEIGHT_BUFFER_ALIGNMENT: usize = 16;

/// Required byte alignment for zero-copy GPU affine `scales`/`biases` buffers
/// (satisfies 2-byte linear kernels and 4-byte fast MoE alignment checks).
pub const SCALE_BUFFER_ALIGNMENT: usize = 4;

/// Version tag framing [`Qwen4Weights::weight_identity`].
const WEIGHT_IDENTITY_VERSION: &str = "genie.qwen4-weight-identity/1";

/// Maximum accepted safetensors JSON header length (`128 MiB`).
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;

/// Supported safetensors element dtypes for Qwen4 checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// 32-bit unsigned integer (packed affine quantized words).
    U32,
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer (PLE metadata tensors).
    I64,
    /// 32-bit IEEE float.
    F32,
    /// 16-bit IEEE float.
    F16,
    /// 16-bit Brain Float (`BF16`).
    Bf16,
    /// 8-bit unsigned integer (alignment padding).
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

/// Errors produced while opening, validating, or reading Qwen4 checkpoints.
#[derive(Debug)]
pub enum Qwen4WeightError {
    Config(Qwen4ConfigError),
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
    Gguf(GgufError),
    Ple(Box<PleError>),
    Gpu(GpuError),
}

impl fmt::Display for Qwen4WeightError {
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
            Self::Gguf(err) => write!(f, "GGUF weight error: {err}"),
            Self::Ple(err) => write!(f, "PLE weight error: {err}"),
            Self::Gpu(err) => write!(f, "Metal GPU error: {err}"),
        }
    }
}

impl std::error::Error for Qwen4WeightError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            Self::Io { source, .. } => Some(source),
            Self::Gguf(err) => Some(err),
            Self::Ple(err) => Some(err),
            Self::Gpu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<Qwen4ConfigError> for Qwen4WeightError {
    fn from(err: Qwen4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<GgufError> for Qwen4WeightError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<PleError> for Qwen4WeightError {
    fn from(err: PleError) -> Self {
        Self::Ple(Box::new(err))
    }
}

impl From<GpuError> for Qwen4WeightError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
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
    /// Affine quantized (`U32` packed words + floating-point `scales` and `biases`).
    ///
    /// GPU linear kernels consume `group_size = 64` with `BF16` scales/biases;
    /// `group_size = 128` tensors expand 2x at load time via
    /// [`expand_g128_metadata_to_g64_bf16`] without repacking `U32` words.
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

/// Which hyper-connection slot within a decoder layer is being resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcSlotKind {
    Attn,
    Mlp,
}

impl HcSlotKind {
    const fn field_name(self) -> &'static str {
        match self {
            Self::Attn => "attn_hyper_connection",
            Self::Mlp => "mlp_hyper_connection",
        }
    }
}

/// Projection layout for a hyper-connection block's down/inject matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HcProjectionLayout {
    /// Separate `input_mix_weight_down [hc_lowrank, hc*H]` and
    /// `block_inject_weight [hc_count, hc*H]` tensors.
    Separate {
        down: Box<LinearTensorSpec>,
        inject: Box<LinearTensorSpec>,
    },
    /// Folded `input_mix_weight_down [hc_lowrank + hc_count, hc*H]`, where rows
    /// `0..hc_lowrank` are `down` and rows `hc_lowrank..hc_lowrank + hc_count`
    /// are `inject`.
    Folded {
        down_and_inject: Box<LinearTensorSpec>,
    },
    /// Final `hyper_connection_mixer` before `lm_head` (no `block_inject_weight`).
    MixOnly { down: Box<LinearTensorSpec> },
}

/// Complete resolved weights for one hyper-connection module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HcLayerSpec {
    pub hc_norm: TensorMeta,
    pub input_mix_up: LinearTensorSpec,
    pub down_and_inject: HcProjectionLayout,
}

/// Resolved routed-expert storage layout for one MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoeExpertLayout {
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
    },
    /// Unstacked per-expert `mlp.experts.{0..E-1}.{gate_proj,up_proj,down_proj}`.
    PerExpert {
        gate: Vec<LinearTensorSpec>,
        up: Vec<LinearTensorSpec>,
        down: Vec<LinearTensorSpec>,
    },
}

/// Validated on-disk shard read span(s) for one expert's `gate`, `up`, or `down`
/// projection, preserving source `group_size` and `scale_dtype` for lazy on-miss
/// `G128 -> G64` and `F16/F32 -> BF16` metadata normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProjectionSpans {
    /// Contiguous dense `BF16` expert projection weight.
    Bf16 { weight: ShardReadSpan },
    /// Affine quantized expert projection (`U32` packed words always DMA directly;
    /// `scales`/`biases` DMA directly when `group_size == 64 && scale_dtype == Bf16`,
    /// otherwise read via `PreadTransport` and normalized on CPU).
    Affine {
        bits: QuantBits,
        group_size: usize,
        scale_dtype: Dtype,
        out_features: usize,
        in_features: usize,
        packed: ShardReadSpan,
        scales: ShardReadSpan,
        biases: ShardReadSpan,
    },
    /// Raw block-quantized GGML MoE expert projection (`IQ1_S`..`IQ4_XS`, `IQ4_NL`,
    /// `Q2_0`, `MXFP4`) streamed directly into `MoeSlotPrecision::RawSplit` slots.
    Ggml {
        format: GgmlMoeFormat,
        span: ShardReadSpan,
        slot_stride_bytes: usize,
        row_stride_bytes: usize,
    },
}

impl ExpertProjectionSpans {
    /// Whether this projection requires CPU-side `G128 -> G64` expansion or
    /// `F16/F32 -> BF16` metadata casting after DMA of packed `U32` words.
    pub const fn needs_cpu_metadata_norm(&self) -> bool {
        match *self {
            Self::Bf16 { .. } | Self::Ggml { .. } => false,
            Self::Affine {
                group_size,
                scale_dtype,
                ..
            } => group_size != QUANT_GROUP_64 || !matches!(scale_dtype, Dtype::Bf16),
        }
    }

    /// Raw on-disk byte length of this expert projection (weight + metadata).
    pub const fn on_disk_bytes(&self) -> usize {
        match *self {
            Self::Bf16 { weight } => weight.byte_len,
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.byte_len + scales.byte_len + biases.byte_len,
            Self::Ggml { span, .. } => span.byte_len,
        }
    }

    /// Primary `(shard_index, file_offset)` key for sequential NVMe read sorting.
    pub const fn primary_disk_key(&self) -> (usize, u64) {
        match *self {
            Self::Bf16 { weight } => (weight.shard_index, weight.file_offset),
            Self::Affine { packed, .. } => (packed.shard_index, packed.file_offset),
            Self::Ggml { span, .. } => (span.shard_index, span.file_offset),
        }
    }

    /// Normalize raw on-disk `(scales, biases)` bytes for this single expert
    /// projection into native `G64` `BF16` metadata (`[out_features, in_features / 64]`
    /// `u16` little-endian).
    pub fn normalize_metadata_to_bf16(
        &self,
        raw_scales: &[u8],
        raw_biases: &[u8],
    ) -> Result<(Vec<u8>, Vec<u8>), Qwen4WeightError> {
        match *self {
            Self::Bf16 { .. } | Self::Ggml { .. } => Err(Qwen4WeightError::UnsupportedQuant {
                name: "expert_metadata".to_owned(),
                reason: "BF16/GGML expert projection has no scale/bias metadata".to_owned(),
            }),
            Self::Affine {
                group_size,
                scale_dtype,
                out_features,
                in_features,
                ..
            } => match group_size {
                QUANT_GROUP_64 => {
                    let count = out_features
                        .checked_mul(in_features / QUANT_GROUP_64)
                        .ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
                            name: "expert_metadata".to_owned(),
                            reason: "G64 metadata element count overflow".to_owned(),
                        })?;
                    Ok((
                        cast_metadata_to_bf16(raw_scales, scale_dtype, count)?,
                        cast_metadata_to_bf16(raw_biases, scale_dtype, count)?,
                    ))
                }
                QUANT_GROUP_128 => {
                    let groups_128 = in_features / QUANT_GROUP_128;
                    Ok((
                        expand_g128_metadata_to_g64_bf16(
                            raw_scales,
                            scale_dtype,
                            out_features,
                            groups_128,
                        )?,
                        expand_g128_metadata_to_g64_bf16(
                            raw_biases,
                            scale_dtype,
                            out_features,
                            groups_128,
                        )?,
                    ))
                }
                other => Err(Qwen4WeightError::UnsupportedQuant {
                    name: "expert_metadata".to_owned(),
                    reason: format!(
                        "streamed MoE expert metadata supports group_size 64 or 128, got {other}"
                    ),
                }),
            },
        }
    }
}

/// Validated on-disk spans for one routed expert (`gate`, `up`, `down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertDiskSpans {
    pub gate: ExpertProjectionSpans,
    pub up: ExpertProjectionSpans,
    pub down: ExpertProjectionSpans,
}

impl ExpertDiskSpans {
    /// Whether any projection of this expert requires CPU metadata normalization.
    pub const fn needs_cpu_metadata_norm(&self) -> bool {
        self.gate.needs_cpu_metadata_norm()
            || self.up.needs_cpu_metadata_norm()
            || self.down.needs_cpu_metadata_norm()
    }

    /// Raw on-disk byte length summed across `gate`, `up`, and `down`.
    pub const fn on_disk_bytes(&self) -> usize {
        self.gate.on_disk_bytes() + self.up.on_disk_bytes() + self.down.on_disk_bytes()
    }

    /// Earliest `(shard_index, file_offset)` across this expert's three projections.
    pub fn primary_disk_key(&self) -> (usize, u64) {
        self.gate
            .primary_disk_key()
            .min(self.up.primary_disk_key())
            .min(self.down.primary_disk_key())
    }
}

/// Validated per-layer, per-expert on-disk byte-span index for zero-staging
/// native `SplitAffine` / `SplitBf16` MoE streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerExpertDiskIndex {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub precision: MoeSlotPrecision,
    /// Exact post-normalization GPU slot footprint per expert (`precision.bytes_per_expert()`).
    pub bytes_per_expert: usize,
    /// Raw on-disk byte sum of all routed expert tensors in this layer.
    pub on_disk_total_bytes: usize,
    /// Whether any expert in this layer needs lazy CPU `G128 -> G64` or `F16/F32 -> BF16`
    /// metadata normalization on miss.
    pub needs_cpu_metadata_norm: bool,
    pub experts: Vec<ExpertDiskSpans>,
}

impl LayerExpertDiskIndex {
    /// Borrow the validated disk spans for routed expert `expert_id`.
    pub fn expert(&self, expert_id: usize) -> Result<&ExpertDiskSpans, Qwen4WeightError> {
        self.experts
            .get(expert_id)
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: format!("layer_{}", self.layer_idx),
                reason: format!(
                    "expert_id {expert_id} out of bounds for num_experts {}",
                    self.num_experts
                ),
            })
    }

    /// Primary `(shard_index, file_offset)` key for `expert_id` (used to sort NVMe reads).
    pub fn primary_disk_key(&self, expert_id: usize) -> (usize, u64) {
        self.experts
            .get(expert_id)
            .map_or((usize::MAX, u64::MAX), ExpertDiskSpans::primary_disk_key)
    }

    /// Total post-normalization GPU bytes for all experts in this layer.
    pub fn gpu_total_bytes(&self) -> Result<usize, Qwen4WeightError> {
        self.num_experts
            .checked_mul(self.bytes_per_expert)
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: format!("layer_{}", self.layer_idx),
                reason: "layer routed expert GPU byte size overflow".to_owned(),
            })
    }
}

/// CPU-materialized bytes for a linear weight normalized to Genie's native
/// `BF16` or `Q{4,5,6,8}G64` (`BF16` scales/biases) layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadedLinearBytes {
    Bf16 {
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

/// Metal GPU weight handle for a linear projection (`BF16`, `Q{4,5,6,8}G64`, Apple10 `MxuQ4`,
/// Apple10 64-column `PlanarBf16`, block-quantized `Ggml`, or lossless `F32`).
pub enum GpuLinearWeight {
    Bf16 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
    AffineG64(GpuAffineWeight),
    MxuQ4(MxuQ4Weight),
    PlanarBf16(PlanarBf16Weight),
    /// Block-quantized GGML weight (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`,
    /// `IQ4_NL`, `IQ3_S`, `Q2_0`) addressed inside a shared whole-shard zero-copy
    /// `MTLBuffer` (or compact dense buffer in streamed-MoE mode).
    Ggml {
        format: GgmlWeightFormat,
        shard_index: usize,
        byte_offset: u64,
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
    /// Lossless FP32 2D linear weight `[out_features, in_features]` (used for small
    /// GGUF router, HC, QSA indexer, and GDN gate/alpha/beta matrices stored in `F32`
    /// or losslessly promoted from `F16` -> `F32` at load time).
    F32 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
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
            | Self::Ggml {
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
            Self::MxuQ4(mxu) => (mxu.out_features, mxu.in_features),
            Self::PlanarBf16(planar) => (planar.out_features, planar.in_features),
        }
    }

    /// Returns `true` when backed by a block-quantized GGML tensor.
    pub const fn is_ggml(&self) -> bool {
        matches!(self, Self::Ggml { .. })
    }

    /// Borrow the [`GgmlWeightFormat`] when backed by a block-quantized GGML tensor.
    pub const fn ggml_format(&self) -> Option<GgmlWeightFormat> {
        match *self {
            Self::Ggml { format, .. } => Some(format),
            _ => None,
        }
    }

    /// Borrow a [`GgmlWeight`] descriptor when backed by a block-quantized GGML tensor.
    pub fn as_ggml_weight(&self) -> Option<GgmlWeight<'_>> {
        match self {
            Self::Ggml {
                format,
                byte_offset,
                weight,
                ..
            } => Some(GgmlWeight::new(*format, weight, *byte_offset)),
            _ => None,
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
            Self::AffineG64(aff) => f
                .debug_tuple("GpuLinearWeight::AffineG64")
                .field(aff)
                .finish(),
            Self::MxuQ4(mxu) => f
                .debug_struct("GpuLinearWeight::MxuQ4")
                .field("out_features", &mxu.out_features)
                .field("in_features", &mxu.in_features)
                .field("packed_bytes", &mxu.packed.len())
                .field("meta_bytes", &mxu.meta.len())
                .finish(),
            Self::PlanarBf16(planar) => f
                .debug_struct("GpuLinearWeight::PlanarBf16")
                .field("out_features", &planar.out_features)
                .field("in_features", &planar.in_features)
                .field("storage_bytes", &planar.storage.len())
                .finish(),
            Self::Ggml {
                format,
                shard_index,
                byte_offset,
                weight,
                out_features,
                in_features,
            } => f
                .debug_struct("GpuLinearWeight::Ggml")
                .field("format", format)
                .field("shard_index", shard_index)
                .field("byte_offset", byte_offset)
                .field("shard_bytes", &weight.len())
                .field("out_features", out_features)
                .field("in_features", in_features)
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
        }
    }
}

/// Default safety reserve (`1 GiB`) kept free in unified memory for KV pages,
/// activations, and command buffers when deriving a [`PlanarRepackBudget`] from
/// [`Device::uma_headroom_bytes`].
pub const DEFAULT_PLANAR_UMA_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Unified-memory budget controller guarding load-time 64-column planar `Q6`/`Q8`
/// repacking.
///
/// Tracks remaining extra UMA capacity above the safety reserve so streaming
/// per-layer planar repacking falls back cleanly to zero-copy `AffineG64` views
/// whenever allocating planar buffers or transient repack scratch would exceed
/// budget.
#[derive(Debug, Clone)]
pub struct PlanarRepackBudget {
    remaining_extra_bytes: u64,
    allocated_extra_bytes: u64,
    reserve_bytes: u64,
    explicit_cap: bool,
    repacked_count: usize,
    fallback_count: usize,
}

impl PlanarRepackBudget {
    /// Derive a hardware-sensed planar repack budget from `device.uma_headroom_bytes()`
    /// minus [`DEFAULT_PLANAR_UMA_RESERVE_BYTES`].
    pub fn from_device(device: &Device) -> Self {
        Self::from_device_with_reserve(device, DEFAULT_PLANAR_UMA_RESERVE_BYTES)
    }

    /// Derive a hardware-sensed planar repack budget from `device.uma_headroom_bytes()`
    /// minus `reserve_bytes`.
    pub fn from_device_with_reserve(device: &Device, reserve_bytes: u64) -> Self {
        let remaining_extra_bytes = device.uma_headroom_bytes().saturating_sub(reserve_bytes);
        Self {
            remaining_extra_bytes,
            allocated_extra_bytes: 0,
            reserve_bytes,
            explicit_cap: false,
            repacked_count: 0,
            fallback_count: 0,
        }
    }

    /// Construct an explicit maximum extra-byte budget (used by tests and strict
    /// memory-cap configurations to trigger deterministic zero-copy fallback).
    pub const fn with_max_extra_bytes(max_extra_bytes: u64) -> Self {
        Self {
            remaining_extra_bytes: max_extra_bytes,
            allocated_extra_bytes: 0,
            reserve_bytes: 0,
            explicit_cap: true,
            repacked_count: 0,
            fallback_count: 0,
        }
    }

    /// Remaining extra bytes available for net planar allocations.
    pub const fn remaining_extra_bytes(&self) -> u64 {
        self.remaining_extra_bytes
    }

    /// Net extra resident GPU bytes allocated by load-time planar repacking.
    pub const fn allocated_extra_bytes(&self) -> u64 {
        self.allocated_extra_bytes
    }

    /// Number of projections repacked into 64-col planar layout under this budget.
    pub const fn repacked_count(&self) -> usize {
        self.repacked_count
    }

    /// Number of eligible `Q6`/`Q8` projections that fell back to `AffineG64`.
    pub const fn fallback_count(&self) -> usize {
        self.fallback_count
    }

    fn current_limit(&self, device: &Device) -> u64 {
        if self.explicit_cap {
            self.remaining_extra_bytes
        } else {
            self.remaining_extra_bytes.min(
                device
                    .uma_headroom_bytes()
                    .saturating_sub(self.reserve_bytes),
            )
        }
    }

    /// Check and reserve `planar_bytes` when the source tensor lives inside a
    /// pinned zero-copy safetensors shard `MTLBuffer` (steady-state extra memory
    /// equals `planar_bytes`).
    pub fn try_reserve_zero_copy_repack(&mut self, device: &Device, planar_bytes: usize) -> bool {
        let needed = planar_bytes as u64;
        if needed > self.current_limit(device) {
            self.fallback_count += 1;
            return false;
        }
        self.remaining_extra_bytes = self.remaining_extra_bytes.saturating_sub(needed);
        self.allocated_extra_bytes = self.allocated_extra_bytes.saturating_add(needed);
        self.repacked_count += 1;
        true
    }

    /// Check and reserve net extra bytes when converting an owned [`GpuAffineWeight`]
    /// on GPU and immediately dropping its source `(weight, scales, biases)` buffers:
    /// transient peak needs `planar_bytes` while both buffers coexist for one repack
    /// command buffer, and steady-state consumes `planar_bytes.saturating_sub(released_source_bytes)`.
    pub fn try_reserve_owned_gpu_repack(
        &mut self,
        device: &Device,
        planar_bytes: usize,
        released_source_bytes: usize,
    ) -> bool {
        let transient_peak = planar_bytes as u64;
        if transient_peak > self.current_limit(device) {
            self.fallback_count += 1;
            return false;
        }
        let net_steady = planar_bytes.saturating_sub(released_source_bytes) as u64;
        self.remaining_extra_bytes = self.remaining_extra_bytes.saturating_sub(net_steady);
        self.allocated_extra_bytes = self.allocated_extra_bytes.saturating_add(net_steady);
        self.repacked_count += 1;
        true
    }

    /// Check and reserve net extra bytes when streaming a non-zero-copy shard tensor
    /// directly through the CPU planar repacker into one final GPU buffer without
    /// ever allocating un-repacked GPU source buffers.
    pub fn try_reserve_streaming_cpu_repack(
        &mut self,
        device: &Device,
        planar_bytes: usize,
        avoided_source_gpu_bytes: usize,
    ) -> bool {
        let net_extra = planar_bytes.saturating_sub(avoided_source_gpu_bytes) as u64;
        if net_extra > self.current_limit(device) {
            self.fallback_count += 1;
            return false;
        }
        self.remaining_extra_bytes = self.remaining_extra_bytes.saturating_sub(net_extra);
        self.allocated_extra_bytes = self.allocated_extra_bytes.saturating_add(net_extra);
        self.repacked_count += 1;
        true
    }
}

/// Metal GPU weight handle supporting load-time 64-column planar `Q6G64`/`Q8G64`/`BF16`
/// alongside zero-copy `AffineG64`, `BF16`, and Apple10 `MxuQ4`.
pub enum GpuPlanarOrAffineWeight {
    Bf16 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
    AffineG64(GpuAffineWeight),
    MxuQ4(MxuQ4Weight),
    Planar(PlanarAffineWeight),
    PlanarBf16(PlanarBf16Weight),
}

impl GpuPlanarOrAffineWeight {
    /// Logical `(out_features, in_features)` dimensions of this projection.
    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Bf16 {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
            Self::AffineG64(aff) => (aff.out_features, aff.in_features),
            Self::MxuQ4(mxu) => (mxu.out_features, mxu.in_features),
            Self::Planar(p) => p.shape(),
            Self::PlanarBf16(p) => (p.out_features, p.in_features),
        }
    }

    /// Whether this projection was repacked into 64-column planar layout (`Q6G64`, `Q8G64`, or `BF16`).
    pub const fn is_planar(&self) -> bool {
        matches!(self, Self::Planar(_) | Self::PlanarBf16(_))
    }

    /// Borrow as a unified [`LinearWeight`] for `encode_linear` / `encode_linear_typed`
    /// (`None` only for `MxuQ4`, which dispatches through MXU encoders).
    pub fn as_linear_weight(&self) -> Option<LinearWeight<'_>> {
        match self {
            Self::Bf16 { weight, .. } => Some(LinearWeight::Bf16 { weight }),
            Self::AffineG64(aff) => Some(match aff.bits {
                QuantBits::Q4 => LinearWeight::Q4G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                QuantBits::Q5 => LinearWeight::Q5G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                QuantBits::Q6 => LinearWeight::Q6G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                QuantBits::Q8 => LinearWeight::Q8G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
            }),
            Self::Planar(PlanarAffineWeight::Q6(w)) => Some(LinearWeight::Q6G64Planar(w)),
            Self::Planar(PlanarAffineWeight::Q8(w)) => Some(LinearWeight::Q8G64Planar(w)),
            Self::Planar(PlanarAffineWeight::Bf16(w)) | Self::PlanarBf16(w) => {
                Some(LinearWeight::Bf16Planar(w))
            }
            Self::MxuQ4(_) => None,
        }
    }

    /// Borrow as a [`PlanarSiblingWeight`] for fused multi-segment sibling prefill
    /// (`q|k|v`, `qkv|z|ab`, `gate|up`) when backed by `PlanarQ6`, `PlanarQ8`, `PlanarBf16`, or `Bf16`.
    pub fn as_planar_sibling_weight(&self) -> Option<PlanarSiblingWeight<'_>> {
        match self {
            Self::Planar(PlanarAffineWeight::Q6(w)) => Some(PlanarSiblingWeight::PlanarQ6(w)),
            Self::Planar(PlanarAffineWeight::Q8(w)) => Some(PlanarSiblingWeight::PlanarQ8(w)),
            Self::Planar(PlanarAffineWeight::Bf16(w)) | Self::PlanarBf16(w) => {
                Some(PlanarSiblingWeight::PlanarBf16(w))
            }
            Self::Bf16 {
                out_features,
                in_features,
                weight,
            } => Some(PlanarSiblingWeight::DenseBf16 {
                weight,
                out_features: *out_features,
                in_features: *in_features,
            }),
            Self::AffineG64(_) | Self::MxuQ4(_) => None,
        }
    }
}

impl From<GpuLinearWeight> for GpuPlanarOrAffineWeight {
    fn from(value: GpuLinearWeight) -> Self {
        match value {
            GpuLinearWeight::Bf16 {
                out_features,
                in_features,
                weight,
            } => Self::Bf16 {
                out_features,
                in_features,
                weight,
            },
            GpuLinearWeight::AffineG64(aff) => Self::AffineG64(aff),
            GpuLinearWeight::MxuQ4(mxu) => Self::MxuQ4(mxu),
            GpuLinearWeight::PlanarBf16(planar) => Self::PlanarBf16(planar),
            GpuLinearWeight::Ggml { .. } | GpuLinearWeight::F32 { .. } => {
                unreachable!("GGML/F32 linear weights do not enter SafeTensors planar repack")
            }
        }
    }
}

impl fmt::Debug for GpuPlanarOrAffineWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bf16 {
                out_features,
                in_features,
                weight,
            } => f
                .debug_struct("GpuPlanarOrAffineWeight::Bf16")
                .field("out_features", out_features)
                .field("in_features", in_features)
                .field("weight_bytes", &weight.len())
                .finish(),
            Self::AffineG64(aff) => f
                .debug_tuple("GpuPlanarOrAffineWeight::AffineG64")
                .field(aff)
                .finish(),
            Self::MxuQ4(mxu) => f
                .debug_struct("GpuPlanarOrAffineWeight::MxuQ4")
                .field("out_features", &mxu.out_features)
                .field("in_features", &mxu.in_features)
                .finish(),
            Self::Planar(p) => f
                .debug_tuple("GpuPlanarOrAffineWeight::Planar")
                .field(p)
                .finish(),
            Self::PlanarBf16(p) => f
                .debug_tuple("GpuPlanarOrAffineWeight::PlanarBf16")
                .field(p)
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
        // Subnormal binary16: (-1)^s * 2^-14 * (frac / 1024).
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
) -> Result<Vec<u8>, Qwen4WeightError> {
    if !dtype.is_float() {
        return Err(Qwen4WeightError::DtypeMismatch {
            name: "quant_metadata".to_owned(),
            expected: "BF16, F16, or F32".to_owned(),
            actual: dtype,
        });
    }
    let width = dtype.width();
    let expected_bytes =
        count
            .checked_mul(width)
            .ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
                name: "quant_metadata".to_owned(),
                reason: "metadata byte size overflow".to_owned(),
            })?;
    if raw.len() != expected_bytes {
        return Err(Qwen4WeightError::ShapeMismatch {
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
/// `group_size = 64` `BF16` metadata `[rows, groups_128 * 2]` by repeating each
/// group scalar twice along the K-group axis and casting `F32`/`F16` -> `BF16`.
///
/// One group of 128 weights with `(scale, bias)` is mathematically identical to
/// two consecutive groups of 64 weights sharing `(scale, bias)`. Packed `U32`
/// weight words require zero repacking.
pub fn expand_g128_metadata_to_g64_bf16(
    raw: &[u8],
    dtype: Dtype,
    rows: usize,
    groups_128: usize,
) -> Result<Vec<u8>, Qwen4WeightError> {
    if !dtype.is_float() {
        return Err(Qwen4WeightError::DtypeMismatch {
            name: "g128_metadata".to_owned(),
            expected: "BF16, F16, or F32".to_owned(),
            actual: dtype,
        });
    }
    let width = dtype.width();
    let total_src =
        rows.checked_mul(groups_128)
            .ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
                name: "g128_metadata".to_owned(),
                reason: "rows * groups_128 overflow".to_owned(),
            })?;
    let expected_bytes =
        total_src
            .checked_mul(width)
            .ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
                name: "g128_metadata".to_owned(),
                reason: "source byte length overflow".to_owned(),
            })?;
    if raw.len() != expected_bytes {
        return Err(Qwen4WeightError::ShapeMismatch {
            name: "g128_metadata".to_owned(),
            expected: format!("{expected_bytes} bytes ({rows} x {groups_128} x {width})"),
            actual: vec![raw.len()],
        });
    }
    let out_bytes = total_src
        .checked_mul(4) // 2x groups * 2 bytes per BF16
        .ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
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
///
/// Works for `bits` in `{4, 5, 6, 8}` and any `group_size` dividing `width`
/// (`32`, `64`, `128`). Supports bit-packed streams crossing `u32` word
/// boundaries (`Q5`, `Q6`).
pub fn dequantize_affine_row_f32(
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    bits: QuantBits,
    group_size: usize,
    scale_dtype: Dtype,
    dst: &mut [f32],
) -> Result<(), Qwen4WeightError> {
    let width = dst.len();
    if width == 0 || !width.is_multiple_of(group_size) || !width.is_multiple_of(32) {
        return Err(Qwen4WeightError::UnsupportedQuant {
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
        return Err(Qwen4WeightError::ShapeMismatch {
            name: "affine_row.weight".to_owned(),
            expected: format!("{expected_packed_bytes} bytes"),
            actual: vec![packed_bytes.len()],
        });
    }
    if scales_bytes.len() != expected_meta_bytes || biases_bytes.len() != expected_meta_bytes {
        return Err(Qwen4WeightError::ShapeMismatch {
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
// Mmap-backed lazy PLE N-gram table
// ---------------------------------------------------------------------------

/// Backing format of one PLE n-gram shard or head table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleRowFormat {
    Float(Dtype),
    Affine {
        bits: QuantBits,
        group_size: usize,
        scale_dtype: Dtype,
    },
}

/// Physical layout discovered for a layer's PLE `ngram_embedding` tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleMmapLayout {
    /// Flat global row space partitioned across `ngram_embedding.shards.{0..N-1}`
    /// or `ngram_embedding.shard_{0..N-1}`.
    ShardedFlat { shard_count: usize },
    /// One dedicated table per n-gram head (`ngram_embedding.{0..H-1}`).
    PerHead { head_count: usize },
    /// Single flat table (`ngram_embedding.weight`).
    SingleFlat,
}

#[derive(Debug, Clone)]
struct PleTableSegment {
    row_start: usize,
    row_count: usize,
    row_width: usize,
    format: PleRowFormat,
    weight: TensorMeta,
    scales: Option<TensorMeta>,
    biases: Option<TensorMeta>,
}

/// Lazy mmap-backed Per-Layer N-gram Embedding (`PLE`) row reader.
///
/// Only the requested rows are faulted from the memory-mapped safetensors
/// shards; the full multi-gigabyte tables are never copied into RAM or GPU
/// buffers.
#[derive(Debug)]
pub struct PleMmapTable {
    layer_idx: usize,
    layout: PleMmapLayout,
    row_count: usize,
    row_width: usize,
    disk_bytes: u64,
    segments: Vec<PleTableSegment>,
    uniform_affine_g64_format: Option<RowCacheAffineG64Format>,
    /// Uncached (`F_NOCACHE`) shard file handles indexed by `shard_index` so
    /// random PLE row lookups bypass the OS page cache and allow multi-gigabyte
    /// PLE safetensors shards to unmap completely after model load.
    nocache_files: Vec<Option<File>>,
    /// Fallback retained shard mappings only when `open_nocache_readonly` is unavailable.
    shards: Vec<Option<Arc<MappedShard>>>,
    /// Optional checkpoint-stored hash multipliers (`layer_multipliers`).
    pub layer_multipliers: Option<Vec<i64>>,
    /// Optional checkpoint-stored per-head offsets (`ngram_heads_offsets`).
    pub ngram_heads_offsets: Option<Vec<i64>>,
    /// Optional checkpoint-stored per-head vocab sizes (`ngram_heads_vocab_sizes`).
    pub ngram_heads_vocab_sizes: Option<Vec<i64>>,
}

impl PleMmapTable {
    /// 0-indexed decoder layer owning this PLE table.
    pub const fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    /// Discovered physical layout.
    pub const fn layout(&self) -> PleMmapLayout {
        self.layout
    }

    /// Total rows across all flat shards (or sum of head vocab sizes for `PerHead`).
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Embedding width per looked-up row (`ple_head_dim`).
    pub const fn row_width(&self) -> usize {
        self.row_width
    }

    /// Total on-disk bytes occupied by this PLE table (weights + optional scales/biases).
    pub const fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }

    fn compute_uniform_affine_g64_format(
        row_width: usize,
        segments: &[PleTableSegment],
    ) -> Option<RowCacheAffineG64Format> {
        if segments.is_empty() || row_width == 0 || !row_width.is_multiple_of(64) {
            return None;
        }
        let mut expected: Option<RowCacheAffineG64Format> = None;
        for seg in segments {
            if seg.row_width != row_width || seg.scales.is_none() || seg.biases.is_none() {
                return None;
            }
            let fmt = match seg.format {
                PleRowFormat::Affine {
                    bits,
                    group_size: 64,
                    scale_dtype,
                } => {
                    let affine_bits = match bits {
                        QuantBits::Q4 => RowCacheAffineBits::Q4,
                        QuantBits::Q5 => RowCacheAffineBits::Q5,
                        QuantBits::Q6 => RowCacheAffineBits::Q6,
                        QuantBits::Q8 => RowCacheAffineBits::Q8,
                    };
                    let affine_scale = match scale_dtype {
                        Dtype::Bf16 => RowCacheScaleDtype::Bf16,
                        Dtype::F16 => RowCacheScaleDtype::F16,
                        _ => return None,
                    };
                    RowCacheAffineG64Format::new(affine_bits, affine_scale)
                }
                _ => return None,
            };
            match expected {
                None => expected = Some(fmt),
                Some(prev) if prev == fmt => {}
                Some(_) => return None,
            }
        }
        expected
    }

    /// Return `Some(format)` when every segment in this table is uniform affine
    /// `G64` (`Q4`, `Q5`, `Q6`, or `Q8` with `group_size == 64` and `BF16` or
    /// `F16` scales/biases) and `row_width` is a positive multiple of `64`.
    pub const fn uniform_affine_g64_format(&self) -> Option<RowCacheAffineG64Format> {
        self.uniform_affine_g64_format
    }

    /// Whether every segment in this table is uniform affine `G64`
    /// (`Q4/Q5/Q6/Q8`, `BF16` or `F16` scales/biases).
    pub fn is_uniform_affine_g64(&self) -> bool {
        self.uniform_affine_g64_format().is_some()
    }

    /// Return `Some(scale_dtype)` when every segment in this table is `Q4G64` with
    /// uniform `BF16` or `F16` scales/biases and a `64`-aligned `row_width`.
    pub fn uniform_q4g64_scale_dtype(&self) -> Option<RowCacheScaleDtype> {
        self.uniform_affine_g64_format()
            .filter(|fmt| fmt.bits == RowCacheAffineBits::Q4)
            .map(|fmt| fmt.scale_dtype)
    }

    /// Whether every segment in this table is uniform `Q4G64` (`BF16` or `F16` scales/biases).
    pub fn is_uniform_q4g64(&self) -> bool {
        self.uniform_q4g64_scale_dtype().is_some()
    }

    /// Read a contiguous range of `count` global flat affine `G64`
    /// (`Q4/Q5/Q6/Q8`, `BF16/F16` scales) rows starting at `row_start` directly
    /// into interleaved `[packed | (s0,b0,s1,b1,...)]` records using bulk
    /// sequential segment reads (`3` syscalls per segment chunk instead of
    /// `3 * count` per-row `pread`s).
    pub fn read_rows_range_interleaved_affine_g64(
        &self,
        row_start: usize,
        count: usize,
        dst_interleaved: &mut [u8],
        scratch_w: &mut Vec<u8>,
        scratch_s: &mut Vec<u8>,
        scratch_b: &mut Vec<u8>,
    ) -> Result<(), Qwen4WeightError> {
        let format =
            self.uniform_affine_g64_format()
                .ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
                    name: format!("ple.layer{}.range", self.layer_idx),
                    reason:
                        "read_rows_range_interleaved_affine_g64 requires uniform Q4/Q5/Q6/Q8 G64 BF16/F16"
                            .to_owned(),
                })?;
        let w_row_bytes = format.packed_bytes_per_row(self.row_width);
        let groups = self.row_width / 64;
        let m_row_bytes = format.meta_bytes_per_row(self.row_width);
        let row_stride = w_row_bytes + m_row_bytes;
        if count == 0 {
            return Ok(());
        }
        if row_start
            .checked_add(count)
            .is_none_or(|end| end > self.row_count)
        {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.range", self.layer_idx),
                expected: format!("<= {}", self.row_count),
                actual: vec![row_start, count],
            });
        }
        let expected_bytes = count * row_stride;
        if dst_interleaved.len() != expected_bytes {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.range_dst", self.layer_idx),
                expected: format!("{expected_bytes}B"),
                actual: vec![dst_interleaved.len()],
            });
        }
        let mut cursor = row_start;
        let end = row_start + count;
        let mut dst_row_offset = 0usize;
        while cursor < end {
            let seg_idx = match self
                .segments
                .binary_search_by_key(&cursor, |seg| seg.row_start)
            {
                Ok(idx) => idx,
                Err(next) => next.saturating_sub(1),
            };
            let seg = &self.segments[seg_idx];
            let local_row = cursor
                .checked_sub(seg.row_start)
                .filter(|&r| r < seg.row_count)
                .ok_or_else(|| Qwen4WeightError::ShapeMismatch {
                    name: format!("ple.layer{}.segment", self.layer_idx),
                    expected: format!(
                        "row_idx in {}..{}",
                        seg.row_start,
                        seg.row_start + seg.row_count
                    ),
                    actual: vec![cursor],
                })?;
            let scale_dtype = match seg.format {
                PleRowFormat::Affine {
                    bits,
                    group_size: 64,
                    scale_dtype: d @ (Dtype::Bf16 | Dtype::F16),
                } if bits.bits() == u32::from(format.bits.bits()) => d,
                other => {
                    return Err(Qwen4WeightError::UnsupportedQuant {
                        name: seg.weight.name.clone(),
                        reason: format!(
                            "read_rows_range_interleaved_affine_g64 expected {:?} G64 BF16/F16, got {other:?}",
                            format.bits
                        ),
                    });
                }
            };
            let s_meta = seg
                .scales
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.scales", seg.weight.name),
                })?;
            let b_meta = seg
                .biases
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.biases", seg.weight.name),
                })?;
            let take = (end - cursor).min(seg.row_count - local_row);
            let sb_row_bytes = groups * scale_dtype.width();
            let w_bytes = take * w_row_bytes;
            let sb_bytes = take * sb_row_bytes;
            scratch_w.resize(w_bytes, 0);
            scratch_s.resize(sb_bytes, 0);
            scratch_b.resize(sb_bytes, 0);
            self.read_ple_span(&seg.weight, local_row * w_row_bytes, w_bytes, scratch_w)?;
            self.read_ple_span(s_meta, local_row * sb_row_bytes, sb_bytes, scratch_s)?;
            self.read_ple_span(b_meta, local_row * sb_row_bytes, sb_bytes, scratch_b)?;
            for i in 0..take {
                let dst = &mut dst_interleaved
                    [(dst_row_offset + i) * row_stride..(dst_row_offset + i + 1) * row_stride];
                dst[..w_row_bytes]
                    .copy_from_slice(&scratch_w[i * w_row_bytes..(i + 1) * w_row_bytes]);
                let dst_m = &mut dst[w_row_bytes..];
                let s_row = &scratch_s[i * sb_row_bytes..(i + 1) * sb_row_bytes];
                let b_row = &scratch_b[i * sb_row_bytes..(i + 1) * sb_row_bytes];
                for g in 0..groups {
                    dst_m[g * 4..g * 4 + 2].copy_from_slice(&s_row[g * 2..g * 2 + 2]);
                    dst_m[g * 4 + 2..g * 4 + 4].copy_from_slice(&b_row[g * 2..g * 2 + 2]);
                }
            }
            cursor += take;
            dst_row_offset += take;
        }
        Ok(())
    }

    /// Read a contiguous range of `count` global flat `Q4G64` rows starting at
    /// `row_start` directly into interleaved `[packed | (s0,b0,s1,b1,...)]` records
    /// using bulk sequential segment reads.
    pub fn read_rows_range_interleaved_q4g64(
        &self,
        row_start: usize,
        count: usize,
        dst_interleaved: &mut [u8],
        scratch_w: &mut Vec<u8>,
        scratch_s: &mut Vec<u8>,
        scratch_b: &mut Vec<u8>,
    ) -> Result<(), Qwen4WeightError> {
        if count == 0 {
            return Ok(());
        }
        if !self.is_uniform_q4g64() {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: format!("ple.layer{}.range", self.layer_idx),
                reason: "read_rows_range_interleaved_q4g64 requires Q4G64 BF16/F16".to_owned(),
            });
        }
        self.read_rows_range_interleaved_affine_g64(
            row_start,
            count,
            dst_interleaved,
            scratch_w,
            scratch_s,
            scratch_b,
        )
    }

    /// Read raw affine `G64` packed payload bytes and interleaved
    /// `(scale_u16, bias_u16)` metadata (`(row_width / 64) * 4` bytes) for global
    /// flat `row_idx` without CPU dequantization.
    pub fn read_row_raw_affine_g64(
        &self,
        row_idx: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        if row_idx >= self.row_count {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.row_idx", self.layer_idx),
                expected: format!("< {}", self.row_count),
                actual: vec![row_idx],
            });
        }
        let seg_idx = match self
            .segments
            .binary_search_by_key(&row_idx, |seg| seg.row_start)
        {
            Ok(idx) => idx,
            Err(next) => next.saturating_sub(1),
        };
        let seg = &self.segments[seg_idx];
        let local_row = row_idx
            .checked_sub(seg.row_start)
            .filter(|&r| r < seg.row_count)
            .ok_or_else(|| Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.segment", self.layer_idx),
                expected: format!(
                    "row_idx in {}..{}",
                    seg.row_start,
                    seg.row_start + seg.row_count
                ),
                actual: vec![row_idx],
            })?;
        self.read_segment_row_raw_affine_g64(seg, local_row, dst_packed, dst_meta)
    }

    /// Read raw affine `G64` packed payload bytes and interleaved
    /// `(scale_u16, bias_u16)` metadata directly for `(head_idx, local_row)`
    /// without CPU dequantization.
    pub fn read_head_row_raw_affine_g64(
        &self,
        head_idx: usize,
        local_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        match self.layout {
            PleMmapLayout::PerHead { head_count } => {
                if head_idx >= head_count {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.head_idx", self.layer_idx),
                        expected: format!("< {head_count}"),
                        actual: vec![head_idx],
                    });
                }
                let seg = &self.segments[head_idx];
                if local_row >= seg.row_count {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.head{head_idx}.local_row", self.layer_idx),
                        expected: format!("< {}", seg.row_count),
                        actual: vec![local_row],
                    });
                }
                self.read_segment_row_raw_affine_g64(seg, local_row, dst_packed, dst_meta)
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                let offset = self
                    .ngram_heads_offsets
                    .as_ref()
                    .and_then(|offs| offs.get(head_idx))
                    .copied()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| Qwen4WeightError::MissingTensor {
                        name: format!(
                            "ple.layer{}.ngram_heads_offsets[{head_idx}]",
                            self.layer_idx
                        ),
                    })?;
                self.read_row_raw_affine_g64(offset + local_row, dst_packed, dst_meta)
            }
        }
    }

    /// Read a single raw affine `G64` component (`part`: `0` = packed weights,
    /// `1` = scales, `2` = biases) for global flat `row_idx` in one `pread` syscall.
    pub fn read_row_raw_affine_g64_part(
        &self,
        row_idx: usize,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        if row_idx >= self.row_count {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.row_idx", self.layer_idx),
                expected: format!("< {}", self.row_count),
                actual: vec![row_idx],
            });
        }
        let seg_idx = match self
            .segments
            .binary_search_by_key(&row_idx, |seg| seg.row_start)
        {
            Ok(idx) => idx,
            Err(next) => next.saturating_sub(1),
        };
        let seg = &self.segments[seg_idx];
        let local_row = row_idx
            .checked_sub(seg.row_start)
            .filter(|&r| r < seg.row_count)
            .ok_or_else(|| Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.segment", self.layer_idx),
                expected: format!(
                    "row_idx in {}..{}",
                    seg.row_start,
                    seg.row_start + seg.row_count
                ),
                actual: vec![row_idx],
            })?;
        self.read_segment_row_raw_affine_g64_part(seg, local_row, part, dst)
    }

    /// Read a single raw affine `G64` component (`part`: `0` = packed weights,
    /// `1` = scales, `2` = biases) for `(head_idx, local_row)` in one `pread` syscall.
    pub fn read_head_row_raw_affine_g64_part(
        &self,
        head_idx: usize,
        local_row: usize,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        match self.layout {
            PleMmapLayout::PerHead { head_count } => {
                if head_idx >= head_count {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.head_idx", self.layer_idx),
                        expected: format!("< {head_count}"),
                        actual: vec![head_idx],
                    });
                }
                let seg = &self.segments[head_idx];
                if local_row >= seg.row_count {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.head{head_idx}.local_row", self.layer_idx),
                        expected: format!("< {}", seg.row_count),
                        actual: vec![local_row],
                    });
                }
                self.read_segment_row_raw_affine_g64_part(seg, local_row, part, dst)
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                let offset = self
                    .ngram_heads_offsets
                    .as_ref()
                    .and_then(|offs| offs.get(head_idx))
                    .copied()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| Qwen4WeightError::MissingTensor {
                        name: format!(
                            "ple.layer{}.ngram_heads_offsets[{head_idx}]",
                            self.layer_idx
                        ),
                    })?;
                self.read_row_raw_affine_g64_part(offset + local_row, part, dst)
            }
        }
    }

    /// Read raw `Q4G64` packed nibbles (`row_width / 2` bytes) and interleaved
    /// `(scale_u16, bias_u16)` metadata (`(row_width / 64) * 4` bytes) for global
    /// flat `row_idx` without CPU dequantization.
    pub fn read_row_raw_q4g64(
        &self,
        row_idx: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        let want_packed = self.row_width / 2;
        let want_meta = (self.row_width / 64) * 4;
        if dst_packed.len() != want_packed || dst_meta.len() != want_meta {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.raw_q4g64", self.layer_idx),
                expected: format!("packed={want_packed}B meta={want_meta}B"),
                actual: vec![dst_packed.len(), dst_meta.len()],
            });
        }
        if !self.is_uniform_q4g64() {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: format!("ple.layer{}.raw_q4g64", self.layer_idx),
                reason: "read_row_raw_q4g64 requires Q4G64 BF16/F16".to_owned(),
            });
        }
        self.read_row_raw_affine_g64(row_idx, dst_packed, dst_meta)
    }

    /// Read raw `Q4G64` packed nibbles and interleaved `(scale_u16, bias_u16)` metadata
    /// directly for `(head_idx, local_row)` without CPU dequantization.
    pub fn read_head_row_raw_q4g64(
        &self,
        head_idx: usize,
        local_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        let want_packed = self.row_width / 2;
        let want_meta = (self.row_width / 64) * 4;
        if dst_packed.len() != want_packed || dst_meta.len() != want_meta {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.head{head_idx}.raw_q4g64", self.layer_idx),
                expected: format!("packed={want_packed}B meta={want_meta}B"),
                actual: vec![dst_packed.len(), dst_meta.len()],
            });
        }
        if !self.is_uniform_q4g64() {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: format!("ple.layer{}.head{head_idx}.raw_q4g64", self.layer_idx),
                reason: "read_head_row_raw_q4g64 requires Q4G64 BF16/F16".to_owned(),
            });
        }
        self.read_head_row_raw_affine_g64(head_idx, local_row, dst_packed, dst_meta)
    }

    /// Read a single raw `Q4G64` component (`part`: `0` = packed nibbles, `1` = scales,
    /// `2` = biases) for global flat `row_idx` in one `pread` syscall.
    pub fn read_row_raw_q4g64_part(
        &self,
        row_idx: usize,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        if !self.is_uniform_q4g64() {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: format!("ple.layer{}.raw_q4g64_part", self.layer_idx),
                reason: "read_row_raw_q4g64_part requires Q4G64 BF16/F16".to_owned(),
            });
        }
        self.read_row_raw_affine_g64_part(row_idx, part, dst)
    }

    /// Read a single raw `Q4G64` component (`part`: `0` = packed nibbles, `1` = scales,
    /// `2` = biases) for `(head_idx, local_row)` in one `pread` syscall.
    pub fn read_head_row_raw_q4g64_part(
        &self,
        head_idx: usize,
        local_row: usize,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        if !self.is_uniform_q4g64() {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: format!("ple.layer{}.head{head_idx}.raw_q4g64_part", self.layer_idx),
                reason: "read_head_row_raw_q4g64_part requires Q4G64 BF16/F16".to_owned(),
            });
        }
        self.read_head_row_raw_affine_g64_part(head_idx, local_row, part, dst)
    }

    fn read_segment_row_raw_affine_g64_part(
        &self,
        seg: &PleTableSegment,
        local_row: usize,
        part: u8,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        let (bits, scale_dtype) = match seg.format {
            PleRowFormat::Affine {
                bits,
                group_size: 64,
                scale_dtype: d @ (Dtype::Bf16 | Dtype::F16),
            } => (bits, d),
            other => {
                return Err(Qwen4WeightError::UnsupportedQuant {
                    name: seg.weight.name.clone(),
                    reason: format!(
                        "read_row_raw_affine_g64_part requires Q4/Q5/Q6/Q8 G64 BF16/F16, got {other:?}"
                    ),
                });
            }
        };
        let groups = seg.row_width / 64;
        let sb_row_bytes = groups * scale_dtype.width();
        match part {
            0 => {
                let w_row_bytes = bits.packed_words(seg.row_width) * 4;
                if dst.len() != w_row_bytes {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.raw_affine_g64.packed", self.layer_idx),
                        expected: format!("{w_row_bytes}B"),
                        actual: vec![dst.len()],
                    });
                }
                self.read_ple_span(&seg.weight, local_row * w_row_bytes, w_row_bytes, dst)
            }
            1 => {
                let s_meta =
                    seg.scales
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.scales", seg.weight.name),
                        })?;
                if dst.len() != sb_row_bytes {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.raw_affine_g64.scales", self.layer_idx),
                        expected: format!("{sb_row_bytes}B"),
                        actual: vec![dst.len()],
                    });
                }
                self.read_ple_span(s_meta, local_row * sb_row_bytes, sb_row_bytes, dst)
            }
            2 => {
                let b_meta =
                    seg.biases
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.biases", seg.weight.name),
                        })?;
                if dst.len() != sb_row_bytes {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.raw_affine_g64.biases", self.layer_idx),
                        expected: format!("{sb_row_bytes}B"),
                        actual: vec![dst.len()],
                    });
                }
                self.read_ple_span(b_meta, local_row * sb_row_bytes, sb_row_bytes, dst)
            }
            other => Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.raw_affine_g64.part", self.layer_idx),
                expected: "0..=2".to_owned(),
                actual: vec![other as usize],
            }),
        }
    }

    fn read_segment_row_raw_affine_g64(
        &self,
        seg: &PleTableSegment,
        local_row: usize,
        dst_packed: &mut [u8],
        dst_meta: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        let (bits, scale_dtype) = match seg.format {
            PleRowFormat::Affine {
                bits,
                group_size: 64,
                scale_dtype: d @ (Dtype::Bf16 | Dtype::F16),
            } => (bits, d),
            other => {
                return Err(Qwen4WeightError::UnsupportedQuant {
                    name: seg.weight.name.clone(),
                    reason: format!(
                        "read_row_raw_affine_g64 requires Q4/Q5/Q6/Q8 G64 BF16/F16, got {other:?}"
                    ),
                });
            }
        };
        let w_row_bytes = bits.packed_words(seg.row_width) * 4;
        let groups = seg.row_width / 64;
        let want_meta = groups * 4;
        if dst_packed.len() != w_row_bytes || dst_meta.len() != want_meta {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.raw_affine_g64", self.layer_idx),
                expected: format!("packed={w_row_bytes}B meta={want_meta}B"),
                actual: vec![dst_packed.len(), dst_meta.len()],
            });
        }
        let s_meta = seg
            .scales
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.scales", seg.weight.name),
            })?;
        let b_meta = seg
            .biases
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.biases", seg.weight.name),
            })?;
        let m_row_bytes = groups * scale_dtype.width();
        let mut s_stack = [0u8; 64];
        let mut b_stack = [0u8; 64];
        let (mut s_heap, mut b_heap);
        let s_row: &mut [u8] = if m_row_bytes <= s_stack.len() {
            &mut s_stack[..m_row_bytes]
        } else {
            s_heap = vec![0u8; m_row_bytes];
            &mut s_heap
        };
        let b_row: &mut [u8] = if m_row_bytes <= b_stack.len() {
            &mut b_stack[..m_row_bytes]
        } else {
            b_heap = vec![0u8; m_row_bytes];
            &mut b_heap
        };
        self.read_ple_span(
            &seg.weight,
            local_row * w_row_bytes,
            w_row_bytes,
            dst_packed,
        )?;
        self.read_ple_span(s_meta, local_row * m_row_bytes, m_row_bytes, s_row)?;
        self.read_ple_span(b_meta, local_row * m_row_bytes, m_row_bytes, b_row)?;
        for g in 0..groups {
            dst_meta[g * 4..g * 4 + 2].copy_from_slice(&s_row[g * 2..g * 2 + 2]);
            dst_meta[g * 4 + 2..g * 4 + 4].copy_from_slice(&b_row[g * 2..g * 2 + 2]);
        }
        Ok(())
    }

    /// Look up one row by global flat `row_idx` (works for `ShardedFlat`,
    /// `SingleFlat`, and `PerHead` via contiguous head offsets) and decode into
    /// `dst` (`dst.len() == self.row_width()`).
    pub fn read_row_f32(&self, row_idx: usize, dst: &mut [f32]) -> Result<(), Qwen4WeightError> {
        if dst.len() != self.row_width {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.row", self.layer_idx),
                expected: format!("[{}]", self.row_width),
                actual: vec![dst.len()],
            });
        }
        if row_idx >= self.row_count {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.row_idx", self.layer_idx),
                expected: format!("< {}", self.row_count),
                actual: vec![row_idx],
            });
        }
        let seg_idx = match self
            .segments
            .binary_search_by_key(&row_idx, |seg| seg.row_start)
        {
            Ok(idx) => idx,
            Err(next) => next.saturating_sub(1),
        };
        let seg = &self.segments[seg_idx];
        let local_row = row_idx
            .checked_sub(seg.row_start)
            .filter(|&r| r < seg.row_count)
            .ok_or_else(|| Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.segment", self.layer_idx),
                expected: format!(
                    "row_idx in {}..{}",
                    seg.row_start,
                    seg.row_start + seg.row_count
                ),
                actual: vec![row_idx],
            })?;
        self.decode_segment_row(seg, local_row, dst)
    }

    /// Look up one row directly from per-head table `head_idx` at `local_row`.
    pub fn read_head_row_f32(
        &self,
        head_idx: usize,
        local_row: usize,
        dst: &mut [f32],
    ) -> Result<(), Qwen4WeightError> {
        if dst.len() != self.row_width {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: format!("ple.layer{}.head{head_idx}.row", self.layer_idx),
                expected: format!("[{}]", self.row_width),
                actual: vec![dst.len()],
            });
        }
        match self.layout {
            PleMmapLayout::PerHead { head_count } => {
                if head_idx >= head_count {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.head_idx", self.layer_idx),
                        expected: format!("< {head_count}"),
                        actual: vec![head_idx],
                    });
                }
                let seg = &self.segments[head_idx];
                if local_row >= seg.row_count {
                    return Err(Qwen4WeightError::ShapeMismatch {
                        name: format!("ple.layer{}.head{head_idx}.local_row", self.layer_idx),
                        expected: format!("< {}", seg.row_count),
                        actual: vec![local_row],
                    });
                }
                self.decode_segment_row(seg, local_row, dst)
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                let offset = self
                    .ngram_heads_offsets
                    .as_ref()
                    .and_then(|offs| offs.get(head_idx))
                    .copied()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| Qwen4WeightError::MissingTensor {
                        name: format!(
                            "ple.layer{}.ngram_heads_offsets[{head_idx}] (use read_row_f32 with computed offset)",
                            self.layer_idx
                        ),
                    })?;
                self.read_row_f32(offset + local_row, dst)
            }
        }
    }

    fn read_ple_span(
        &self,
        meta: &TensorMeta,
        rel_offset: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        let end = rel_offset
            .checked_add(len)
            .filter(|&e| e <= meta.byte_len)
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: meta.name.clone(),
                reason: format!(
                    "PLE row span {rel_offset}..{} exceeds tensor byte_len {}",
                    rel_offset.saturating_add(len),
                    meta.byte_len
                ),
            })?;
        #[cfg(unix)]
        if let Some(Some(file)) = self.nocache_files.get(meta.shard_index) {
            use std::os::unix::fs::FileExt;
            let file_off = meta
                .file_offset
                .checked_add(rel_offset as u64)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: meta.name.clone(),
                    reason: "PLE file_offset overflow".to_owned(),
                })?;
            file.read_exact_at(&mut dst[..len], file_off)
                .map_err(|source| Qwen4WeightError::Io {
                    path: meta.name.clone(),
                    source,
                })?;
            return Ok(());
        }
        let slice = slice_tensor_opt(&self.shards, meta)?;
        dst[..len].copy_from_slice(&slice[rel_offset..end]);
        Ok(())
    }

    fn decode_segment_row(
        &self,
        seg: &PleTableSegment,
        local_row: usize,
        dst: &mut [f32],
    ) -> Result<(), Qwen4WeightError> {
        match seg.format {
            PleRowFormat::Float(dtype) => {
                let elem_bytes = dtype.width();
                let row_bytes = seg.row_width * elem_bytes;
                let start = local_row * row_bytes;
                let mut stack_buf = [0u8; 512];
                let mut heap_buf;
                let raw: &mut [u8] = if row_bytes <= stack_buf.len() {
                    &mut stack_buf[..row_bytes]
                } else {
                    heap_buf = vec![0u8; row_bytes];
                    &mut heap_buf
                };
                self.read_ple_span(&seg.weight, start, row_bytes, raw)?;
                for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(elem_bytes)) {
                    *out = decode_float_le(chunk, dtype);
                }
                Ok(())
            }
            PleRowFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            } => {
                let s_meta =
                    seg.scales
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.scales", seg.weight.name),
                        })?;
                let b_meta =
                    seg.biases
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.biases", seg.weight.name),
                        })?;
                let w_row_bytes = bits.packed_words(seg.row_width) * 4;
                let m_row_bytes = (seg.row_width / group_size) * scale_dtype.width();
                let mut w_stack = [0u8; 256];
                let mut s_stack = [0u8; 64];
                let mut b_stack = [0u8; 64];
                let (mut w_heap, mut s_heap, mut b_heap);
                let w_row: &mut [u8] = if w_row_bytes <= w_stack.len() {
                    &mut w_stack[..w_row_bytes]
                } else {
                    w_heap = vec![0u8; w_row_bytes];
                    &mut w_heap
                };
                let s_row: &mut [u8] = if m_row_bytes <= s_stack.len() {
                    &mut s_stack[..m_row_bytes]
                } else {
                    s_heap = vec![0u8; m_row_bytes];
                    &mut s_heap
                };
                let b_row: &mut [u8] = if m_row_bytes <= b_stack.len() {
                    &mut b_stack[..m_row_bytes]
                } else {
                    b_heap = vec![0u8; m_row_bytes];
                    &mut b_heap
                };
                self.read_ple_span(&seg.weight, local_row * w_row_bytes, w_row_bytes, w_row)?;
                self.read_ple_span(s_meta, local_row * m_row_bytes, m_row_bytes, s_row)?;
                self.read_ple_span(b_meta, local_row * m_row_bytes, m_row_bytes, b_row)?;
                dequantize_affine_row_f32(w_row, s_row, b_row, bits, group_size, scale_dtype, dst)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Safetensors index & Qwen4Weights container
// ---------------------------------------------------------------------------

/// Opened Qwen4 checkpoint with validated config, safetensors metadata,
/// zero-copy `MappedShard` handles, and exact GPU-vs-PLE byte accounting.
#[derive(Debug)]
pub struct Qwen4Weights {
    dir: PathBuf,
    config: Qwen4Config,
    shard_paths: Vec<PathBuf>,
    shards: Vec<Arc<MappedShard>>,
    tensors: BTreeMap<String, TensorMeta>,
    text_prefix: String,
    vision_prefix: Option<String>,
    norm_weight_centering: NormWeightCentering,
    gpu_weight_bytes: u64,
    ple_disk_bytes: u64,
    weight_identity: String,
}

/// Reusable zero-copy Metal buffer upload context derived from [`Qwen4Weights`].
///
/// Maps alignment-eligible non-PLE safetensors shards once via
/// `Device::buffer_zero_copy_readonly` so native `BF16` and `Q{4,5,6,8}G64`
/// weights incur zero CPU copies, while `G128` linear layers keep aligned
/// packed `U32` words zero-copy and expand only small `scales`/`biases`
/// metadata 2x into `G64` `BF16` buffers. Shards whose GPU weights are
/// unaligned (e.g., safetensors headers with `data_base % 16 == 8`) or
/// PLE-dominated skip zero-copy `MTLBuffer` wrapping and read via `F_NOCACHE`
/// `pread` into aligned `MTLBuffer`s so there is no double-residency.
pub struct Qwen4UploadContext<'a> {
    device: &'a Device,
    weights: &'a Qwen4Weights,
    shard_buffers: Vec<Option<Buffer>>,
    nocache_files: Vec<Option<File>>,
    private_min_bytes: Option<usize>,
    private_staging: Mutex<Option<Buffer>>,
}

impl<'a> Qwen4UploadContext<'a> {
    /// Wrap alignment-eligible non-PLE safetensors shards as read-only
    /// zero-copy Metal buffers. Shards dominated by PLE n-gram tables or
    /// unaligned GPU weight offsets skip zero-copy `MTLBuffer` creation so
    /// multi-gigabyte PLE tables never enter GPU memory and unaligned shards
    /// never suffer double-residency.
    pub fn new(device: &'a Device, weights: &'a Qwen4Weights) -> Self {
        Self::new_inner(device, weights, false)
    }

    /// Like [`Self::new`], additionally treating routed MoE expert tensors as
    /// offloaded (like PLE tables) so shards dominated by cold routed experts
    /// skip zero-copy `MTLBuffer` wrapping and read non-expert trunk tensors via
    /// `F_NOCACHE` `pread` without wiring cold experts into GPU memory.
    pub fn new_streamed(device: &'a Device, weights: &'a Qwen4Weights) -> Self {
        Self::new_inner(device, weights, true)
    }

    fn new_inner(
        device: &'a Device,
        weights: &'a Qwen4Weights,
        exclude_routed_experts: bool,
    ) -> Self {
        let shard_count = weights.shards.len();
        let mut ple_bytes = vec![0u64; shard_count];
        let mut gpu_aligned_bytes = vec![0u64; shard_count];
        let mut gpu_unaligned_bytes = vec![0u64; shard_count];
        let vision_prefix = weights.vision_prefix.as_deref();

        for meta in weights.tensors.values() {
            if is_pad_tensor_name(&meta.name) || meta.name.starts_with("mtp.") {
                continue;
            }
            let Some(shard_idx) = (meta.shard_index < shard_count).then_some(meta.shard_index)
            else {
                continue;
            };
            let byte_len = meta.byte_len as u64;
            if is_ple_ngram_tensor_name(&meta.name)
                || (exclude_routed_experts && is_routed_expert_tensor_name(&meta.name))
            {
                ple_bytes[shard_idx] = ple_bytes[shard_idx].saturating_add(byte_len);
                continue;
            }
            if vision_prefix.is_some_and(|prefix| meta.name.starts_with(prefix)) {
                // Vision weights are uploaded via `Qwen4VisionTower::from_weights`.
                continue;
            }
            if meta.name.ends_with(".scales") || meta.name.ends_with(".biases") {
                if meta.dtype == Dtype::Bf16
                    && meta
                        .file_offset
                        .is_multiple_of(SCALE_BUFFER_ALIGNMENT as u64)
                {
                    gpu_aligned_bytes[shard_idx] =
                        gpu_aligned_bytes[shard_idx].saturating_add(byte_len);
                } else {
                    gpu_unaligned_bytes[shard_idx] =
                        gpu_unaligned_bytes[shard_idx].saturating_add(byte_len);
                }
            } else if meta.name.ends_with(".weight") && meta.shape.len() >= 2 {
                if meta
                    .file_offset
                    .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                {
                    gpu_aligned_bytes[shard_idx] =
                        gpu_aligned_bytes[shard_idx].saturating_add(byte_len);
                } else {
                    gpu_unaligned_bytes[shard_idx] =
                        gpu_unaligned_bytes[shard_idx].saturating_add(byte_len);
                }
            }
        }

        let mut shard_buffers = Vec::with_capacity(shard_count);
        let mut nocache_files = Vec::with_capacity(shard_count);
        for (idx, shard) in weights.shards.iter().enumerate() {
            // Only wrap a shard in a zero-copy `MTLBuffer` when the aligned
            // zero-copyable GPU bytes outweigh the unaligned + PLE bytes in
            // the same shard. Otherwise copying into aligned `MTLBuffer`s
            // avoids double-residency and keeps PLE tables out of GPU memory.
            let shard_name = weights
                .shard_paths
                .get(idx)
                .and_then(|path| path.file_name())
                .and_then(|name| name.to_str())
                .unwrap_or("<shard>");
            let gpu_total_bytes = gpu_aligned_bytes[idx].saturating_add(gpu_unaligned_bytes[idx]);
            let zero_copy_eligible = gpu_aligned_bytes[idx] > 0
                && gpu_aligned_bytes[idx]
                    >= gpu_unaligned_bytes[idx].saturating_add(ple_bytes[idx]);
            let buf = if zero_copy_eligible {
                let aligned_len = shard.aligned_mapping_len();
                if aligned_len == 0 {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "shard {shard_name} has zero aligned mapping length; skipping zero-copy mmap and falling back to aligned F_NOCACHE loading"
                    );
                    None
                } else {
                    let mapping = shard.mapping_clone();
                    match NonNull::new(mapping.as_ptr() as *mut c_void) {
                        Some(ptr) => {
                            let slot = Mutex::new(Some(mapping));
                            match device.buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                                if let Ok(mut guard) = slot.lock() {
                                    *guard = None;
                                }
                            }) {
                                Ok(buf) => Some(buf),
                                Err(err) => {
                                    metal::log_warn!(
                                        metal::log::LogDomain::Metal,
                                        model = crate::MODEL_TYPE,
                                        "shard {shard_name} zero-copy mmap failed ({err}); falling back to aligned F_NOCACHE loading"
                                    );
                                    None
                                }
                            }
                        }
                        None => {
                            metal::log_warn!(
                                metal::log::LogDomain::Metal,
                                model = crate::MODEL_TYPE,
                                "shard {shard_name} has null mmap pointer; falling back to aligned F_NOCACHE loading"
                            );
                            None
                        }
                    }
                }
            } else {
                if gpu_total_bytes > 0 && gpu_unaligned_bytes[idx] > 0 {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "shard {shard_name} has {} unaligned GPU weight bytes (aligned={}, ple={}); skipping zero-copy mmap and falling back to aligned F_NOCACHE loading",
                        gpu_unaligned_bytes[idx],
                        gpu_aligned_bytes[idx],
                        ple_bytes[idx]
                    );
                }
                None
            };
            // Always open an `F_NOCACHE` descriptor per shard when available so load-time
            // streaming planar repacking (`BF16`/`Q6`/`Q8`) can `pread` raw tensor bytes into
            // a reusable staging buffer without faulting `MAP_PRIVATE` shard pages into CPU `pmap`.
            let nocache = weights
                .shard_paths
                .get(idx)
                .and_then(|path| open_nocache_readonly(path).ok());
            shard_buffers.push(buf);
            nocache_files.push(nocache);
        }
        Self {
            device,
            weights,
            shard_buffers,
            nocache_files,
            private_min_bytes: None,
            private_staging: Mutex::new(None),
        }
    }

    /// Route copied GPU-only weight tensors of at least `min_bytes` bytes
    /// through a reusable untracked staging buffer into `StorageModePrivate`
    /// allocations so GPU weights stay wired in device memory without
    /// inflating host process RSS.
    pub fn with_private_weights(mut self, min_bytes: usize) -> Self {
        self.private_min_bytes = Some(min_bytes);
        self
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Buffer, Qwen4WeightError> {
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

    /// Whether shard `shard_index` is backed by a zero-copy read-only Metal buffer.
    pub fn is_shard_zero_copy(&self, shard_index: usize) -> bool {
        self.shard_buffers
            .get(shard_index)
            .is_some_and(Option::is_some)
    }

    /// Read raw tensor bytes, using the `F_NOCACHE` file handle whenever available
    /// so copied or planar-repacked tensors never pollute CPU `pmap` or the OS page cache.
    pub fn read_tensor_bytes<'b>(
        &'b self,
        meta: &TensorMeta,
    ) -> Result<Cow<'b, [u8]>, Qwen4WeightError> {
        #[cfg(unix)]
        if let Some(Some(file)) = self.nocache_files.get(meta.shard_index) {
            use std::os::unix::fs::FileExt;
            let mut buf = vec![0u8; meta.byte_len];
            file.read_exact_at(&mut buf, meta.file_offset)
                .map_err(|source| Qwen4WeightError::Io {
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
        Ok(Cow::Borrowed(self.weights.read_tensor_bytes(meta)?))
    }

    /// Read raw tensor bytes directly into `dst` (which must have length `meta.byte_len`)
    /// via `F_NOCACHE` `pread` when available, avoiding intermediate heap allocation and
    /// `MAP_PRIVATE` page faults.
    pub fn read_tensor_into_nocache(
        &self,
        meta: &TensorMeta,
        dst: &mut [u8],
    ) -> Result<(), Qwen4WeightError> {
        if dst.len() != meta.byte_len {
            return Err(Qwen4WeightError::InvalidFile {
                path: meta.name.clone(),
                reason: format!(
                    "read_tensor_into_nocache dst len {} != tensor byte_len {}",
                    dst.len(),
                    meta.byte_len
                ),
            });
        }
        #[cfg(unix)]
        if let Some(Some(file)) = self.nocache_files.get(meta.shard_index) {
            use std::os::unix::fs::FileExt;
            file.read_exact_at(dst, meta.file_offset)
                .map_err(|source| Qwen4WeightError::Io {
                    path: self
                        .weights
                        .shard_paths
                        .get(meta.shard_index)
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| meta.name.clone()),
                    source,
                })?;
            return Ok(());
        }
        let raw = self.weights.read_tensor_bytes(meta)?;
        dst.copy_from_slice(raw);
        Ok(())
    }

    /// Start a batched `F_NOCACHE` streaming planar repacker that reuses one `64 MiB`
    /// untracked `StorageModeShared` staging buffer to encode GPU planar repacks into
    /// `StorageModePrivate` outputs without touching `MAP_PRIVATE` shard mappings.
    pub fn planar_repack_batch(&self) -> PlanarRepackBatch<'_> {
        PlanarRepackBatch::new(self)
    }

    /// Return a zero-copy GPU buffer view over `meta` when its shard is
    /// zero-copy mapped and `meta.file_offset` satisfies `alignment`, or fall
    /// back to copying its bytes into a fresh aligned Metal buffer.
    pub fn upload_raw(
        &self,
        meta: &TensorMeta,
        alignment: usize,
    ) -> Result<Buffer, Qwen4WeightError> {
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

    /// Upload a resolved 2D linear weight onto Metal, applying loader-side
    /// `G128 -> G64` 2x metadata expansion and `F32`/`F16` -> `BF16` casting
    /// automatically when required.
    pub fn upload_linear(
        &self,
        spec: &LinearTensorSpec,
    ) -> Result<GpuLinearWeight, Qwen4WeightError> {
        match spec.format {
            LinearFormat::Bf16 => {
                let weight = self.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
                Ok(GpuLinearWeight::Bf16 {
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
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.scales", spec.module_key),
                        })?;
                let b_meta =
                    spec.biases
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.biases", spec.module_key),
                        })?;
                // Packed `U32` words are byte-identical between G64 and G128.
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
                    other => Err(Qwen4WeightError::UnsupportedQuant {
                        name: spec.module_key.clone(),
                        reason: format!(
                            "GPU linear kernels support group_size 64 or 128 (expanded to 64), got {other}"
                        ),
                    }),
                }
            }
        }
    }

    fn supports_planar_tensor_ops(&self) -> bool {
        HardwareTier::from_device(self.device) == HardwareTier::TensorOps
    }

    fn tensor_is_zero_copy_view(&self, meta: &TensorMeta, alignment: usize) -> bool {
        meta.byte_len > 0
            && usize::try_from(meta.file_offset)
                .is_ok_and(|off| alignment == 0 || off.is_multiple_of(alignment))
            && self
                .shard_buffers
                .get(meta.shard_index)
                .is_some_and(Option::is_some)
    }

    /// Repack an already-uploaded [`GpuAffineWeight`] (`Q6G64` or `Q8G64`) into 64-column
    /// planar layout and **immediately release** `(aff.weight, aff.scales, aff.biases)`
    /// before returning, or return `AffineG64(aff)` unmodified when non-TensorOps or
    /// when `budget` forbids transient scratch.
    pub fn repack_affine_to_planar_releasing_source(
        &self,
        aff: GpuAffineWeight,
        budget: &mut PlanarRepackBudget,
    ) -> Result<GpuPlanarOrAffineWeight, Qwen4WeightError> {
        if !self.supports_planar_tensor_ops()
            || !matches!(aff.bits, QuantBits::Q6 | QuantBits::Q8)
            || aff.group_size != QUANT_GROUP_64
        {
            return Ok(GpuPlanarOrAffineWeight::AffineG64(aff));
        }

        let planar_bytes = match aff.bits {
            QuantBits::Q6 => planar_q6_layout(aff.out_features, aff.in_features)?.total_bytes,
            QuantBits::Q8 => planar_q8_layout(aff.out_features, aff.in_features)?.total_bytes,
            _ => unreachable!(),
        };
        let released_source_bytes = aff.weight.len() + aff.scales.len() + aff.biases.len();
        if !budget.try_reserve_owned_gpu_repack(self.device, planar_bytes, released_source_bytes) {
            // SLOW PATH (UMA budget forbids transient planar repack scratch): zero-copy AffineG64 fallback.
            return Ok(GpuPlanarOrAffineWeight::AffineG64(aff));
        }

        let out_features = aff.out_features;
        let in_features = aff.in_features;
        let planar = match aff.bits {
            QuantBits::Q6 => {
                if self
                    .device
                    .max_threads_per_threadgroup(Q6_REPACK_PLANAR_G64_KERNEL)
                    .is_some()
                {
                    let w = repack_q6_to_planar(
                        self.device,
                        out_features,
                        in_features,
                        QUANT_GROUP_64,
                        &aff.weight,
                        &aff.scales,
                        &aff.biases,
                    )?;
                    drop(aff);
                    PlanarAffineWeight::Q6(w)
                } else {
                    let w_raw = aff.weight.read_range(0, aff.weight.len())?;
                    let s_raw = aff.scales.read_range(0, aff.scales.len())?;
                    let b_raw = aff.biases.read_range(0, aff.biases.len())?;
                    drop(aff);
                    let (layout, bytes) = repack_q6_planar_cpu(
                        out_features,
                        in_features,
                        QUANT_GROUP_64,
                        &w_raw,
                        &s_raw,
                        &b_raw,
                    )?;
                    drop(w_raw);
                    drop(s_raw);
                    drop(b_raw);
                    let storage = self.upload_bytes(&bytes)?;
                    PlanarAffineWeight::Q6(PlanarQ6Weight::new(
                        storage,
                        layout.lo_offset,
                        layout.hi_offset,
                        layout.meta_offset,
                        out_features,
                        in_features,
                    )?)
                }
            }
            QuantBits::Q8 => {
                if self
                    .device
                    .max_threads_per_threadgroup(Q8_REPACK_PLANAR_G64_KERNEL)
                    .is_some()
                {
                    let w = repack_q8_to_planar(
                        self.device,
                        out_features,
                        in_features,
                        QUANT_GROUP_64,
                        &aff.weight,
                        &aff.scales,
                        &aff.biases,
                    )?;
                    drop(aff);
                    PlanarAffineWeight::Q8(w)
                } else {
                    let w_raw = aff.weight.read_range(0, aff.weight.len())?;
                    let s_raw = aff.scales.read_range(0, aff.scales.len())?;
                    let b_raw = aff.biases.read_range(0, aff.biases.len())?;
                    drop(aff);
                    let (layout, bytes) = repack_q8_planar_cpu(
                        out_features,
                        in_features,
                        QUANT_GROUP_64,
                        &w_raw,
                        &s_raw,
                        &b_raw,
                    )?;
                    drop(w_raw);
                    drop(s_raw);
                    drop(b_raw);
                    let storage = self.upload_bytes(&bytes)?;
                    PlanarAffineWeight::Q8(PlanarQ8Weight::new(
                        storage,
                        layout.plane_offset,
                        layout.meta_offset,
                        out_features,
                        in_features,
                    )?)
                }
            }
            _ => unreachable!(),
        };
        Ok(GpuPlanarOrAffineWeight::Planar(planar))
    }

    /// Stream-load and repack a single linear projection into 64-column planar layout
    /// (`Q6`/`Q8`, supporting both `G64` and direct `G128 -> G64` in one pass, plus `BF16`
    /// when `in_features % 64 == 0 && out_features >= 32`) while releasing any temporary source
    /// buffers immediately, or fall back cleanly to zero-copy `AffineG64`/`Bf16` when `budget`
    /// forbids extra UMA usage.
    pub fn upload_linear_planar_streaming(
        &self,
        spec: &LinearTensorSpec,
        budget: &mut PlanarRepackBudget,
    ) -> Result<GpuPlanarOrAffineWeight, Qwen4WeightError> {
        let LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } = spec.format
        else {
            if spec.format == LinearFormat::Bf16
                && self.supports_planar_tensor_ops()
                && spec.out_features >= 32
                && spec.in_features.is_multiple_of(QUANT_GROUP_64)
            {
                let out_features = spec.out_features;
                let in_features = spec.in_features;
                let planar_bytes = planar_bf16_layout(out_features, in_features)?.total_bytes;
                if self.tensor_is_zero_copy_view(&spec.weight, WEIGHT_BUFFER_ALIGNMENT) {
                    if self
                        .device
                        .max_threads_per_threadgroup(BF16_REPACK_PLANAR_G64_KERNEL)
                        .is_some()
                        && budget.try_reserve_zero_copy_repack(self.device, planar_bytes)
                    {
                        let src_w = self.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
                        let planar =
                            repack_bf16_to_planar(self.device, out_features, in_features, &src_w)?;
                        drop(src_w);
                        return Ok(GpuPlanarOrAffineWeight::PlanarBf16(planar));
                    }
                    return Ok(self.upload_linear(spec)?.into());
                }
                let avoided_gpu_bytes = spec.weight.byte_len;
                if budget.try_reserve_streaming_cpu_repack(
                    self.device,
                    planar_bytes,
                    avoided_gpu_bytes,
                ) {
                    let raw = self.read_tensor_bytes(&spec.weight)?;
                    let (layout, planar_raw) =
                        repack_bf16_planar_cpu(out_features, in_features, &raw)?;
                    drop(raw);
                    let storage = self.upload_bytes(&planar_raw)?;
                    drop(planar_raw);
                    return Ok(GpuPlanarOrAffineWeight::PlanarBf16(PlanarBf16Weight::new(
                        storage,
                        layout.plane_offset,
                        out_features,
                        in_features,
                    )?));
                }
            }
            return Ok(self.upload_linear(spec)?.into());
        };
        if !self.supports_planar_tensor_ops() || !matches!(bits, QuantBits::Q6 | QuantBits::Q8) {
            return Ok(self.upload_linear(spec)?.into());
        }
        if group_size != QUANT_GROUP_64 && group_size != QUANT_GROUP_128 {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: spec.module_key.clone(),
                reason: format!("planar repacking supports group_size 64 or 128, got {group_size}"),
            });
        }
        let s_meta = spec
            .scales
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.scales", spec.module_key),
            })?;
        let b_meta = spec
            .biases
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.biases", spec.module_key),
            })?;

        let out_features = spec.out_features;
        let in_features = spec.in_features;
        let planar_bytes = match bits {
            QuantBits::Q6 => planar_q6_layout(out_features, in_features)?.total_bytes,
            QuantBits::Q8 => planar_q8_layout(out_features, in_features)?.total_bytes,
            _ => unreachable!(),
        };

        let weight_zero_copy = self.tensor_is_zero_copy_view(&spec.weight, WEIGHT_BUFFER_ALIGNMENT);
        let meta_zero_copy = scale_dtype == Dtype::Bf16
            && self.tensor_is_zero_copy_view(s_meta, SCALE_BUFFER_ALIGNMENT)
            && self.tensor_is_zero_copy_view(b_meta, SCALE_BUFFER_ALIGNMENT);

        if weight_zero_copy {
            if !budget.try_reserve_zero_copy_repack(self.device, planar_bytes) {
                // SLOW PATH (UMA budget forbids extra planar allocation over pinned zero-copy shard): zero-copy fallback.
                return Ok(self.upload_linear(spec)?.into());
            }
            let repack_kernel = match bits {
                QuantBits::Q6 => Q6_REPACK_PLANAR_G64_KERNEL,
                QuantBits::Q8 => Q8_REPACK_PLANAR_G64_KERNEL,
                _ => unreachable!(),
            };
            if meta_zero_copy
                && self
                    .device
                    .max_threads_per_threadgroup(repack_kernel)
                    .is_some()
            {
                let src_w = self.upload_raw(&spec.weight, WEIGHT_BUFFER_ALIGNMENT)?;
                let src_s = self.upload_raw(s_meta, SCALE_BUFFER_ALIGNMENT)?;
                let src_b = self.upload_raw(b_meta, SCALE_BUFFER_ALIGNMENT)?;
                let planar = match bits {
                    QuantBits::Q6 => PlanarAffineWeight::Q6(repack_q6_to_planar(
                        self.device,
                        out_features,
                        in_features,
                        group_size,
                        &src_w,
                        &src_s,
                        &src_b,
                    )?),
                    QuantBits::Q8 => PlanarAffineWeight::Q8(repack_q8_to_planar(
                        self.device,
                        out_features,
                        in_features,
                        group_size,
                        &src_w,
                        &src_s,
                        &src_b,
                    )?),
                    _ => unreachable!(),
                };
                // Immediately release temporary zero-copy sub-views before returning.
                drop(src_w);
                drop(src_s);
                drop(src_b);
                return Ok(GpuPlanarOrAffineWeight::Planar(planar));
            }
        } else {
            let avoided_gpu_bytes =
                spec.weight.byte_len + 2 * (out_features * (in_features / QUANT_GROUP_64) * 2);
            if !budget.try_reserve_streaming_cpu_repack(
                self.device,
                planar_bytes,
                avoided_gpu_bytes,
            ) {
                // SLOW PATH (UMA budget forbids planar padding overhead): fallback to AffineG64 upload.
                return Ok(self.upload_linear(spec)?.into());
            }
        }

        // Stream directly through CPU planar repacker into ONE final GPU buffer without
        // allocating intermediate GPU source buffers, releasing raw host slices immediately.
        let w_raw = self.read_tensor_bytes(&spec.weight)?;
        let s_raw = self.read_tensor_bytes(s_meta)?;
        let b_raw = self.read_tensor_bytes(b_meta)?;
        let s_bf16: Cow<'_, [u8]> = if scale_dtype == Dtype::Bf16 {
            s_raw
        } else {
            Cow::Owned(cast_metadata_to_bf16(
                &s_raw,
                scale_dtype,
                s_meta.elements(),
            )?)
        };
        let b_bf16: Cow<'_, [u8]> = if scale_dtype == Dtype::Bf16 {
            b_raw
        } else {
            Cow::Owned(cast_metadata_to_bf16(
                &b_raw,
                scale_dtype,
                b_meta.elements(),
            )?)
        };

        let planar = match bits {
            QuantBits::Q6 => {
                let (layout, planar_raw) = repack_q6_planar_cpu(
                    out_features,
                    in_features,
                    group_size,
                    &w_raw,
                    &s_bf16,
                    &b_bf16,
                )?;
                drop(w_raw);
                drop(s_bf16);
                drop(b_bf16);
                let storage = self.upload_bytes(&planar_raw)?;
                drop(planar_raw);
                PlanarAffineWeight::Q6(PlanarQ6Weight::new(
                    storage,
                    layout.lo_offset,
                    layout.hi_offset,
                    layout.meta_offset,
                    out_features,
                    in_features,
                )?)
            }
            QuantBits::Q8 => {
                let (layout, planar_raw) = repack_q8_planar_cpu(
                    out_features,
                    in_features,
                    group_size,
                    &w_raw,
                    &s_bf16,
                    &b_bf16,
                )?;
                drop(w_raw);
                drop(s_bf16);
                drop(b_bf16);
                let storage = self.upload_bytes(&planar_raw)?;
                drop(planar_raw);
                PlanarAffineWeight::Q8(PlanarQ8Weight::new(
                    storage,
                    layout.plane_offset,
                    layout.meta_offset,
                    out_features,
                    in_features,
                )?)
            }
            _ => unreachable!(),
        };
        Ok(GpuPlanarOrAffineWeight::Planar(planar))
    }

    /// Stream-load all linear projections of one transformer/GDN/HC layer sequentially,
    /// releasing each projection's source staging immediately before starting the next
    /// tensor so peak load RSS never doubles.
    pub fn upload_layer_linears_planar_streaming(
        &self,
        specs: &[LinearTensorSpec],
        budget: &mut PlanarRepackBudget,
    ) -> Result<Vec<GpuPlanarOrAffineWeight>, Qwen4WeightError> {
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            out.push(self.upload_linear_planar_streaming(spec, budget)?);
        }
        Ok(out)
    }
}

/// Batched `F_NOCACHE` streaming planar repacker reusing a single `64 MiB`
/// untracked `StorageModeShared` staging buffer to feed GPU repack kernels
/// (`bf16_repack_planar_g64`, `q6_repack_planar_g64`, `q8_repack_planar_g64`)
/// into `StorageModePrivate` planar outputs without faulting `MAP_PRIVATE`
/// safetensors pages into CPU `pmap`.
pub struct PlanarRepackBatch<'a> {
    ctx: &'a Qwen4UploadContext<'a>,
    staging: Option<Buffer>,
    cursor: usize,
    encoder: Option<Encoder<'a>>,
}

impl<'a> PlanarRepackBatch<'a> {
    const STAGING_BYTES: usize = 64 * 1024 * 1024;

    pub fn new(ctx: &'a Qwen4UploadContext<'a>) -> Self {
        Self {
            ctx,
            staging: None,
            cursor: 0,
            encoder: None,
        }
    }

    #[inline]
    fn align16(n: usize) -> usize {
        n.max(16).next_multiple_of(16)
    }

    /// Submit and wait on any queued GPU repack kernels, resetting the staging cursor.
    pub fn flush(&mut self) -> Result<(), Qwen4WeightError> {
        if let Some(enc) = self.encoder.take() {
            enc.finish()?;
        }
        self.cursor = 0;
        Ok(())
    }

    /// Flush all pending GPU repacks and release the reusable staging buffer.
    pub fn finish(mut self) -> Result<(), Qwen4WeightError> {
        self.flush()
    }

    /// Reserve `total_aligned` bytes in the reusable `64 MiB` staging buffer.
    /// Returns `Ok(true)` when the allocation fits inside `self.staging` starting
    /// at `self.cursor`, or `Ok(false)` when `total_aligned > STAGING_BYTES` and the
    /// caller should use a one-shot untracked staging buffer.
    fn reserve_staging(&mut self, total_aligned: usize) -> Result<bool, Qwen4WeightError> {
        if total_aligned > Self::STAGING_BYTES {
            self.flush()?;
            return Ok(false);
        }
        if self.cursor.saturating_add(total_aligned) > Self::STAGING_BYTES {
            self.flush()?;
        }
        if self.staging.is_none() {
            self.staging = Some(self.ctx.device.buffer_untracked(Self::STAGING_BYTES)?);
        }
        Ok(true)
    }

    fn ensure_encoder(&mut self) -> Result<&Encoder<'a>, Qwen4WeightError> {
        if self.encoder.is_none() {
            self.encoder = Some(self.ctx.device.encode()?);
        }
        Ok(self.encoder.as_ref().expect("encoder initialized"))
    }

    fn supports_bf16_planar_replacement(&self) -> bool {
        self.ctx.device.supports_w4a8_mxu()
            && self
                .ctx
                .device
                .max_threads_per_threadgroup(BF16_REPACK_PLANAR_G64_KERNEL)
                .is_some()
            && self
                .ctx
                .device
                .max_threads_per_threadgroup(BF16_PLANAR_GEMV_R1_F32_KERNEL)
                .is_some()
    }

    /// Stream-repack a dense `BF16` tensor spec via `F_NOCACHE` `pread` -> reusable `64 MiB`
    /// staging buffer -> `StorageModePrivate` [`PlanarBf16Weight`], never reading `shard_buffers`.
    pub fn repack_bf16_spec(
        &mut self,
        spec: &LinearTensorSpec,
        budget: &mut PlanarRepackBudget,
    ) -> Result<Option<PlanarBf16Weight>, Qwen4WeightError> {
        if spec.format != LinearFormat::Bf16
            || !self.supports_bf16_planar_replacement()
            || spec.out_features < 32
            || !spec.in_features.is_multiple_of(QUANT_GROUP_64)
        {
            return Ok(None);
        }
        let layout = planar_bf16_layout(spec.out_features, spec.in_features)?;
        if !budget.try_reserve_owned_gpu_repack(
            self.ctx.device,
            layout.total_bytes,
            spec.weight.byte_len,
        ) {
            return Ok(None);
        }

        let byte_len = spec.weight.byte_len;
        let aligned = Self::align16(byte_len);
        let fits_shared = self.reserve_staging(aligned)?;
        let dst_storage = self.ctx.device.buffer_private(layout.total_bytes)?;
        let dst = PlanarBf16Weight::new(
            dst_storage,
            layout.plane_offset,
            spec.out_features,
            spec.in_features,
        )?;

        if fits_shared {
            let off = self.cursor;
            let staging = self.staging.as_mut().expect("staging allocated");
            self.ctx.read_tensor_into_nocache(
                &spec.weight,
                &mut staging.as_mut_bytes()?[off..off + byte_len],
            )?;
            let src_view = self.ctx.device.buffer_view(staging, off, byte_len)?;
            self.cursor = off + aligned;
            let enc = self.ensure_encoder()?;
            encode_bf16_repack_planar_g64(
                enc,
                spec.out_features,
                spec.in_features,
                &src_view,
                &dst,
            )?;
        } else {
            let mut oneshot = self.ctx.device.buffer_untracked(aligned)?;
            self.ctx
                .read_tensor_into_nocache(&spec.weight, &mut oneshot.as_mut_bytes()?[..byte_len])?;
            let src_view = self.ctx.device.buffer_view(&oneshot, 0, byte_len)?;
            let enc = self.ctx.device.encode()?;
            encode_bf16_repack_planar_g64(
                &enc,
                spec.out_features,
                spec.in_features,
                &src_view,
                &dst,
            )?;
            enc.finish()?;
        }
        Ok(Some(dst))
    }

    /// Stream-repack a dense `BF16` tensor spec into multiple row-sliced `StorageModePrivate`
    /// [`PlanarBf16Weight`]s (e.g. `index_qk_proj` -> `(index_q_proj, index_k_proj)`) with a
    /// single `F_NOCACHE` `pread` and zero `shard_buffers` reads.
    pub fn repack_bf16_spec_sliced(
        &mut self,
        spec: &LinearTensorSpec,
        slices: &[(usize, usize)],
        budget: &mut PlanarRepackBudget,
    ) -> Result<Option<Vec<PlanarBf16Weight>>, Qwen4WeightError> {
        if spec.format != LinearFormat::Bf16
            || !self.supports_bf16_planar_replacement()
            || !spec.in_features.is_multiple_of(QUANT_GROUP_64)
            || slices.is_empty()
            || slices.iter().any(|&(start, count)| {
                count < 32 || start.saturating_add(count) > spec.out_features
            })
        {
            return Ok(None);
        }
        let mut layouts = Vec::with_capacity(slices.len());
        let mut total_planar_bytes = 0usize;
        for &(_, count) in slices {
            let layout = planar_bf16_layout(count, spec.in_features)?;
            total_planar_bytes = total_planar_bytes.saturating_add(layout.total_bytes);
            layouts.push(layout);
        }
        if !budget.try_reserve_owned_gpu_repack(
            self.ctx.device,
            total_planar_bytes,
            spec.weight.byte_len,
        ) {
            return Ok(None);
        }

        let byte_len = spec.weight.byte_len;
        let aligned = Self::align16(byte_len);
        let fits_shared = self.reserve_staging(aligned)?;
        let row_bytes = spec.in_features * size_of::<u16>();

        let mut results = Vec::with_capacity(slices.len());
        if fits_shared {
            let off = self.cursor;
            let staging = self.staging.as_mut().expect("staging allocated");
            self.ctx.read_tensor_into_nocache(
                &spec.weight,
                &mut staging.as_mut_bytes()?[off..off + byte_len],
            )?;
            let src_views: Vec<Buffer> = slices
                .iter()
                .map(|&(start, count)| {
                    self.ctx
                        .device
                        .buffer_view(staging, off + start * row_bytes, count * row_bytes)
                })
                .collect::<Result<Vec<_>, _>>()?;
            self.cursor = off + aligned;
            for (&(_, count), layout) in slices.iter().zip(layouts.iter()) {
                let storage = self.ctx.device.buffer_private(layout.total_bytes)?;
                let dst =
                    PlanarBf16Weight::new(storage, layout.plane_offset, count, spec.in_features)?;
                results.push(dst);
            }
            let enc = self.ensure_encoder()?;
            for ((&(_, count), src_view), dst) in
                slices.iter().zip(src_views.iter()).zip(results.iter())
            {
                encode_bf16_repack_planar_g64(enc, count, spec.in_features, src_view, dst)?;
            }
        } else {
            let mut oneshot = self.ctx.device.buffer_untracked(aligned)?;
            self.ctx
                .read_tensor_into_nocache(&spec.weight, &mut oneshot.as_mut_bytes()?[..byte_len])?;
            let enc = self.ctx.device.encode()?;
            for (&(start, count), layout) in slices.iter().zip(layouts.iter()) {
                let src_view =
                    self.ctx
                        .device
                        .buffer_view(&oneshot, start * row_bytes, count * row_bytes)?;
                let storage = self.ctx.device.buffer_private(layout.total_bytes)?;
                let dst =
                    PlanarBf16Weight::new(storage, layout.plane_offset, count, spec.in_features)?;
                encode_bf16_repack_planar_g64(&enc, count, spec.in_features, &src_view, &dst)?;
                results.push(dst);
            }
            enc.finish()?;
        }
        Ok(Some(results))
    }

    /// Repack an in-memory BF16 weight byte slice (e.g. F32/F16-cast small projection)
    /// into a `StorageModePrivate` [`PlanarBf16Weight`].
    pub fn repack_bf16_bytes(
        &mut self,
        out_features: usize,
        in_features: usize,
        bf16_bytes: &[u8],
        budget: &mut PlanarRepackBudget,
    ) -> Result<Option<PlanarBf16Weight>, Qwen4WeightError> {
        if !self.supports_bf16_planar_replacement()
            || out_features < 32
            || !in_features.is_multiple_of(QUANT_GROUP_64)
            || bf16_bytes.len() != out_features * in_features * size_of::<u16>()
        {
            return Ok(None);
        }
        let layout = planar_bf16_layout(out_features, in_features)?;
        if !budget.try_reserve_owned_gpu_repack(
            self.ctx.device,
            layout.total_bytes,
            bf16_bytes.len(),
        ) {
            return Ok(None);
        }

        let byte_len = bf16_bytes.len();
        let aligned = Self::align16(byte_len);
        let fits_shared = self.reserve_staging(aligned)?;
        let dst_storage = self.ctx.device.buffer_private(layout.total_bytes)?;
        let dst =
            PlanarBf16Weight::new(dst_storage, layout.plane_offset, out_features, in_features)?;

        if fits_shared {
            let off = self.cursor;
            let staging = self.staging.as_mut().expect("staging allocated");
            staging.as_mut_bytes()?[off..off + byte_len].copy_from_slice(bf16_bytes);
            let src_view = self.ctx.device.buffer_view(staging, off, byte_len)?;
            self.cursor = off + aligned;
            let enc = self.ensure_encoder()?;
            encode_bf16_repack_planar_g64(enc, out_features, in_features, &src_view, &dst)?;
        } else {
            let mut oneshot = self.ctx.device.buffer_untracked(aligned)?;
            oneshot.as_mut_bytes()?[..byte_len].copy_from_slice(bf16_bytes);
            let src_view = self.ctx.device.buffer_view(&oneshot, 0, byte_len)?;
            let enc = self.ctx.device.encode()?;
            encode_bf16_repack_planar_g64(&enc, out_features, in_features, &src_view, &dst)?;
            enc.finish()?;
        }
        Ok(Some(dst))
    }

    /// Stream-repack a `Q6` or `Q8` (`group_size` 64 or 128) [`LinearTensorSpec`] via
    /// `F_NOCACHE` `pread` -> reusable `64 MiB` staging buffer -> `StorageModePrivate`
    /// [`PlanarAffineWeight`], never reading `shard_buffers`.
    pub fn repack_affine_spec(
        &mut self,
        spec: &LinearTensorSpec,
        budget: &mut PlanarRepackBudget,
    ) -> Result<Option<PlanarAffineWeight>, Qwen4WeightError> {
        let LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } = spec.format
        else {
            return Ok(None);
        };
        if !self.ctx.device.supports_w4a8_mxu()
            || !matches!(bits, QuantBits::Q6 | QuantBits::Q8)
            || (group_size != QUANT_GROUP_64 && group_size != QUANT_GROUP_128)
            || spec.out_features < 32
            || !spec.in_features.is_multiple_of(QUANT_GROUP_64)
        {
            return Ok(None);
        }
        let req_kernel = match bits {
            QuantBits::Q6 => Q6_REPACK_PLANAR_G64_KERNEL,
            QuantBits::Q8 => Q8_REPACK_PLANAR_G64_KERNEL,
            _ => unreachable!(),
        };
        if self
            .ctx
            .device
            .max_threads_per_threadgroup(req_kernel)
            .is_none()
        {
            return Ok(None);
        }
        let s_meta = spec
            .scales
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.scales", spec.module_key),
            })?;
        let b_meta = spec
            .biases
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.biases", spec.module_key),
            })?;

        let total_bytes = match bits {
            QuantBits::Q6 => planar_q6_layout(spec.out_features, spec.in_features)?.total_bytes,
            QuantBits::Q8 => planar_q8_layout(spec.out_features, spec.in_features)?.total_bytes,
            _ => unreachable!(),
        };
        if !budget.try_reserve_zero_copy_repack(self.ctx.device, total_bytes) {
            return Ok(None);
        }

        let cast_meta = if scale_dtype != Dtype::Bf16 {
            let s_raw = self.ctx.read_tensor_bytes(s_meta)?;
            let b_raw = self.ctx.read_tensor_bytes(b_meta)?;
            Some((
                cast_metadata_to_bf16(&s_raw, scale_dtype, s_meta.elements())?,
                cast_metadata_to_bf16(&b_raw, scale_dtype, b_meta.elements())?,
            ))
        } else {
            None
        };

        let w_len = spec.weight.byte_len;
        let (s_len, b_len) = match &cast_meta {
            Some((s, b)) => (s.len(), b.len()),
            None => (s_meta.byte_len, b_meta.byte_len),
        };
        let w_aligned = Self::align16(w_len);
        let s_aligned = Self::align16(s_len);
        let b_aligned = Self::align16(b_len);
        let total_aligned = w_aligned + s_aligned + b_aligned;
        let fits_shared = self.reserve_staging(total_aligned)?;

        let dst = match bits {
            QuantBits::Q6 => {
                let layout = planar_q6_layout(spec.out_features, spec.in_features)?;
                let storage = self.ctx.device.buffer_private(layout.total_bytes)?;
                PlanarAffineWeight::Q6(PlanarQ6Weight::new(
                    storage,
                    layout.lo_offset,
                    layout.hi_offset,
                    layout.meta_offset,
                    spec.out_features,
                    spec.in_features,
                )?)
            }
            QuantBits::Q8 => {
                let layout = planar_q8_layout(spec.out_features, spec.in_features)?;
                let storage = self.ctx.device.buffer_private(layout.total_bytes)?;
                PlanarAffineWeight::Q8(PlanarQ8Weight::new(
                    storage,
                    layout.plane_offset,
                    layout.meta_offset,
                    spec.out_features,
                    spec.in_features,
                )?)
            }
            _ => unreachable!(),
        };

        if fits_shared {
            let off = self.cursor;
            let s_off = off + w_aligned;
            let b_off = s_off + s_aligned;
            let staging = self.staging.as_mut().expect("staging allocated");
            {
                let bytes = staging.as_mut_bytes()?;
                self.ctx
                    .read_tensor_into_nocache(&spec.weight, &mut bytes[off..off + w_len])?;
                match &cast_meta {
                    Some((s, b)) => {
                        bytes[s_off..s_off + s_len].copy_from_slice(s);
                        bytes[b_off..b_off + b_len].copy_from_slice(b);
                    }
                    None => {
                        self.ctx
                            .read_tensor_into_nocache(s_meta, &mut bytes[s_off..s_off + s_len])?;
                        self.ctx
                            .read_tensor_into_nocache(b_meta, &mut bytes[b_off..b_off + b_len])?;
                    }
                }
            }
            let w_view = self.ctx.device.buffer_view(staging, off, w_len)?;
            let s_view = self.ctx.device.buffer_view(staging, s_off, s_len)?;
            let b_view = self.ctx.device.buffer_view(staging, b_off, b_len)?;
            self.cursor = off + total_aligned;
            let enc = self.ensure_encoder()?;
            match &dst {
                PlanarAffineWeight::Q6(q6) => encode_q6_repack_planar_g64(
                    enc,
                    spec.out_features,
                    spec.in_features,
                    group_size,
                    &w_view,
                    &s_view,
                    &b_view,
                    q6,
                )?,
                PlanarAffineWeight::Q8(q8) => encode_q8_repack_planar_g64(
                    enc,
                    spec.out_features,
                    spec.in_features,
                    group_size,
                    &w_view,
                    &s_view,
                    &b_view,
                    q8,
                )?,
                PlanarAffineWeight::Bf16(_) => unreachable!(),
            }
        } else {
            let mut oneshot = self.ctx.device.buffer_untracked(total_aligned)?;
            let s_off = w_aligned;
            let b_off = s_off + s_aligned;
            {
                let bytes = oneshot.as_mut_bytes()?;
                self.ctx
                    .read_tensor_into_nocache(&spec.weight, &mut bytes[..w_len])?;
                match &cast_meta {
                    Some((s, b)) => {
                        bytes[s_off..s_off + s_len].copy_from_slice(s);
                        bytes[b_off..b_off + b_len].copy_from_slice(b);
                    }
                    None => {
                        self.ctx
                            .read_tensor_into_nocache(s_meta, &mut bytes[s_off..s_off + s_len])?;
                        self.ctx
                            .read_tensor_into_nocache(b_meta, &mut bytes[b_off..b_off + b_len])?;
                    }
                }
            }
            let w_view = self.ctx.device.buffer_view(&oneshot, 0, w_len)?;
            let s_view = self.ctx.device.buffer_view(&oneshot, s_off, s_len)?;
            let b_view = self.ctx.device.buffer_view(&oneshot, b_off, b_len)?;
            let enc = self.ctx.device.encode()?;
            match &dst {
                PlanarAffineWeight::Q6(q6) => encode_q6_repack_planar_g64(
                    &enc,
                    spec.out_features,
                    spec.in_features,
                    group_size,
                    &w_view,
                    &s_view,
                    &b_view,
                    q6,
                )?,
                PlanarAffineWeight::Q8(q8) => encode_q8_repack_planar_g64(
                    &enc,
                    spec.out_features,
                    spec.in_features,
                    group_size,
                    &w_view,
                    &s_view,
                    &b_view,
                    q8,
                )?,
                PlanarAffineWeight::Bf16(_) => unreachable!(),
            }
            enc.finish()?;
        }

        Ok(Some(dst))
    }

    /// Stream-repack row slices of a `Q6`/`Q8` (`group_size` 64 or 128) [`LinearTensorSpec`]
    /// (e.g. `index_qk_proj` -> `(index_q_proj, index_k_proj)`) via `F_NOCACHE` `pread` into
    /// `StorageModePrivate` [`PlanarAffineWeight`]s without reading `shard_buffers`.
    pub fn repack_affine_spec_sliced(
        &mut self,
        spec: &LinearTensorSpec,
        slices: &[(usize, usize)],
        budget: &mut PlanarRepackBudget,
    ) -> Result<Option<Vec<PlanarAffineWeight>>, Qwen4WeightError> {
        let LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } = spec.format
        else {
            return Ok(None);
        };
        if !self.ctx.device.supports_w4a8_mxu()
            || !matches!(bits, QuantBits::Q6 | QuantBits::Q8)
            || (group_size != QUANT_GROUP_64 && group_size != QUANT_GROUP_128)
            || !spec.in_features.is_multiple_of(QUANT_GROUP_64)
            || slices.is_empty()
            || slices.iter().any(|&(start, count)| {
                count < 32 || start.saturating_add(count) > spec.out_features
            })
        {
            return Ok(None);
        }
        let w_row_bytes = bits.packed_words(spec.in_features) * size_of::<u32>();
        let m_row_bytes = (spec.in_features / group_size) * size_of::<u16>();
        if !w_row_bytes.is_multiple_of(16) || !m_row_bytes.is_multiple_of(4) {
            return Ok(None);
        }
        let req_kernel = match bits {
            QuantBits::Q6 => Q6_REPACK_PLANAR_G64_KERNEL,
            QuantBits::Q8 => Q8_REPACK_PLANAR_G64_KERNEL,
            _ => unreachable!(),
        };
        if self
            .ctx
            .device
            .max_threads_per_threadgroup(req_kernel)
            .is_none()
        {
            return Ok(None);
        }
        let s_meta = spec
            .scales
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.scales", spec.module_key),
            })?;
        let b_meta = spec
            .biases
            .as_ref()
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}.biases", spec.module_key),
            })?;

        let mut total_bytes = 0usize;
        for &(_, count) in slices {
            let b = match bits {
                QuantBits::Q6 => planar_q6_layout(count, spec.in_features)?.total_bytes,
                QuantBits::Q8 => planar_q8_layout(count, spec.in_features)?.total_bytes,
                _ => unreachable!(),
            };
            total_bytes = total_bytes.saturating_add(b);
        }
        if !budget.try_reserve_zero_copy_repack(self.ctx.device, total_bytes) {
            return Ok(None);
        }

        let cast_meta = if scale_dtype != Dtype::Bf16 {
            let s_raw = self.ctx.read_tensor_bytes(s_meta)?;
            let b_raw = self.ctx.read_tensor_bytes(b_meta)?;
            Some((
                cast_metadata_to_bf16(&s_raw, scale_dtype, s_meta.elements())?,
                cast_metadata_to_bf16(&b_raw, scale_dtype, b_meta.elements())?,
            ))
        } else {
            None
        };

        let w_len = spec.weight.byte_len;
        let (s_len, b_len) = match &cast_meta {
            Some((s, b)) => (s.len(), b.len()),
            None => (s_meta.byte_len, b_meta.byte_len),
        };
        let w_aligned = Self::align16(w_len);
        let s_aligned = Self::align16(s_len);
        let b_aligned = Self::align16(b_len);
        let total_aligned = w_aligned + s_aligned + b_aligned;
        let fits_shared = self.reserve_staging(total_aligned)?;

        let mut results = Vec::with_capacity(slices.len());
        let alloc_slice = |count: usize| -> Result<PlanarAffineWeight, Qwen4WeightError> {
            Ok(match bits {
                QuantBits::Q6 => {
                    let layout = planar_q6_layout(count, spec.in_features)?;
                    let storage = self.ctx.device.buffer_private(layout.total_bytes)?;
                    PlanarAffineWeight::Q6(PlanarQ6Weight::new(
                        storage,
                        layout.lo_offset,
                        layout.hi_offset,
                        layout.meta_offset,
                        count,
                        spec.in_features,
                    )?)
                }
                QuantBits::Q8 => {
                    let layout = planar_q8_layout(count, spec.in_features)?;
                    let storage = self.ctx.device.buffer_private(layout.total_bytes)?;
                    PlanarAffineWeight::Q8(PlanarQ8Weight::new(
                        storage,
                        layout.plane_offset,
                        layout.meta_offset,
                        count,
                        spec.in_features,
                    )?)
                }
                _ => unreachable!(),
            })
        };

        if fits_shared {
            let off = self.cursor;
            let s_off = off + w_aligned;
            let b_off = s_off + s_aligned;
            let staging = self.staging.as_mut().expect("staging allocated");
            {
                let bytes = staging.as_mut_bytes()?;
                self.ctx
                    .read_tensor_into_nocache(&spec.weight, &mut bytes[off..off + w_len])?;
                match &cast_meta {
                    Some((s, b)) => {
                        bytes[s_off..s_off + s_len].copy_from_slice(s);
                        bytes[b_off..b_off + b_len].copy_from_slice(b);
                    }
                    None => {
                        self.ctx
                            .read_tensor_into_nocache(s_meta, &mut bytes[s_off..s_off + s_len])?;
                        self.ctx
                            .read_tensor_into_nocache(b_meta, &mut bytes[b_off..b_off + b_len])?;
                    }
                }
            }
            let slice_views: Vec<(Buffer, Buffer, Buffer)> = slices
                .iter()
                .map(|&(start, count)| {
                    Ok((
                        self.ctx.device.buffer_view(
                            staging,
                            off + start * w_row_bytes,
                            count * w_row_bytes,
                        )?,
                        self.ctx.device.buffer_view(
                            staging,
                            s_off + start * m_row_bytes,
                            count * m_row_bytes,
                        )?,
                        self.ctx.device.buffer_view(
                            staging,
                            b_off + start * m_row_bytes,
                            count * m_row_bytes,
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>, GpuError>>()?;
            self.cursor = off + total_aligned;
            for &(_, count) in slices {
                results.push(alloc_slice(count)?);
            }
            let enc = self.ensure_encoder()?;
            for ((&(_, count), (w_view, s_view, b_view)), dst) in
                slices.iter().zip(slice_views.iter()).zip(results.iter())
            {
                match dst {
                    PlanarAffineWeight::Q6(q6) => encode_q6_repack_planar_g64(
                        enc,
                        count,
                        spec.in_features,
                        group_size,
                        w_view,
                        s_view,
                        b_view,
                        q6,
                    )?,
                    PlanarAffineWeight::Q8(q8) => encode_q8_repack_planar_g64(
                        enc,
                        count,
                        spec.in_features,
                        group_size,
                        w_view,
                        s_view,
                        b_view,
                        q8,
                    )?,
                    PlanarAffineWeight::Bf16(_) => unreachable!(),
                }
            }
        } else {
            let mut oneshot = self.ctx.device.buffer_untracked(total_aligned)?;
            let s_off = w_aligned;
            let b_off = s_off + s_aligned;
            {
                let bytes = oneshot.as_mut_bytes()?;
                self.ctx
                    .read_tensor_into_nocache(&spec.weight, &mut bytes[..w_len])?;
                match &cast_meta {
                    Some((s, b)) => {
                        bytes[s_off..s_off + s_len].copy_from_slice(s);
                        bytes[b_off..b_off + b_len].copy_from_slice(b);
                    }
                    None => {
                        self.ctx
                            .read_tensor_into_nocache(s_meta, &mut bytes[s_off..s_off + s_len])?;
                        self.ctx
                            .read_tensor_into_nocache(b_meta, &mut bytes[b_off..b_off + b_len])?;
                    }
                }
            }
            let enc = self.ctx.device.encode()?;
            for &(start, count) in slices {
                let w_view = self.ctx.device.buffer_view(
                    &oneshot,
                    start * w_row_bytes,
                    count * w_row_bytes,
                )?;
                let s_view = self.ctx.device.buffer_view(
                    &oneshot,
                    s_off + start * m_row_bytes,
                    count * m_row_bytes,
                )?;
                let b_view = self.ctx.device.buffer_view(
                    &oneshot,
                    b_off + start * m_row_bytes,
                    count * m_row_bytes,
                )?;
                let dst = alloc_slice(count)?;
                match &dst {
                    PlanarAffineWeight::Q6(q6) => encode_q6_repack_planar_g64(
                        &enc,
                        count,
                        spec.in_features,
                        group_size,
                        &w_view,
                        &s_view,
                        &b_view,
                        q6,
                    )?,
                    PlanarAffineWeight::Q8(q8) => encode_q8_repack_planar_g64(
                        &enc,
                        count,
                        spec.in_features,
                        group_size,
                        &w_view,
                        &s_view,
                        &b_view,
                        q8,
                    )?,
                    PlanarAffineWeight::Bf16(_) => unreachable!(),
                }
                results.push(dst);
            }
            enc.finish()?;
        }

        Ok(Some(results))
    }
}

impl Drop for PlanarRepackBatch<'_> {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

impl Qwen4Weights {
    /// Open a Qwen4 checkpoint directory, validate `config.json` and all
    /// safetensors headers, and memory-map shards lazily (`MAP_PRIVATE`).
    pub fn open(dir: &Path) -> Result<Self, Qwen4WeightError> {
        let config = Qwen4Config::from_dir(dir)?;
        let shard_names = discover_shards(dir)?;

        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors = BTreeMap::new();

        let mut identity_hasher = Sha256::new();
        identity_hasher.update(WEIGHT_IDENTITY_VERSION.as_bytes());
        let cfg_bytes =
            fs::read(dir.join("config.json")).map_err(|source| Qwen4WeightError::Io {
                path: dir.join("config.json").display().to_string(),
                source,
            })?;
        identity_hasher.update((cfg_bytes.len() as u64).to_le_bytes());
        identity_hasher.update(&cfg_bytes);

        for (shard_index, shard_rel) in shard_names.iter().enumerate() {
            let shard_path = dir.join(shard_rel);
            let (header_bytes, entries) = parse_safetensors_header(&shard_path, shard_index)?;
            identity_hasher.update((shard_rel.len() as u64).to_le_bytes());
            identity_hasher.update(shard_rel.as_bytes());
            identity_hasher.update((header_bytes.len() as u64).to_le_bytes());
            identity_hasher.update(&header_bytes);

            let mapped = MappedShard::open(&shard_path).map_err(|source| Qwen4WeightError::Io {
                path: shard_path.display().to_string(),
                source,
            })?;
            let mapped_len = mapped.len() as u64;
            for meta in entries {
                let end = meta
                    .file_offset
                    .checked_add(meta.byte_len as u64)
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: shard_path.display().to_string(),
                        reason: format!("tensor '{}' offset overflow", meta.name),
                    })?;
                if end > mapped_len {
                    return Err(Qwen4WeightError::InvalidFile {
                        path: shard_path.display().to_string(),
                        reason: format!(
                            "tensor '{}' end offset {end} exceeds shard size {mapped_len}",
                            meta.name
                        ),
                    });
                }
                tensors.insert(meta.name.clone(), meta);
            }
            shard_paths.push(shard_path);
            shards.push(Arc::new(mapped));
        }

        let text_prefix = detect_text_prefix(&tensors);
        let vision_prefix = detect_vision_prefix(&tensors);
        let norm_weight_centering = detect_norm_weight_centering(&tensors);

        let mut gpu_weight_bytes = 0u64;
        let mut ple_disk_bytes = 0u64;
        for meta in tensors.values() {
            if is_pad_tensor_name(&meta.name) || meta.name.starts_with("mtp.") {
                continue;
            }
            if is_ple_ngram_tensor_name(&meta.name) {
                ple_disk_bytes = ple_disk_bytes.saturating_add(meta.byte_len as u64);
            } else {
                gpu_weight_bytes = gpu_weight_bytes.saturating_add(meta.byte_len as u64);
            }
        }

        let digest = identity_hasher.finalize();
        let weight_identity = hex_lower(&digest);

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            shard_paths,
            shards,
            tensors,
            text_prefix,
            vision_prefix,
            norm_weight_centering,
            gpu_weight_bytes,
            ple_disk_bytes,
            weight_identity,
        })
    }

    /// Checkpoint directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Parsed and validated [`Qwen4Config`].
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Detected text backbone key prefix (e.g. `"model.language_model."`,
    /// `"language_model.model."`, or `"model."`).
    pub fn text_prefix(&self) -> &str {
        &self.text_prefix
    }

    /// Detected vision tower key prefix (e.g. `"model.visual."`, `"visual."`, or `"vision_tower."`).
    pub fn vision_prefix(&self) -> Option<&str> {
        self.vision_prefix.as_deref()
    }

    /// Storage convention for the 8 Qwen4 RMSNorm families
    /// (`hc_norm`, `ple.norm_{key,query,conv}`, `self_attn.{q,k}_norm`,
    /// `self_attn.indexer.{q,k}_layernorm`).
    ///
    /// Mirrors upstream `mlx-lm` (`qwen4_exp/checkpoint.py`): only Hugging Face
    /// (`model.language_model.*`) and `mlx-vlm` flat-layout checkpoints
    /// (`language_model.*` containing `.ngram_embedding.shards.`) store
    /// zero-centered weights ([`NormWeightCentering::ZeroCentered`], requiring
    /// `+1.0` folding); converted MLX checkpoints (`model.*` with per-head
    /// n-gram tables, or any other layout) already hold `1 + w`
    /// ([`NormWeightCentering::OneCentered`]).
    /// GDN `linear_attn.norm.weight` is always one-centered (`w`, not `1 + w`).
    pub const fn norm_weight_centering(&self) -> NormWeightCentering {
        self.norm_weight_centering
    }

    /// Sample representative folded RMSNorm tensors across multiple layers
    /// (explicitly excluding GDN `linear_attn.norm.weight`, which is always
    /// one-centered) and return a load-time sanity warning if their aggregate
    /// mean contradicts [`Self::norm_weight_centering`].
    pub fn norm_weight_centering_warning(&self) -> Option<String> {
        let mut suffixes = Vec::new();
        let num_layers = self.config.text.num_hidden_layers;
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
                suffixes.push(format!(
                    "layers.{layer_idx}.attn_hyper_connection.hc_norm.weight"
                ));
                suffixes.push(format!(
                    "layers.{layer_idx}.mlp_hyper_connection.hc_norm.weight"
                ));
                if self.config.text.layer_types.get(layer_idx)
                    == Some(&Qwen4LayerType::QwenSparseAttention)
                {
                    suffixes.push(format!("layers.{layer_idx}.self_attn.q_norm.weight"));
                    suffixes.push(format!("layers.{layer_idx}.self_attn.k_norm.weight"));
                }
            }
        }
        suffixes.push("hyper_connection_mixer.hc_norm.weight".to_string());

        let mut sample_means = Vec::new();
        for suffix in &suffixes {
            if let Some(meta) = self.resolve_text_tensor(suffix) {
                if let Ok(values) = self.read_tensor_f32(meta) {
                    if !values.is_empty() {
                        let mean = (values.iter().map(|&v| f64::from(v)).sum::<f64>()
                            / (values.len() as f64)) as f32;
                        sample_means.push(mean);
                    }
                }
            }
        }

        blocks::norm_weight_centering_warning("qwen4", self.norm_weight_centering, &sample_means)
    }

    /// Resident GPU weight byte budget (explicitly excludes mmap-backed PLE
    /// n-gram tables, padding tensors, and Phase-2 `mtp.*` tensors).
    pub const fn gpu_weight_bytes(&self) -> u64 {
        self.gpu_weight_bytes
    }

    /// Total on-disk bytes of offloaded mmap-backed PLE n-gram tables.
    pub const fn ple_disk_bytes(&self) -> u64 {
        self.ple_disk_bytes
    }

    /// Deterministic SHA-256 identity derived from `config.json` and safetensors headers.
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    /// Number of safetensors shards backing this checkpoint.
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// Paths to all safetensors shard files backing this checkpoint.
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Borrow all parsed tensor metadata entries.
    pub fn tensors(&self) -> &BTreeMap<String, TensorMeta> {
        &self.tensors
    }

    /// Create a zero-copy GPU upload context bound to `device`.
    pub fn upload_context<'a>(&'a self, device: &'a Device) -> Qwen4UploadContext<'a> {
        Qwen4UploadContext::new(device, self)
    }

    /// Create a GPU upload context for streamed MoE execution that excludes
    /// routed expert tensors from zero-copy shard `MTLBuffer` wrapping.
    pub fn upload_context_streamed<'a>(&'a self, device: &'a Device) -> Qwen4UploadContext<'a> {
        Qwen4UploadContext::new_streamed(device, self)
    }

    /// Build a validated per-layer, per-expert on-disk byte-span index covering
    /// `SwitchMlp`, `FusedGateUp`, and `PerExpert` across `Q4`/`Q5`/`Q6`/`Q8`
    /// (`G64` and `G128`, `scale_dtype ∈ {Bf16, F16, F32}`) and `BF16`.
    ///
    /// Validates every span with `checked_add` against canonicalized on-disk
    /// shard file lengths without reading any expert payload bytes.
    pub fn build_expert_disk_index(&self) -> Result<Vec<LayerExpertDiskIndex>, Qwen4WeightError> {
        let mut shard_lens = Vec::with_capacity(self.shard_paths.len());
        let mut canonical_paths = Vec::with_capacity(self.shard_paths.len());
        for path in &self.shard_paths {
            let canonical = fs::canonicalize(path).map_err(|source| Qwen4WeightError::Io {
                path: path.display().to_string(),
                source,
            })?;
            let len = fs::metadata(&canonical)
                .map_err(|source| Qwen4WeightError::Io {
                    path: canonical.display().to_string(),
                    source,
                })?
                .len();
            canonical_paths.push(canonical);
            shard_lens.push(len);
        }

        let text = &self.config.text;
        let num_layers = text.num_hidden_layers;
        let num_experts = text.num_experts;
        let hidden_size = text.hidden_size;
        let inter = text.moe_intermediate_size;
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            let layout = self.resolve_moe_experts(layer_idx)?;
            let layer_index = build_layer_expert_disk_index(
                layer_idx,
                num_experts,
                hidden_size,
                inter,
                &layout,
                &shard_lens,
                &canonical_paths,
            )?;
            layers.push(layer_index);
        }

        Ok(layers)
    }

    /// Exact post-normalization GPU slot bytes for all routed experts computed
    /// from a prebuilt disk index (`sum_l num_experts * MoeSlotPrecision::bytes_per_expert()`).
    pub fn routed_expert_weight_bytes_from_index(
        &self,
        layers: &[LayerExpertDiskIndex],
    ) -> Result<usize, Qwen4WeightError> {
        let mut total = 0usize;
        for layer in layers {
            let layer_bytes = layer.gpu_total_bytes()?;
            total =
                total
                    .checked_add(layer_bytes)
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: self.dir.display().to_string(),
                        reason: "total routed expert GPU byte size overflow".to_owned(),
                    })?;
        }
        Ok(total)
    }

    /// Exact post-normalization GPU slot bytes for all routed experts across all
    /// decoder layers (matching `MoeSlotPrecision::bytes_per_expert()`).
    pub fn routed_expert_weight_bytes(&self) -> Result<usize, Qwen4WeightError> {
        let layers = self.build_expert_disk_index()?;
        self.routed_expert_weight_bytes_from_index(&layers)
    }

    /// Total non-expert GPU weight bytes (excluding offloaded `ple_disk_bytes`
    /// and all routed expert tensors) computed from a prebuilt disk index.
    pub fn non_expert_weight_bytes_from_index(
        &self,
        layers: &[LayerExpertDiskIndex],
    ) -> Result<usize, Qwen4WeightError> {
        let raw_routed_bytes: usize = layers
            .iter()
            .map(|layer| layer.on_disk_total_bytes)
            .fold(0usize, usize::saturating_add);
        let gpu_weight_usize = usize::try_from(self.gpu_weight_bytes).unwrap_or(usize::MAX);
        Ok(gpu_weight_usize.saturating_sub(raw_routed_bytes))
    }

    /// Total non-expert GPU weight bytes (excluding offloaded `ple_disk_bytes`
    /// and all routed expert tensors).
    pub fn non_expert_weight_bytes(&self) -> Result<usize, Qwen4WeightError> {
        let layers = self.build_expert_disk_index()?;
        self.non_expert_weight_bytes_from_index(&layers)
    }

    /// Estimate the maximum GPU bytes required by `PleGpuSlab` across all PLE
    /// layers for `ple_cache_rows` using safetensors header metadata only (`0`
    /// payload bytes read).
    pub fn estimate_ple_gpu_slab_bytes(&self, ple_cache_rows: usize) -> usize {
        if ple_cache_rows == 0 || self.config.text.ple_layer_ids.is_empty() {
            return 0;
        }
        let mut total = 0usize;
        for layer_idx in 0..self.config.text.num_hidden_layers {
            if !self.config.text.is_ple_layer(layer_idx) {
                continue;
            }
            match self.open_ple_table(layer_idx) {
                Ok(table) => {
                    let rows = ple_cache_rows.min(table.row_count());
                    let row_width = table.row_width();
                    let layer_bytes = if let Some(fmt) = table.uniform_affine_g64_format() {
                        rows.saturating_mul(fmt.row_stride_bytes(row_width))
                    } else {
                        rows.saturating_mul(row_width.saturating_mul(size_of::<u16>()))
                    };
                    total = total.saturating_add(layer_bytes);
                }
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "failed to open PLE table for layer {layer_idx} during GPU slab estimation: {err}"
                    );
                }
            }
        }
        total
    }

    /// Resolve a text-backbone tensor by relative suffix (e.g.
    /// `"embed_tokens.weight"` or `"layers.0.linear_attn.conv1d.weight"`).
    pub fn resolve_text_tensor(&self, suffix: &str) -> Option<&TensorMeta> {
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

    /// Resolve `lm_head` across `"lm_head.*"`, `"language_model.lm_head.*"`,
    /// and `"model.lm_head.*"`.
    pub fn resolve_lm_head_linear(&self) -> Result<LinearTensorSpec, Qwen4WeightError> {
        let out = self.config.text.vocab_size;
        let inp = self.config.text.hidden_size;
        for base in ["lm_head", "language_model.lm_head", "model.lm_head"] {
            if self.tensors.contains_key(&format!("{base}.weight")) {
                return self.resolve_linear_exact(base, out, inp, false);
            }
        }
        if self.config.tie_word_embeddings {
            return self.resolve_text_linear("embed_tokens", out, inp);
        }
        Err(Qwen4WeightError::MissingTensor {
            name: "lm_head.weight".to_owned(),
        })
    }

    /// Resolve a vision tensor by relative suffix (e.g. `"patch_embed.proj.weight"`).
    pub fn resolve_vision_tensor(&self, suffix: &str) -> Option<&TensorMeta> {
        if let Some(prefix) = &self.vision_prefix {
            let primary = format!("{prefix}{suffix}");
            if let Some(meta) = self.tensors.get(&primary) {
                return Some(meta);
            }
        }
        for prefix in VISION_TENSOR_PREFIXES {
            let key = format!("{prefix}{suffix}");
            if let Some(meta) = self.tensors.get(&key) {
                return Some(meta);
            }
        }
        None
    }

    /// Zero-copy read-only byte slice of `meta` directly from its `MappedShard`.
    pub fn read_tensor_bytes(&self, meta: &TensorMeta) -> Result<&[u8], Qwen4WeightError> {
        slice_tensor(&self.shards, meta)
    }

    /// Decode a `BF16`, `F16`, or `F32` tensor into `Vec<f32>`.
    pub fn read_tensor_f32(&self, meta: &TensorMeta) -> Result<Vec<f32>, Qwen4WeightError> {
        if !meta.dtype.is_float() {
            return Err(Qwen4WeightError::DtypeMismatch {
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

    /// Decode an `I64` or `I32` tensor into `Vec<i64>` (used for optional PLE metadata).
    pub fn read_tensor_i64(&self, meta: &TensorMeta) -> Result<Vec<i64>, Qwen4WeightError> {
        let raw = self.read_tensor_bytes(meta)?;
        match meta.dtype {
            Dtype::I64 => Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect()),
            Dtype::I32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i64::from(i32::from_le_bytes(c)))
                .collect()),
            other => Err(Qwen4WeightError::DtypeMismatch {
                name: meta.name.clone(),
                expected: "I64 or I32".to_owned(),
                actual: other,
            }),
        }
    }

    /// Resolve a 2D linear module under the text backbone (e.g.
    /// `"layers.0.self_attn.q_proj"`).
    pub fn resolve_text_linear(
        &self,
        module_suffix: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<LinearTensorSpec, Qwen4WeightError> {
        let weight = self
            .resolve_text_tensor(&format!("{module_suffix}.weight"))
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}{module_suffix}.weight", self.text_prefix),
            })?;
        let base = weight
            .name
            .strip_suffix(".weight")
            .unwrap_or(&weight.name)
            .to_owned();
        self.resolve_linear_exact(&base, expected_out, expected_in, false)
    }

    /// Materialize CPU bytes for a 2D linear weight normalized to `BF16` or
    /// `Q{4,5,6,8}G64` (`BF16` scales/biases), expanding `G128 -> G64` when needed.
    pub fn load_linear_g64_bytes(
        &self,
        spec: &LinearTensorSpec,
    ) -> Result<LoadedLinearBytes, Qwen4WeightError> {
        match spec.format {
            LinearFormat::Bf16 => Ok(LoadedLinearBytes::Bf16 {
                weight: self.read_tensor_bytes(&spec.weight)?.to_vec(),
            }),
            LinearFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            } => {
                let s_meta =
                    spec.scales
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.scales", spec.module_key),
                        })?;
                let b_meta =
                    spec.biases
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.biases", spec.module_key),
                        })?;
                let weight = self.read_tensor_bytes(&spec.weight)?.to_vec();
                let s_raw = self.read_tensor_bytes(s_meta)?;
                let b_raw = self.read_tensor_bytes(b_meta)?;
                match group_size {
                    QUANT_GROUP_64 => Ok(LoadedLinearBytes::AffineG64 {
                        bits,
                        weight,
                        scales_bf16: cast_metadata_to_bf16(s_raw, scale_dtype, s_meta.elements())?,
                        biases_bf16: cast_metadata_to_bf16(b_raw, scale_dtype, b_meta.elements())?,
                        expanded_from_g128: false,
                    }),
                    QUANT_GROUP_128 => {
                        let groups_128 = spec.in_features / QUANT_GROUP_128;
                        Ok(LoadedLinearBytes::AffineG64 {
                            bits,
                            weight,
                            scales_bf16: expand_g128_metadata_to_g64_bf16(
                                s_raw,
                                scale_dtype,
                                spec.out_features,
                                groups_128,
                            )?,
                            biases_bf16: expand_g128_metadata_to_g64_bf16(
                                b_raw,
                                scale_dtype,
                                spec.out_features,
                                groups_128,
                            )?,
                            expanded_from_g128: true,
                        })
                    }
                    other => Err(Qwen4WeightError::UnsupportedQuant {
                        name: spec.module_key.clone(),
                        reason: format!(
                            "linear G64 loader supports group_size 64 or 128, got {other}"
                        ),
                    }),
                }
            }
        }
    }

    /// Materialize CPU bytes for a 3D stacked linear weight normalized to
    /// `BF16` or `Q{4,5,6,8}G64` (`BF16` scales/biases), expanding `G128 -> G64`.
    pub fn load_stacked_linear_g64_bytes(
        &self,
        spec: &StackedLinearSpec,
    ) -> Result<LoadedLinearBytes, Qwen4WeightError> {
        match spec.format {
            LinearFormat::Bf16 => Ok(LoadedLinearBytes::Bf16 {
                weight: self.read_tensor_bytes(&spec.weight)?.to_vec(),
            }),
            LinearFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            } => {
                let s_meta =
                    spec.scales
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.scales", spec.module_key),
                        })?;
                let b_meta =
                    spec.biases
                        .as_ref()
                        .ok_or_else(|| Qwen4WeightError::MissingTensor {
                            name: format!("{}.biases", spec.module_key),
                        })?;
                let weight = self.read_tensor_bytes(&spec.weight)?.to_vec();
                let s_raw = self.read_tensor_bytes(s_meta)?;
                let b_raw = self.read_tensor_bytes(b_meta)?;
                let total_rows = spec.num_experts * spec.out_features;
                match group_size {
                    QUANT_GROUP_64 => Ok(LoadedLinearBytes::AffineG64 {
                        bits,
                        weight,
                        scales_bf16: cast_metadata_to_bf16(s_raw, scale_dtype, s_meta.elements())?,
                        biases_bf16: cast_metadata_to_bf16(b_raw, scale_dtype, b_meta.elements())?,
                        expanded_from_g128: false,
                    }),
                    QUANT_GROUP_128 => {
                        let groups_128 = spec.in_features / QUANT_GROUP_128;
                        Ok(LoadedLinearBytes::AffineG64 {
                            bits,
                            weight,
                            scales_bf16: expand_g128_metadata_to_g64_bf16(
                                s_raw,
                                scale_dtype,
                                total_rows,
                                groups_128,
                            )?,
                            biases_bf16: expand_g128_metadata_to_g64_bf16(
                                b_raw,
                                scale_dtype,
                                total_rows,
                                groups_128,
                            )?,
                            expanded_from_g128: true,
                        })
                    }
                    other => Err(Qwen4WeightError::UnsupportedQuant {
                        name: spec.module_key.clone(),
                        reason: format!(
                            "stacked MoE G64 loader supports group_size 64 or 128, got {other}"
                        ),
                    }),
                }
            }
        }
    }

    /// Split a fused `[E, 2 * I, H]` `experts.gate_up_proj` stacked tensor into
    /// separate `[E, I, H]` `gate` and `up` `LoadedLinearBytes` (applying
    /// `G128 -> G64` expansion when needed).
    pub fn split_fused_gate_up_g64_bytes(
        &self,
        spec: &StackedLinearSpec,
    ) -> Result<(LoadedLinearBytes, LoadedLinearBytes), Qwen4WeightError> {
        if !spec.out_features.is_multiple_of(2) {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: spec.module_key.clone(),
                expected: "even fused gate_up out_features".to_owned(),
                actual: vec![spec.num_experts, spec.out_features, spec.in_features],
            });
        }
        let half_out = spec.out_features / 2;
        let combined = self.load_stacked_linear_g64_bytes(spec)?;
        match combined {
            LoadedLinearBytes::Bf16 { weight } => {
                let row_bytes = spec.in_features * 2;
                let half_bytes = half_out * row_bytes;
                let expert_bytes = 2 * half_bytes;
                let mut gate = Vec::with_capacity(spec.num_experts * half_bytes);
                let mut up = Vec::with_capacity(spec.num_experts * half_bytes);
                for e in 0..spec.num_experts {
                    let base = e * expert_bytes;
                    gate.extend_from_slice(&weight[base..base + half_bytes]);
                    up.extend_from_slice(&weight[base + half_bytes..base + expert_bytes]);
                }
                Ok((
                    LoadedLinearBytes::Bf16 { weight: gate },
                    LoadedLinearBytes::Bf16 { weight: up },
                ))
            }
            LoadedLinearBytes::AffineG64 {
                bits,
                weight,
                scales_bf16,
                biases_bf16,
                expanded_from_g128,
            } => {
                let w_row_bytes = bits.packed_words(spec.in_features) * 4;
                let w_half_bytes = half_out * w_row_bytes;
                let w_expert_bytes = 2 * w_half_bytes;
                let m_row_bytes = (spec.in_features / QUANT_GROUP_64) * 2;
                let m_half_bytes = half_out * m_row_bytes;
                let m_expert_bytes = 2 * m_half_bytes;

                let mut g_w = Vec::with_capacity(spec.num_experts * w_half_bytes);
                let mut u_w = Vec::with_capacity(spec.num_experts * w_half_bytes);
                let mut g_s = Vec::with_capacity(spec.num_experts * m_half_bytes);
                let mut u_s = Vec::with_capacity(spec.num_experts * m_half_bytes);
                let mut g_b = Vec::with_capacity(spec.num_experts * m_half_bytes);
                let mut u_b = Vec::with_capacity(spec.num_experts * m_half_bytes);

                for e in 0..spec.num_experts {
                    let wb = e * w_expert_bytes;
                    g_w.extend_from_slice(&weight[wb..wb + w_half_bytes]);
                    u_w.extend_from_slice(&weight[wb + w_half_bytes..wb + w_expert_bytes]);

                    let mb = e * m_expert_bytes;
                    g_s.extend_from_slice(&scales_bf16[mb..mb + m_half_bytes]);
                    u_s.extend_from_slice(&scales_bf16[mb + m_half_bytes..mb + m_expert_bytes]);
                    g_b.extend_from_slice(&biases_bf16[mb..mb + m_half_bytes]);
                    u_b.extend_from_slice(&biases_bf16[mb + m_half_bytes..mb + m_expert_bytes]);
                }

                Ok((
                    LoadedLinearBytes::AffineG64 {
                        bits,
                        weight: g_w,
                        scales_bf16: g_s,
                        biases_bf16: g_b,
                        expanded_from_g128,
                    },
                    LoadedLinearBytes::AffineG64 {
                        bits,
                        weight: u_w,
                        scales_bf16: u_s,
                        biases_bf16: u_b,
                        expanded_from_g128,
                    },
                ))
            }
        }
    }

    /// Resolve a decoder layer's `attn_hyper_connection` or `mlp_hyper_connection`
    /// supporting both folded (`[hc_lowrank + hc_count, hc*H]`) and separate
    /// (`[hc_lowrank, hc*H]` + `block_inject_weight [hc_count, hc*H]`) layouts.
    pub fn resolve_hc_layer(
        &self,
        layer_idx: usize,
        kind: HcSlotKind,
    ) -> Result<HcLayerSpec, Qwen4WeightError> {
        let base_suffix = format!("layers.{layer_idx}.{}", kind.field_name());
        let hc_hidden = self.config.text.hc_hidden_size();
        let hc_lowrank = self.config.text.hc_lowrank;
        let hc_count = self.config.text.hc_count;

        let hc_norm = self
            .resolve_text_tensor(&format!("{base_suffix}.hc_norm.weight"))
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}{base_suffix}.hc_norm.weight", self.text_prefix),
            })?
            .clone();
        if hc_norm.shape != [hc_hidden] {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: hc_norm.name,
                expected: format!("[{hc_hidden}]"),
                actual: hc_norm.shape,
            });
        }
        let input_mix_up = self.resolve_text_linear(
            &format!("{base_suffix}.input_mix_weight_up"),
            hc_hidden,
            hc_lowrank,
        )?;

        let down_weight = self
            .resolve_text_tensor(&format!("{base_suffix}.input_mix_weight_down.weight"))
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!(
                    "{}{base_suffix}.input_mix_weight_down.weight",
                    self.text_prefix
                ),
            })?;
        let down_base = down_weight
            .name
            .strip_suffix(".weight")
            .unwrap_or(&down_weight.name)
            .to_owned();
        if down_weight.shape.len() != 2 {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: down_weight.name.clone(),
                expected: format!(
                    "[{hc_lowrank}, {hc_hidden}] or [{}, {hc_hidden}]",
                    hc_lowrank + hc_count
                ),
                actual: down_weight.shape.clone(),
            });
        }

        let down_rows = down_weight.shape[0];
        let down_and_inject = if down_rows == hc_lowrank + hc_count {
            let folded =
                self.resolve_linear_exact(&down_base, hc_lowrank + hc_count, hc_hidden, false)?;
            HcProjectionLayout::Folded {
                down_and_inject: Box::new(folded),
            }
        } else if down_rows == hc_lowrank {
            let down = self.resolve_linear_exact(&down_base, hc_lowrank, hc_hidden, false)?;
            let inject = self.resolve_text_linear(
                &format!("{base_suffix}.block_inject_weight"),
                hc_count,
                hc_hidden,
            )?;
            HcProjectionLayout::Separate {
                down: Box::new(down),
                inject: Box::new(inject),
            }
        } else {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: down_weight.name.clone(),
                expected: format!(
                    "[{hc_lowrank}, {hc_hidden}] (separate) or [{}, {hc_hidden}] (folded)",
                    hc_lowrank + hc_count
                ),
                actual: down_weight.shape.clone(),
            });
        };

        Ok(HcLayerSpec {
            hc_norm,
            input_mix_up,
            down_and_inject,
        })
    }

    /// Resolve the final `hyper_connection_mixer` before `lm_head`.
    pub fn resolve_final_hc(&self) -> Result<HcLayerSpec, Qwen4WeightError> {
        let base_suffix = "hyper_connection_mixer";
        let hc_hidden = self.config.text.hc_hidden_size();
        let hc_lowrank = self.config.text.hc_lowrank;
        let hc_norm = self
            .resolve_text_tensor(&format!("{base_suffix}.hc_norm.weight"))
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{}{base_suffix}.hc_norm.weight", self.text_prefix),
            })?
            .clone();
        if hc_norm.shape != [hc_hidden] {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: hc_norm.name,
                expected: format!("[{hc_hidden}]"),
                actual: hc_norm.shape,
            });
        }
        let input_mix_up = self.resolve_text_linear(
            &format!("{base_suffix}.input_mix_weight_up"),
            hc_hidden,
            hc_lowrank,
        )?;
        let down = self.resolve_text_linear(
            &format!("{base_suffix}.input_mix_weight_down"),
            hc_lowrank,
            hc_hidden,
        )?;
        Ok(HcLayerSpec {
            hc_norm,
            input_mix_up,
            down_and_inject: HcProjectionLayout::MixOnly {
                down: Box::new(down),
            },
        })
    }

    /// Resolve routed MoE experts for decoder layer `layer_idx` across
    /// `switch_mlp`, fused `experts.gate_up_proj`, and per-expert layouts.
    pub fn resolve_moe_experts(
        &self,
        layer_idx: usize,
    ) -> Result<MoeExpertLayout, Qwen4WeightError> {
        let e = self.config.text.num_experts;
        let h = self.config.text.hidden_size;
        let inter = self.config.text.moe_intermediate_size;
        let mlp_prefix = format!("layers.{layer_idx}.mlp");

        // 1. Stacked `switch_mlp.{gate_proj,up_proj,down_proj}`
        if self
            .resolve_text_tensor(&format!("{mlp_prefix}.switch_mlp.gate_proj.weight"))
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
            return Ok(MoeExpertLayout::SwitchMlp {
                gate: Box::new(gate),
                up: Box::new(up),
                down: Box::new(down),
            });
        }

        // 2. Raw HF fused `experts.gate_up_proj` + `experts.down_proj`
        if self
            .resolve_text_tensor(&format!("{mlp_prefix}.experts.gate_up_proj.weight"))
            .is_some()
            || self
                .resolve_text_tensor(&format!("{mlp_prefix}.experts.gate_up_proj"))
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
            return Ok(MoeExpertLayout::FusedGateUp {
                gate_up: Box::new(gate_up),
                down: Box::new(down),
            });
        }

        // 3. Per-expert `experts.{0..E-1}.{gate_proj,up_proj,down_proj}`
        if self
            .resolve_text_tensor(&format!("{mlp_prefix}.experts.0.gate_proj.weight"))
            .is_some()
        {
            let mut gate = Vec::with_capacity(e);
            let mut up = Vec::with_capacity(e);
            let mut down = Vec::with_capacity(e);
            for expert_idx in 0..e {
                gate.push(self.resolve_text_linear(
                    &format!("{mlp_prefix}.experts.{expert_idx}.gate_proj"),
                    inter,
                    h,
                )?);
                up.push(self.resolve_text_linear(
                    &format!("{mlp_prefix}.experts.{expert_idx}.up_proj"),
                    inter,
                    h,
                )?);
                down.push(self.resolve_text_linear(
                    &format!("{mlp_prefix}.experts.{expert_idx}.down_proj"),
                    h,
                    inter,
                )?);
            }
            return Ok(MoeExpertLayout::PerExpert { gate, up, down });
        }

        Err(Qwen4WeightError::MissingTensor {
            name: format!(
                "{}{mlp_prefix}.switch_mlp.gate_proj.weight (or experts.gate_up_proj / experts.0.gate_proj.weight)",
                self.text_prefix
            ),
        })
    }

    /// Open the lazy mmap-backed PLE n-gram table for 0-indexed `layer_idx`.
    ///
    /// Supports:
    /// - `ngram_embedding.shards.{0..N-1}` or `ngram_embedding.shard_{0..N-1}`
    /// - `ngram_embedding.{0..H-1}` (per-head)
    /// - `ngram_embedding.weight` (single flat)
    ///
    /// Supported dtypes: `BF16`, `F16`, `F32`, or affine `Q4/Q5/Q6/Q8` with
    /// `group_size` in `{32, 64, 128}`.
    pub fn open_ple_table(&self, layer_idx: usize) -> Result<PleMmapTable, Qwen4WeightError> {
        if !self.config.text.is_ple_layer(layer_idx) {
            return Err(Qwen4WeightError::InvalidFile {
                path: self.dir.display().to_string(),
                reason: format!("layer {layer_idx} is not a PLE layer"),
            });
        }
        let ple_emb_prefix = format!("layers.{layer_idx}.ple.ple_embedding");
        let row_width = self.config.text.ple_head_dim();
        let ngram_heads = self.config.text.ngram_heads();

        let layer_multipliers = self
            .resolve_text_tensor(&format!("{ple_emb_prefix}.layer_multipliers"))
            .map(|m| self.read_tensor_i64(m))
            .transpose()?;
        let ngram_heads_offsets = self
            .resolve_text_tensor(&format!("{ple_emb_prefix}.ngram_heads_offsets"))
            .map(|m| self.read_tensor_i64(m))
            .transpose()?;
        let ngram_heads_vocab_sizes = self
            .resolve_text_tensor(&format!("{ple_emb_prefix}.ngram_heads_vocab_sizes"))
            .map(|m| self.read_tensor_i64(m))
            .transpose()?;

        // 1. Sharded flat (`shards.{i}` or `shard_{i}`)
        let mut sharded_segments = Vec::new();
        for pattern in ["ngram_embedding.shards.", "ngram_embedding.shard_"] {
            if self
                .resolve_text_tensor(&format!("{ple_emb_prefix}.{pattern}0.weight"))
                .is_some()
            {
                let mut idx = 0usize;
                let mut row_start = 0usize;
                while let Some(weight) =
                    self.resolve_text_tensor(&format!("{ple_emb_prefix}.{pattern}{idx}.weight"))
                {
                    let seg = self.build_ple_segment(weight, row_start, row_width)?;
                    row_start += seg.row_count;
                    sharded_segments.push(seg);
                    idx += 1;
                }
                if !sharded_segments.is_empty() {
                    let disk_bytes = sum_segment_bytes(&sharded_segments);
                    let uniform_affine_g64_format = PleMmapTable::compute_uniform_affine_g64_format(
                        row_width,
                        &sharded_segments,
                    );
                    let (nocache_files, shards) =
                        open_ple_sources(&self.shard_paths, &self.shards, &sharded_segments);
                    return Ok(PleMmapTable {
                        layer_idx,
                        layout: PleMmapLayout::ShardedFlat {
                            shard_count: sharded_segments.len(),
                        },
                        row_count: row_start,
                        row_width,
                        disk_bytes,
                        segments: sharded_segments,
                        uniform_affine_g64_format,
                        nocache_files,
                        shards,
                        layer_multipliers,
                        ngram_heads_offsets,
                        ngram_heads_vocab_sizes,
                    });
                }
            }
        }

        // 2. Per-head (`ngram_embedding.{0..H-1}.weight`)
        if self
            .resolve_text_tensor(&format!("{ple_emb_prefix}.ngram_embedding.0.weight"))
            .is_some()
        {
            let mut head_segments = Vec::with_capacity(ngram_heads);
            let mut row_start = 0usize;
            for head_idx in 0..ngram_heads {
                let weight = self
                    .resolve_text_tensor(&format!(
                        "{ple_emb_prefix}.ngram_embedding.{head_idx}.weight"
                    ))
                    .ok_or_else(|| Qwen4WeightError::MissingTensor {
                        name: format!(
                            "{}{ple_emb_prefix}.ngram_embedding.{head_idx}.weight",
                            self.text_prefix
                        ),
                    })?;
                let seg = self.build_ple_segment(weight, row_start, row_width)?;
                row_start += seg.row_count;
                head_segments.push(seg);
            }
            let disk_bytes = sum_segment_bytes(&head_segments);
            let uniform_affine_g64_format =
                PleMmapTable::compute_uniform_affine_g64_format(row_width, &head_segments);
            let (nocache_files, shards) =
                open_ple_sources(&self.shard_paths, &self.shards, &head_segments);
            return Ok(PleMmapTable {
                layer_idx,
                layout: PleMmapLayout::PerHead {
                    head_count: head_segments.len(),
                },
                row_count: row_start,
                row_width,
                disk_bytes,
                segments: head_segments,
                uniform_affine_g64_format,
                nocache_files,
                shards,
                layer_multipliers,
                ngram_heads_offsets,
                ngram_heads_vocab_sizes,
            });
        }

        // 3. Single flat (`ngram_embedding.weight`)
        if let Some(weight) =
            self.resolve_text_tensor(&format!("{ple_emb_prefix}.ngram_embedding.weight"))
        {
            let seg = self.build_ple_segment(weight, 0, row_width)?;
            let row_count = seg.row_count;
            let segments = vec![seg];
            let disk_bytes = sum_segment_bytes(&segments);
            let uniform_affine_g64_format =
                PleMmapTable::compute_uniform_affine_g64_format(row_width, &segments);
            let (nocache_files, shards) =
                open_ple_sources(&self.shard_paths, &self.shards, &segments);
            return Ok(PleMmapTable {
                layer_idx,
                layout: PleMmapLayout::SingleFlat,
                row_count,
                row_width,
                disk_bytes,
                segments,
                uniform_affine_g64_format,
                nocache_files,
                shards,
                layer_multipliers,
                ngram_heads_offsets,
                ngram_heads_vocab_sizes,
            });
        }

        Err(Qwen4WeightError::MissingTensor {
            name: format!(
                "{}{ple_emb_prefix}.ngram_embedding (shards.0, shard_0, 0, or weight)",
                self.text_prefix
            ),
        })
    }

    fn build_ple_segment(
        &self,
        weight: &TensorMeta,
        row_start: usize,
        expected_row_width: usize,
    ) -> Result<PleTableSegment, Qwen4WeightError> {
        if weight.shape.len() != 2 {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: weight.name.clone(),
                expected: format!("[rows, {expected_row_width}] (or packed U32)"),
                actual: weight.shape.clone(),
            });
        }
        let row_count = weight.shape[0];
        let base = weight.name.strip_suffix(".weight").unwrap_or(&weight.name);
        let scales = self.tensors.get(&format!("{base}.scales")).cloned();
        let biases = self.tensors.get(&format!("{base}.biases")).cloned();

        if weight.dtype.is_float() && scales.is_none() && biases.is_none() {
            if weight.shape[1] != expected_row_width {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: weight.name.clone(),
                    expected: format!("[{row_count}, {expected_row_width}]"),
                    actual: weight.shape.clone(),
                });
            }
            return Ok(PleTableSegment {
                row_start,
                row_count,
                row_width: expected_row_width,
                format: PleRowFormat::Float(weight.dtype),
                weight: weight.clone(),
                scales: None,
                biases: None,
            });
        }

        if weight.dtype != Dtype::U32 {
            return Err(Qwen4WeightError::DtypeMismatch {
                name: weight.name.clone(),
                expected: "BF16/F16/F32 or quantized U32".to_owned(),
                actual: weight.dtype,
            });
        }
        let s_meta = scales.ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: format!("{base}.scales"),
        })?;
        let b_meta = biases.ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: format!("{base}.biases"),
        })?;
        let (bits, group_size, scale_dtype) = infer_and_validate_affine(
            base,
            &weight.shape,
            &s_meta,
            &b_meta,
            &[row_count],
            expected_row_width,
            true,
        )?;
        Ok(PleTableSegment {
            row_start,
            row_count,
            row_width: expected_row_width,
            format: PleRowFormat::Affine {
                bits,
                group_size,
                scale_dtype,
            },
            weight: weight.clone(),
            scales: Some(s_meta),
            biases: Some(b_meta),
        })
    }

    fn resolve_linear_exact(
        &self,
        base: &str,
        expected_out: usize,
        expected_in: usize,
        allow_g32: bool,
    ) -> Result<LinearTensorSpec, Qwen4WeightError> {
        let weight = self
            .tensors
            .get(&format!("{base}.weight"))
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: format!("{base}.weight"),
            })?
            .clone();
        let scales = self.tensors.get(&format!("{base}.scales")).cloned();
        let biases = self.tensors.get(&format!("{base}.biases")).cloned();

        if scales.is_none() && biases.is_none() {
            if weight.dtype != Dtype::Bf16 {
                return Err(Qwen4WeightError::DtypeMismatch {
                    name: weight.name,
                    expected: "BF16".to_owned(),
                    actual: weight.dtype,
                });
            }
            if weight.shape != [expected_out, expected_in] {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: weight.name,
                    expected: format!("[{expected_out}, {expected_in}]"),
                    actual: weight.shape,
                });
            }
            return Ok(LinearTensorSpec {
                module_key: base.to_owned(),
                out_features: expected_out,
                in_features: expected_in,
                format: LinearFormat::Bf16,
                weight,
                scales: None,
                biases: None,
            });
        }

        if weight.dtype != Dtype::U32 {
            return Err(Qwen4WeightError::DtypeMismatch {
                name: weight.name,
                expected: "U32 (affine quantized)".to_owned(),
                actual: weight.dtype,
            });
        }
        let s_meta = scales.ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: format!("{base}.scales"),
        })?;
        let b_meta = biases.ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: format!("{base}.biases"),
        })?;
        let (bits, group_size, scale_dtype) = infer_and_validate_affine(
            base,
            &weight.shape,
            &s_meta,
            &b_meta,
            &[expected_out],
            expected_in,
            allow_g32,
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
    ) -> Result<StackedLinearSpec, Qwen4WeightError> {
        let weight = self
            .resolve_text_tensor(&format!("{module_suffix}.weight"))
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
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
    ) -> Result<StackedLinearSpec, Qwen4WeightError> {
        let (weight, base) =
            if let Some(w) = self.resolve_text_tensor(&format!("{module_suffix}.weight")) {
                let b = w.name.strip_suffix(".weight").unwrap_or(&w.name).to_owned();
                (w.clone(), b)
            } else if let Some(w) = self.resolve_text_tensor(module_suffix) {
                (w.clone(), w.name.clone())
            } else {
                return Err(Qwen4WeightError::MissingTensor {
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
    ) -> Result<StackedLinearSpec, Qwen4WeightError> {
        if scales.is_none() && biases.is_none() {
            if weight.dtype != Dtype::Bf16 {
                return Err(Qwen4WeightError::DtypeMismatch {
                    name: weight.name,
                    expected: "BF16".to_owned(),
                    actual: weight.dtype,
                });
            }
            if weight.shape != [num_experts, expected_out, expected_in] {
                return Err(Qwen4WeightError::ShapeMismatch {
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
                format: LinearFormat::Bf16,
                weight,
                scales: None,
                biases: None,
            });
        }
        if weight.dtype != Dtype::U32 {
            return Err(Qwen4WeightError::DtypeMismatch {
                name: weight.name,
                expected: "U32 (affine quantized)".to_owned(),
                actual: weight.dtype,
            });
        }
        let s_meta = scales.ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: format!("{base}.scales"),
        })?;
        let b_meta = biases.ok_or_else(|| Qwen4WeightError::MissingTensor {
            name: format!("{base}.biases"),
        })?;
        let (bits, group_size, scale_dtype) = infer_and_validate_affine(
            &base,
            &weight.shape,
            &s_meta,
            &b_meta,
            &[num_experts, expected_out],
            expected_in,
            false,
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

fn infer_and_validate_affine(
    base: &str,
    weight_shape: &[usize],
    scales: &TensorMeta,
    biases: &TensorMeta,
    leading_dims: &[usize],
    expected_in: usize,
    allow_g32: bool,
) -> Result<(QuantBits, usize, Dtype), Qwen4WeightError> {
    let rank = leading_dims.len() + 1;
    if weight_shape.len() != rank || &weight_shape[..leading_dims.len()] != leading_dims {
        return Err(Qwen4WeightError::ShapeMismatch {
            name: format!("{base}.weight"),
            expected: format!("{leading_dims:?} + [packed_cols]"),
            actual: weight_shape.to_vec(),
        });
    }
    if scales.shape.len() != rank || &scales.shape[..leading_dims.len()] != leading_dims {
        return Err(Qwen4WeightError::ShapeMismatch {
            name: scales.name.clone(),
            expected: format!("{leading_dims:?} + [groups]"),
            actual: scales.shape.clone(),
        });
    }
    if biases.shape != scales.shape {
        return Err(Qwen4WeightError::ShapeMismatch {
            name: biases.name.clone(),
            expected: format!("{:?}", scales.shape),
            actual: biases.shape.clone(),
        });
    }
    if !scales.dtype.is_float() {
        return Err(Qwen4WeightError::DtypeMismatch {
            name: scales.name.clone(),
            expected: "BF16, F16, or F32".to_owned(),
            actual: scales.dtype,
        });
    }
    if biases.dtype != scales.dtype {
        return Err(Qwen4WeightError::DtypeMismatch {
            name: biases.name.clone(),
            expected: format!("{:?}", scales.dtype),
            actual: biases.dtype,
        });
    }
    let packed_cols = weight_shape[rank - 1];
    let groups = scales.shape[rank - 1];
    if groups == 0 || !expected_in.is_multiple_of(groups) {
        return Err(Qwen4WeightError::UnsupportedQuant {
            name: base.to_owned(),
            reason: format!(
                "in_features ({expected_in}) is not divisible by scales group count ({groups})"
            ),
        });
    }
    let group_size = expected_in / groups;
    let group_ok = match group_size {
        QUANT_GROUP_64 | QUANT_GROUP_128 => true,
        QUANT_GROUP_32 => allow_g32,
        _ => false,
    };
    if !group_ok {
        return Err(Qwen4WeightError::UnsupportedQuant {
            name: base.to_owned(),
            reason: format!("unsupported affine group_size {group_size}"),
        });
    }
    if expected_in == 0 || !(packed_cols * 32).is_multiple_of(expected_in) {
        return Err(Qwen4WeightError::UnsupportedQuant {
            name: base.to_owned(),
            reason: format!(
                "packed_cols ({packed_cols}) does not match an integer bit width for in_features ({expected_in})"
            ),
        });
    }
    let bits_raw = ((packed_cols * 32) / expected_in) as u32;
    let bits = QuantBits::from_u32(bits_raw).ok_or_else(|| Qwen4WeightError::UnsupportedQuant {
        name: base.to_owned(),
        reason: format!("unsupported affine bit width {bits_raw}"),
    })?;
    Ok((bits, group_size, scales.dtype))
}

fn open_ple_sources(
    shard_paths: &[PathBuf],
    all_shards: &[Arc<MappedShard>],
    segments: &[PleTableSegment],
) -> (Vec<Option<File>>, Vec<Option<Arc<MappedShard>>>) {
    let len = all_shards.len();
    let mut needed = vec![false; len];
    for seg in segments {
        for meta in [Some(&seg.weight), seg.scales.as_ref(), seg.biases.as_ref()]
            .into_iter()
            .flatten()
        {
            if meta.shard_index < len {
                needed[meta.shard_index] = true;
            }
        }
    }
    let mut nocache_files = Vec::with_capacity(len);
    let mut retained = Vec::with_capacity(len);
    for (idx, &need) in needed.iter().enumerate().take(len) {
        if !need {
            nocache_files.push(None);
            retained.push(None);
            continue;
        }
        #[cfg(unix)]
        if let Some(file) = shard_paths
            .get(idx)
            .and_then(|p| open_nocache_readonly(p).ok())
        {
            nocache_files.push(Some(file));
            retained.push(None);
            continue;
        }
        nocache_files.push(None);
        retained.push(all_shards.get(idx).cloned());
    }
    (nocache_files, retained)
}

fn slice_shard_bytes<'a>(
    shard: &'a MappedShard,
    meta: &TensorMeta,
) -> Result<&'a [u8], Qwen4WeightError> {
    let start = usize::try_from(meta.file_offset).map_err(|_| Qwen4WeightError::InvalidFile {
        path: meta.name.clone(),
        reason: "file_offset overflows usize".to_owned(),
    })?;
    let end = start
        .checked_add(meta.byte_len)
        .ok_or_else(|| Qwen4WeightError::InvalidFile {
            path: meta.name.clone(),
            reason: "tensor byte span overflow".to_owned(),
        })?;
    let bytes = shard.as_slice();
    if end > bytes.len() {
        return Err(Qwen4WeightError::InvalidFile {
            path: meta.name.clone(),
            reason: format!(
                "tensor byte range {start}..{end} exceeds shard len {}",
                bytes.len()
            ),
        });
    }
    Ok(&bytes[start..end])
}

fn slice_tensor<'a>(
    shards: &'a [Arc<MappedShard>],
    meta: &TensorMeta,
) -> Result<&'a [u8], Qwen4WeightError> {
    let shard = shards
        .get(meta.shard_index)
        .ok_or_else(|| Qwen4WeightError::InvalidFile {
            path: meta.name.clone(),
            reason: format!("shard_index {} out of bounds", meta.shard_index),
        })?;
    slice_shard_bytes(shard, meta)
}

fn slice_tensor_opt<'a>(
    shards: &'a [Option<Arc<MappedShard>>],
    meta: &TensorMeta,
) -> Result<&'a [u8], Qwen4WeightError> {
    let shard = shards
        .get(meta.shard_index)
        .and_then(|s| s.as_deref())
        .ok_or_else(|| Qwen4WeightError::InvalidFile {
            path: meta.name.clone(),
            reason: format!(
                "shard_index {} not retained for PLE table",
                meta.shard_index
            ),
        })?;
    slice_shard_bytes(shard, meta)
}

fn sum_segment_bytes(segments: &[PleTableSegment]) -> u64 {
    segments
        .iter()
        .map(|seg| {
            let mut b = seg.weight.byte_len as u64;
            if let Some(s) = &seg.scales {
                b = b.saturating_add(s.byte_len as u64);
            }
            if let Some(bi) = &seg.biases {
                b = b.saturating_add(bi.byte_len as u64);
            }
            b
        })
        .sum()
}

fn is_pad_tensor_name(name: &str) -> bool {
    name.starts_with(PAD_PREFIX)
}

fn is_ple_ngram_tensor_name(name: &str) -> bool {
    name.contains(".ple.ple_embedding.ngram_embedding.")
}

fn is_routed_expert_tensor_name(name: &str) -> bool {
    name.contains(".mlp.switch_mlp.") || name.contains(".mlp.experts.")
}

fn slot_precision_for_format(
    format: LinearFormat,
    hidden_size: usize,
    intermediate_size: usize,
    module_key: &str,
) -> Result<MoeSlotPrecision, Qwen4WeightError> {
    match format {
        LinearFormat::Bf16 => MoeSlotPrecision::from_bf16_geometry(hidden_size, intermediate_size)
            .map_err(|err| Qwen4WeightError::UnsupportedQuant {
                name: module_key.to_owned(),
                reason: format!("invalid BF16 MoE slot geometry: {err}"),
            }),
        LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } => {
            if !matches!(group_size, QUANT_GROUP_64 | QUANT_GROUP_128) {
                return Err(Qwen4WeightError::UnsupportedQuant {
                    name: module_key.to_owned(),
                    reason: format!(
                        "streamed MoE experts support group_size 64 or 128, got {group_size}"
                    ),
                });
            }
            if !matches!(scale_dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
                return Err(Qwen4WeightError::DtypeMismatch {
                    name: module_key.to_owned(),
                    expected: "BF16, F16, or F32".to_owned(),
                    actual: scale_dtype,
                });
            }
            MoeSlotPrecision::from_affine_geometry(bits.bits(), hidden_size, intermediate_size)
                .map_err(|err| Qwen4WeightError::UnsupportedQuant {
                    name: module_key.to_owned(),
                    reason: format!("invalid affine MoE slot geometry: {err}"),
                })
        }
    }
}

fn validate_shard_read_span(
    shard_lens: &[u64],
    canonical_paths: &[PathBuf],
    key: &str,
    shard_index: usize,
    file_offset: u64,
    byte_len: usize,
) -> Result<ShardReadSpan, Qwen4WeightError> {
    let Some(&shard_len) = shard_lens.get(shard_index) else {
        return Err(Qwen4WeightError::InvalidFile {
            path: key.to_owned(),
            reason: format!(
                "tensor '{key}' shard_index {shard_index} out of bounds for {} shards",
                shard_lens.len()
            ),
        });
    };
    let path_str = canonical_paths.get(shard_index).map_or_else(
        || format!("shard_{shard_index}"),
        |p| p.display().to_string(),
    );
    if byte_len == 0 {
        return Err(Qwen4WeightError::InvalidFile {
            path: path_str,
            reason: format!("expert span '{key}' has zero byte_len"),
        });
    }
    let byte_len_u64 = u64::try_from(byte_len).map_err(|_| Qwen4WeightError::InvalidFile {
        path: path_str.clone(),
        reason: format!("expert span '{key}' byte_len {byte_len} overflows u64"),
    })?;
    let end =
        file_offset
            .checked_add(byte_len_u64)
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: path_str.clone(),
                reason: format!("expert span '{key}' offset overflow ({file_offset} + {byte_len})"),
            })?;
    if end > shard_len {
        return Err(Qwen4WeightError::InvalidFile {
            path: path_str,
            reason: format!(
                "expert span '{key}' [{file_offset}..{end}) exceeds canonical shard length {shard_len}"
            ),
        });
    }
    Ok(ShardReadSpan {
        shard_index,
        file_offset,
        byte_len,
        dst_offset: 0,
    })
}

fn stacked_expert_projection_span(
    spec: &StackedLinearSpec,
    expert_idx: usize,
    row_offset: usize,
    rows: usize,
    shard_lens: &[u64],
    canonical_paths: &[PathBuf],
) -> Result<ExpertProjectionSpans, Qwen4WeightError> {
    let total_rows_per_expert = spec.out_features;
    let row_end = row_offset
        .checked_add(rows)
        .ok_or_else(|| Qwen4WeightError::InvalidFile {
            path: spec.module_key.clone(),
            reason: "expert row slice overflow".to_owned(),
        })?;
    if expert_idx >= spec.num_experts || row_end > total_rows_per_expert {
        return Err(Qwen4WeightError::ShapeMismatch {
            name: spec.module_key.clone(),
            expected: format!(
                "expert < {}, rows <= {total_rows_per_expert}",
                spec.num_experts
            ),
            actual: vec![expert_idx, row_offset, rows],
        });
    }
    let row_start_global = expert_idx
        .checked_mul(total_rows_per_expert)
        .and_then(|base| base.checked_add(row_offset))
        .ok_or_else(|| Qwen4WeightError::InvalidFile {
            path: spec.module_key.clone(),
            reason: "stacked expert row offset overflow".to_owned(),
        })?;

    match spec.format {
        LinearFormat::Bf16 => {
            let row_bytes = spec
                .in_features
                .checked_mul(Dtype::Bf16.width())
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "BF16 row bytes overflow".to_owned(),
                })?;
            let byte_len =
                rows.checked_mul(row_bytes)
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: spec.module_key.clone(),
                        reason: "BF16 expert byte_len overflow".to_owned(),
                    })?;
            let rel_off =
                u64::try_from(row_start_global.checked_mul(row_bytes).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: spec.module_key.clone(),
                        reason: "BF16 expert byte offset overflow".to_owned(),
                    }
                })?)
                .map_err(|_| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "BF16 expert byte offset overflows u64".to_owned(),
                })?;
            let file_offset = spec
                .weight
                .file_offset
                .checked_add(rel_off)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "BF16 expert file_offset overflow".to_owned(),
                })?;
            let weight = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &spec.weight.name,
                spec.weight.shard_index,
                file_offset,
                byte_len,
            )?;
            Ok(ExpertProjectionSpans::Bf16 { weight })
        }
        LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } => {
            let s_meta = spec
                .scales
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.scales", spec.module_key),
                })?;
            let b_meta = spec
                .biases
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.biases", spec.module_key),
                })?;
            let w_row_bytes = bits
                .packed_words(spec.in_features)
                .checked_mul(4)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "affine packed row bytes overflow".to_owned(),
                })?;
            let w_byte_len =
                rows.checked_mul(w_row_bytes)
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: spec.module_key.clone(),
                        reason: "affine packed byte_len overflow".to_owned(),
                    })?;
            let w_rel_off =
                u64::try_from(row_start_global.checked_mul(w_row_bytes).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: spec.module_key.clone(),
                        reason: "affine packed offset overflow".to_owned(),
                    }
                })?)
                .map_err(|_| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "affine packed offset overflows u64".to_owned(),
                })?;
            let w_file_off = spec
                .weight
                .file_offset
                .checked_add(w_rel_off)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "affine packed file_offset overflow".to_owned(),
                })?;
            let packed = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &spec.weight.name,
                spec.weight.shard_index,
                w_file_off,
                w_byte_len,
            )?;

            let groups = spec.in_features / group_size;
            let sb_row_bytes = groups.checked_mul(scale_dtype.width()).ok_or_else(|| {
                Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "affine scale/bias row bytes overflow".to_owned(),
                }
            })?;
            let sb_byte_len =
                rows.checked_mul(sb_row_bytes)
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: spec.module_key.clone(),
                        reason: "affine scale/bias byte_len overflow".to_owned(),
                    })?;
            let sb_rel_off =
                u64::try_from(row_start_global.checked_mul(sb_row_bytes).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: spec.module_key.clone(),
                        reason: "affine scale/bias offset overflow".to_owned(),
                    }
                })?)
                .map_err(|_| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "affine scale/bias offset overflows u64".to_owned(),
                })?;
            let s_file_off = s_meta.file_offset.checked_add(sb_rel_off).ok_or_else(|| {
                Qwen4WeightError::InvalidFile {
                    path: s_meta.name.clone(),
                    reason: "affine scales file_offset overflow".to_owned(),
                }
            })?;
            let b_file_off = b_meta.file_offset.checked_add(sb_rel_off).ok_or_else(|| {
                Qwen4WeightError::InvalidFile {
                    path: b_meta.name.clone(),
                    reason: "affine biases file_offset overflow".to_owned(),
                }
            })?;
            let scales = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &s_meta.name,
                s_meta.shard_index,
                s_file_off,
                sb_byte_len,
            )?;
            let biases = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &b_meta.name,
                b_meta.shard_index,
                b_file_off,
                sb_byte_len,
            )?;

            Ok(ExpertProjectionSpans::Affine {
                bits,
                group_size,
                scale_dtype,
                out_features: rows,
                in_features: spec.in_features,
                packed,
                scales,
                biases,
            })
        }
    }
}

fn per_expert_projection_span(
    spec: &LinearTensorSpec,
    shard_lens: &[u64],
    canonical_paths: &[PathBuf],
) -> Result<ExpertProjectionSpans, Qwen4WeightError> {
    match spec.format {
        LinearFormat::Bf16 => {
            let expected_bytes = spec
                .out_features
                .checked_mul(spec.in_features)
                .and_then(|n| n.checked_mul(Dtype::Bf16.width()))
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "per-expert BF16 byte_len overflow".to_owned(),
                })?;
            if spec.weight.byte_len != expected_bytes {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: spec.weight.name.clone(),
                    expected: format!("{expected_bytes} bytes"),
                    actual: vec![spec.weight.byte_len],
                });
            }
            let weight = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &spec.weight.name,
                spec.weight.shard_index,
                spec.weight.file_offset,
                expected_bytes,
            )?;
            Ok(ExpertProjectionSpans::Bf16 { weight })
        }
        LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } => {
            let s_meta = spec
                .scales
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.scales", spec.module_key),
                })?;
            let b_meta = spec
                .biases
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::MissingTensor {
                    name: format!("{}.biases", spec.module_key),
                })?;
            let expected_w_bytes = spec
                .out_features
                .checked_mul(bits.packed_words(spec.in_features))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "per-expert affine packed byte_len overflow".to_owned(),
                })?;
            let expected_sb_bytes = spec
                .out_features
                .checked_mul(spec.in_features / group_size)
                .and_then(|n| n.checked_mul(scale_dtype.width()))
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: spec.module_key.clone(),
                    reason: "per-expert affine metadata byte_len overflow".to_owned(),
                })?;
            if spec.weight.byte_len != expected_w_bytes
                || s_meta.byte_len != expected_sb_bytes
                || b_meta.byte_len != expected_sb_bytes
            {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: spec.module_key.clone(),
                    expected: format!(
                        "weight={expected_w_bytes}B scales={expected_sb_bytes}B biases={expected_sb_bytes}B"
                    ),
                    actual: vec![spec.weight.byte_len, s_meta.byte_len, b_meta.byte_len],
                });
            }
            let packed = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &spec.weight.name,
                spec.weight.shard_index,
                spec.weight.file_offset,
                expected_w_bytes,
            )?;
            let scales = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &s_meta.name,
                s_meta.shard_index,
                s_meta.file_offset,
                expected_sb_bytes,
            )?;
            let biases = validate_shard_read_span(
                shard_lens,
                canonical_paths,
                &b_meta.name,
                b_meta.shard_index,
                b_meta.file_offset,
                expected_sb_bytes,
            )?;
            Ok(ExpertProjectionSpans::Affine {
                bits,
                group_size,
                scale_dtype,
                out_features: spec.out_features,
                in_features: spec.in_features,
                packed,
                scales,
                biases,
            })
        }
    }
}

fn build_layer_expert_disk_index(
    layer_idx: usize,
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
    layout: &MoeExpertLayout,
    shard_lens: &[u64],
    canonical_paths: &[PathBuf],
) -> Result<LayerExpertDiskIndex, Qwen4WeightError> {
    let mut experts = Vec::with_capacity(num_experts);
    let precision = match layout {
        MoeExpertLayout::SwitchMlp { gate, up, down } => {
            let p_gate = slot_precision_for_format(
                gate.format,
                hidden_size,
                intermediate_size,
                &gate.module_key,
            )?;
            let p_up = slot_precision_for_format(
                up.format,
                hidden_size,
                intermediate_size,
                &up.module_key,
            )?;
            let p_down = slot_precision_for_format(
                down.format,
                hidden_size,
                intermediate_size,
                &down.module_key,
            )?;
            if p_gate != p_up || p_gate != p_down {
                return Err(Qwen4WeightError::UnsupportedQuant {
                    name: format!("layers.{layer_idx}.mlp.switch_mlp"),
                    reason: format!(
                        "routed expert projections must share normalized slot precision (gate={p_gate:?}, up={p_up:?}, down={p_down:?})"
                    ),
                });
            }
            for e in 0..num_experts {
                let g = stacked_expert_projection_span(
                    gate,
                    e,
                    0,
                    intermediate_size,
                    shard_lens,
                    canonical_paths,
                )?;
                let u = stacked_expert_projection_span(
                    up,
                    e,
                    0,
                    intermediate_size,
                    shard_lens,
                    canonical_paths,
                )?;
                let d = stacked_expert_projection_span(
                    down,
                    e,
                    0,
                    hidden_size,
                    shard_lens,
                    canonical_paths,
                )?;
                experts.push(ExpertDiskSpans {
                    gate: g,
                    up: u,
                    down: d,
                });
            }
            p_gate
        }
        MoeExpertLayout::FusedGateUp { gate_up, down } => {
            if gate_up.out_features != 2 * intermediate_size {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: gate_up.module_key.clone(),
                    expected: format!("[{num_experts}, {}, {hidden_size}]", 2 * intermediate_size),
                    actual: vec![
                        gate_up.num_experts,
                        gate_up.out_features,
                        gate_up.in_features,
                    ],
                });
            }
            let p_gu = slot_precision_for_format(
                gate_up.format,
                hidden_size,
                intermediate_size,
                &gate_up.module_key,
            )?;
            let p_down = slot_precision_for_format(
                down.format,
                hidden_size,
                intermediate_size,
                &down.module_key,
            )?;
            if p_gu != p_down {
                return Err(Qwen4WeightError::UnsupportedQuant {
                    name: format!("layers.{layer_idx}.mlp.experts"),
                    reason: format!(
                        "fused gate_up and down_proj must share normalized slot precision (gate_up={p_gu:?}, down={p_down:?})"
                    ),
                });
            }
            for e in 0..num_experts {
                let g = stacked_expert_projection_span(
                    gate_up,
                    e,
                    0,
                    intermediate_size,
                    shard_lens,
                    canonical_paths,
                )?;
                let u = stacked_expert_projection_span(
                    gate_up,
                    e,
                    intermediate_size,
                    intermediate_size,
                    shard_lens,
                    canonical_paths,
                )?;
                let d = stacked_expert_projection_span(
                    down,
                    e,
                    0,
                    hidden_size,
                    shard_lens,
                    canonical_paths,
                )?;
                experts.push(ExpertDiskSpans {
                    gate: g,
                    up: u,
                    down: d,
                });
            }
            p_gu
        }
        MoeExpertLayout::PerExpert { gate, up, down } => {
            if gate.len() != num_experts || up.len() != num_experts || down.len() != num_experts {
                return Err(Qwen4WeightError::ShapeMismatch {
                    name: format!("layers.{layer_idx}.mlp.experts"),
                    expected: format!("{num_experts} experts each for gate/up/down"),
                    actual: vec![gate.len(), up.len(), down.len()],
                });
            }
            let mut layer_prec: Option<MoeSlotPrecision> = None;
            for e in 0..num_experts {
                let pg = slot_precision_for_format(
                    gate[e].format,
                    hidden_size,
                    intermediate_size,
                    &gate[e].module_key,
                )?;
                let pu = slot_precision_for_format(
                    up[e].format,
                    hidden_size,
                    intermediate_size,
                    &up[e].module_key,
                )?;
                let pd = slot_precision_for_format(
                    down[e].format,
                    hidden_size,
                    intermediate_size,
                    &down[e].module_key,
                )?;
                if pg != pu || pg != pd {
                    return Err(Qwen4WeightError::UnsupportedQuant {
                        name: format!("layers.{layer_idx}.mlp.experts.{e}"),
                        reason: format!(
                            "per-expert projections must share normalized slot precision (gate={pg:?}, up={pu:?}, down={pd:?})"
                        ),
                    });
                }
                if let Some(expected) = layer_prec {
                    if pg != expected {
                        return Err(Qwen4WeightError::UnsupportedQuant {
                            name: format!("layers.{layer_idx}.mlp.experts.{e}"),
                            reason: format!(
                                "expert {e} precision ({pg:?}) differs from layer precision ({expected:?})"
                            ),
                        });
                    }
                } else {
                    layer_prec = Some(pg);
                }
                let g = per_expert_projection_span(&gate[e], shard_lens, canonical_paths)?;
                let u = per_expert_projection_span(&up[e], shard_lens, canonical_paths)?;
                let d = per_expert_projection_span(&down[e], shard_lens, canonical_paths)?;
                experts.push(ExpertDiskSpans {
                    gate: g,
                    up: u,
                    down: d,
                });
            }
            layer_prec.ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: format!("layers.{layer_idx}.mlp.experts"),
                reason: "num_experts must be non-zero".to_owned(),
            })?
        }
    };

    let bytes_per_expert =
        precision
            .bytes_per_expert()
            .map_err(|err| Qwen4WeightError::UnsupportedQuant {
                name: format!("layers.{layer_idx}.mlp"),
                reason: format!("invalid MoE slot precision bytes_per_expert: {err}"),
            })?;
    let mut on_disk_total_bytes = 0usize;
    let mut needs_cpu_metadata_norm = false;
    for exp in &experts {
        on_disk_total_bytes = on_disk_total_bytes
            .checked_add(exp.on_disk_bytes())
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: format!("layers.{layer_idx}.mlp"),
                reason: "layer on_disk_total_bytes overflow".to_owned(),
            })?;
        needs_cpu_metadata_norm |= exp.needs_cpu_metadata_norm();
    }

    Ok(LayerExpertDiskIndex {
        layer_idx,
        num_experts,
        hidden_size,
        intermediate_size,
        precision,
        bytes_per_expert,
        on_disk_total_bytes,
        needs_cpu_metadata_norm,
        experts,
    })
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

const VISION_TENSOR_PREFIXES: &[&str] = &[
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
];

fn detect_vision_prefix(tensors: &BTreeMap<String, TensorMeta>) -> Option<String> {
    for prefix in VISION_TENSOR_PREFIXES {
        if tensors.keys().any(|k| k.starts_with(prefix)) {
            return Some((*prefix).to_owned());
        }
    }
    None
}

fn detect_norm_weight_centering(tensors: &BTreeMap<String, TensorMeta>) -> NormWeightCentering {
    let is_zero_centered = tensors.keys().any(|k| {
        k.starts_with("model.language_model.")
            || (k.starts_with("language_model.") && k.contains(".ngram_embedding.shards."))
    });
    if is_zero_centered {
        NormWeightCentering::ZeroCentered
    } else {
        NormWeightCentering::OneCentered
    }
}

fn discover_shards(dir: &Path) -> Result<Vec<String>, Qwen4WeightError> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path).map_err(|source| Qwen4WeightError::Io {
            path: index_path.display().to_string(),
            source,
        })?;
        let index: SafetensorsIndex =
            serde_json::from_str(&raw).map_err(|err| Qwen4WeightError::Parse {
                path: index_path.display().to_string(),
                reason: err.to_string(),
            })?;
        let mut unique = BTreeSet::new();
        for shard in index.weight_map.values() {
            validate_relative_shard_name(shard, &index_path)?;
            unique.insert(shard.clone());
        }
        if unique.is_empty() {
            return Err(Qwen4WeightError::InvalidFile {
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
    Err(Qwen4WeightError::InvalidFile {
        path: dir.display().to_string(),
        reason: "expected model.safetensors.index.json or model.safetensors".to_owned(),
    })
}

fn validate_relative_shard_name(name: &str, index_path: &Path) -> Result<(), Qwen4WeightError> {
    let p = Path::new(name);
    if name.is_empty() || p.is_absolute() {
        return Err(Qwen4WeightError::InvalidFile {
            path: index_path.display().to_string(),
            reason: format!("invalid shard path '{name}'"),
        });
    }
    for comp in p.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(Qwen4WeightError::InvalidFile {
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
) -> Result<(Vec<u8>, Vec<TensorMeta>), Qwen4WeightError> {
    let path_str = path.display().to_string();
    let mut file = File::open(path).map_err(|source| Qwen4WeightError::Io {
        path: path_str.clone(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| Qwen4WeightError::Io {
            path: path_str.clone(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(Qwen4WeightError::InvalidFile {
            path: path_str,
            reason: "file shorter than 8-byte safetensors header length".to_owned(),
        });
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| Qwen4WeightError::Io {
            path: path_str.clone(),
            source,
        })?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len =
        usize::try_from(header_len_u64).map_err(|_| Qwen4WeightError::InvalidFile {
            path: path_str.clone(),
            reason: "header length overflows usize".to_owned(),
        })?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES || 8u64 + header_len_u64 > file_len {
        return Err(Qwen4WeightError::InvalidFile {
            path: path_str,
            reason: format!(
                "invalid safetensors header length {header_len_u64} (file_len={file_len})"
            ),
        });
    }
    let mut header_bytes = vec![0u8; header_len];
    file.seek(SeekFrom::Start(8))
        .map_err(|source| Qwen4WeightError::Io {
            path: path_str.clone(),
            source,
        })?;
    file.read_exact(&mut header_bytes)
        .map_err(|source| Qwen4WeightError::Io {
            path: path_str.clone(),
            source,
        })?;

    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|err| Qwen4WeightError::Parse {
            path: path_str.clone(),
            reason: err.to_string(),
        })?;
    let data_base = 8u64 + header_len_u64;
    let payload_len = file_len - data_base;
    let mut entries = Vec::with_capacity(raw_map.len());
    for (name, val) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let raw: RawHeaderEntry =
            serde_json::from_value(val).map_err(|err| Qwen4WeightError::Parse {
                path: path_str.clone(),
                reason: format!("tensor '{name}': {err}"),
            })?;
        let dtype = Dtype::parse(&raw.dtype).ok_or_else(|| Qwen4WeightError::Parse {
            path: path_str.clone(),
            reason: format!("tensor '{name}' has unsupported dtype '{}'", raw.dtype),
        })?;
        let [start, end] = raw.data_offsets;
        if end < start || end > payload_len {
            return Err(Qwen4WeightError::InvalidFile {
                path: path_str.clone(),
                reason: format!(
                    "tensor '{name}' offsets [{start}, {end}] out of payload range 0..={payload_len}"
                ),
            });
        }
        let byte_len = usize::try_from(end - start).map_err(|_| Qwen4WeightError::InvalidFile {
            path: path_str.clone(),
            reason: format!("tensor '{name}' byte_len overflows usize"),
        })?;
        let elements =
            Dtype::checked_elements(&raw.shape).ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: path_str.clone(),
                reason: format!("tensor '{name}' shape {:?} overflows usize", raw.shape),
            })?;
        let expected_bytes =
            elements
                .checked_mul(dtype.width())
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: path_str.clone(),
                    reason: format!("tensor '{name}' byte count overflows usize"),
                })?;
        if byte_len != expected_bytes {
            return Err(Qwen4WeightError::InvalidFile {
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
    Ok((header_bytes, entries))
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

// ---------------------------------------------------------------------------
// Zero-copy GGUF v3 weight loader for `qwen4exp` (`Qwen3.8-Flash-Next`)
// ---------------------------------------------------------------------------

/// Version tag framing [`Qwen4GgufWeights::weight_identity`].
const GGUF_WEIGHT_IDENTITY_VERSION: &str = "genie.qwen4-gguf-weight-identity/2";

/// Map a block-quantized [`GgmlType`] to Genie's dense/embedding [`GgmlWeightFormat`].
pub const fn ggml_type_to_weight_format(ggml_type: GgmlType) -> Option<GgmlWeightFormat> {
    match ggml_type {
        GgmlType::Q8_0 => Some(GgmlWeightFormat::Q8_0),
        GgmlType::Q5_K => Some(GgmlWeightFormat::Q5K),
        GgmlType::Q6_K => Some(GgmlWeightFormat::Q6K),
        GgmlType::Q4_K => Some(GgmlWeightFormat::Q4K),
        GgmlType::Iq4Xs => Some(GgmlWeightFormat::Iq4Xs),
        GgmlType::Iq4Nl => Some(GgmlWeightFormat::Iq4Nl),
        GgmlType::Iq3S => Some(GgmlWeightFormat::Iq3S),
        GgmlType::Q2_0 => Some(GgmlWeightFormat::Q2_0),
        _ => None,
    }
}

/// Map a block-quantized [`GgmlType`] to Genie's grouped-MoE [`GgmlMoeFormat`].
pub const fn ggml_type_to_moe_format(ggml_type: GgmlType) -> Option<GgmlMoeFormat> {
    match ggml_type {
        GgmlType::Iq1S => Some(GgmlMoeFormat::Iq1S),
        GgmlType::Iq1M => Some(GgmlMoeFormat::Iq1M),
        GgmlType::Iq2Xxs => Some(GgmlMoeFormat::Iq2Xxs),
        GgmlType::Iq2Xs => Some(GgmlMoeFormat::Iq2Xs),
        GgmlType::Iq2S => Some(GgmlMoeFormat::Iq2S),
        GgmlType::Iq3Xxs => Some(GgmlMoeFormat::Iq3Xxs),
        GgmlType::Iq3S => Some(GgmlMoeFormat::Iq3S),
        GgmlType::Iq4Xs => Some(GgmlMoeFormat::Iq4Xs),
        GgmlType::Iq4Nl => Some(GgmlMoeFormat::Iq4Nl),
        GgmlType::Q2_0 => Some(GgmlMoeFormat::Q2_0),
        GgmlType::Mxfp4 => Some(GgmlMoeFormat::Mxfp4),
        _ => None,
    }
}

/// Convert GGUF GDN `ssm_a` (`-exp(A_log) < 0`) into Genie's `a_log` (`ln(-ssm_a)`).
///
/// Validates that every entry is finite and strictly negative (`ssm_a[h] < 0.0`),
/// failing fast with [`Qwen4WeightError::InvalidFile`] on non-negative or non-finite values.
pub fn ssm_a_to_a_log(ssm_a: &[f32], tensor_name: &str) -> Result<Vec<f32>, Qwen4WeightError> {
    let mut a_log = Vec::with_capacity(ssm_a.len());
    for (idx, &v) in ssm_a.iter().enumerate() {
        if !v.is_finite() || v >= 0.0 {
            return Err(Qwen4WeightError::InvalidFile {
                path: tensor_name.to_owned(),
                reason: format!(
                    "GGUF GDN ssm_a[{idx}] = {v} must be finite and strictly negative (-exp(A_log))"
                ),
            });
        }
        let converted = (-v).ln();
        if !converted.is_finite() {
            return Err(Qwen4WeightError::InvalidFile {
                path: tensor_name.to_owned(),
                reason: format!("GGUF GDN ssm_a[{idx}] = {v} produced non-finite a_log"),
            });
        }
        a_log.push(converted);
    }
    Ok(a_log)
}

/// Header-derived summary of every GGML/float format referenced by a `qwen4exp` GGUF
/// checkpoint, used to compile only the required Metal kernels at model open time.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4GgufFormatSummary {
    pub embed_formats: Vec<GgmlWeightFormat>,
    pub linear_formats: Vec<GgmlWeightFormat>,
    pub moe_formats: Vec<GgmlMoeFormat>,
    pub has_f32_linear: bool,
    pub has_bf16_linear: bool,
    pub has_ggml_linear: bool,
    pub has_ple_iq4_nl: bool,
    pub ple_format: Option<GgufPleFormat>,
}

/// Header-level GGUF vocabulary tensor storage dtype (`token_embd.weight` or
/// `output.weight`) resolved from [`Qwen4GgufWeights`] without GPU upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen4GgufVocabDtype {
    /// Block-quantized GGML format (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`).
    Ggml(GgmlWeightFormat),
    /// Unquantized dense `BF16` matrix.
    Bf16,
    /// Lossless `F32` (or `F16` promoted to `F32` at upload) matrix.
    F32,
}

/// Header-level GGUF descriptor for one vocabulary matrix (`embed_tokens` or `lm_head`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4GgufVocabTensorDesc {
    pub tensor_name: String,
    pub shard_index: usize,
    pub shard_path: PathBuf,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub ggml_type: GgmlType,
    pub dtype: Qwen4GgufVocabDtype,
    pub out_features: usize,
    pub in_features: usize,
}

/// Header-level GGUF vocabulary descriptor pairing `token_embd.weight` and
/// `output.weight` (or tied `token_embd.weight` when `output.weight` is absent).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4GgufVocabularyDescriptor {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub tied_embeddings: bool,
    pub embed: Qwen4GgufVocabTensorDesc,
    pub head: Qwen4GgufVocabTensorDesc,
}

/// GPU-bound slice descriptor for one 3D GGML MoE weight (`gate`, `up`, or `down`).
pub struct GgufMoeSliceSpec {
    pub format: GgmlMoeFormat,
    pub shard_index: usize,
    pub byte_offset: u64,
    pub expert_stride_bytes: u64,
    pub row_stride_bytes: usize,
    pub buffer: Buffer,
}

impl fmt::Debug for GgufMoeSliceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufMoeSliceSpec")
            .field("format", &self.format)
            .field("shard_index", &self.shard_index)
            .field("byte_offset", &self.byte_offset)
            .field("expert_stride_bytes", &self.expert_stride_bytes)
            .field("row_stride_bytes", &self.row_stride_bytes)
            .field("buffer_bytes", &self.buffer.len())
            .finish()
    }
}

/// Validated `qwen4exp` GGUF v3 checkpoint handle separating zero-copy backbone
/// shards from external NVMe-only PLE shards (`per_layer_token_embd.weight` in
/// `BF16`, `Q8_0`, or `IQ4_NL`).
pub struct Qwen4GgufWeights {
    source_path: PathBuf,
    shards: GgufShardSet,
    config: Qwen4Config,
    backbone_shard_paths: Vec<PathBuf>,
    ple_tensor: Option<GgufPleTensor>,
    gpu_weight_bytes: u64,
    ple_disk_bytes: u64,
    weight_identity: String,
}

impl fmt::Debug for Qwen4GgufWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4GgufWeights")
            .field("source_path", &self.source_path)
            .field("backbone_shards", &self.backbone_shard_paths.len())
            .field("has_ple_tensor", &self.ple_tensor.is_some())
            .field("gpu_weight_bytes", &self.gpu_weight_bytes)
            .field("ple_disk_bytes", &self.ple_disk_bytes)
            .finish()
    }
}

impl Qwen4GgufWeights {
    /// Discover and open a `qwen4exp` GGUF checkpoint from a directory or Shard 1 path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Qwen4WeightError> {
        Self::open_with_auxiliary(path, &[])
    }

    /// Discover and open a `qwen4exp` GGUF checkpoint with optional explicit
    /// auxiliary shards (such as `--ple <path>`).
    pub fn open_with_auxiliary(
        path: impl AsRef<Path>,
        auxiliary_shards: &[PathBuf],
    ) -> Result<Self, Qwen4WeightError> {
        let source_path = path.as_ref().to_path_buf();
        let discovered = discover_gguf_shards_with_auxiliary(&source_path, auxiliary_shards)?;
        let mut aux_paths = auxiliary_shards.to_vec();
        if let Some(ple) = discovered.ple_shard {
            if !aux_paths.contains(&ple) {
                aux_paths.push(ple);
            }
        }
        let shards = GgufShardSet::open_explicit(&discovered.backbone_shards, &aux_paths)?;
        Self::from_shard_set_with_source(shards, source_path)
    }

    /// Construct [`Qwen4GgufWeights`] from an already-validated [`GgufShardSet`].
    pub fn from_shard_set(shards: GgufShardSet) -> Result<Self, Qwen4WeightError> {
        let source_path = shards.primary().path.clone().unwrap_or_default();
        Self::from_shard_set_with_source(shards, source_path)
    }

    fn from_shard_set_with_source(
        shards: GgufShardSet,
        source_path: PathBuf,
    ) -> Result<Self, Qwen4WeightError> {
        if shards.primary().is_ple_only() {
            return Err(Qwen4WeightError::InvalidFile {
                path: source_path.display().to_string(),
                reason: "primary GGUF shard cannot be a PLE-only shard".to_owned(),
            });
        }
        let config = Qwen4Config::from_gguf_shard_set(&shards)?;
        let num_layers = config.text.num_hidden_layers;

        let mut backbone_shard_paths = Vec::with_capacity(shards.backbone_shards().len());
        let mut gpu_weight_bytes = 0u64;
        for (idx, shard) in shards.backbone_shards().iter().enumerate() {
            if shard.is_ple_only() {
                return Err(Qwen4WeightError::InvalidFile {
                    path: source_path.display().to_string(),
                    reason: format!("GGUF backbone shard {idx} is unexpectedly PLE-only"),
                });
            }
            let p = shard
                .path
                .as_ref()
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: source_path.display().to_string(),
                    reason: format!("GGUF backbone shard {idx} has no backing file path"),
                })?
                .clone();
            for tensor in &shard.tensors {
                if tensor.name != PLE_TENSOR_NAME
                    && !is_trailing_mtp_tensor(&tensor.name, num_layers)
                {
                    gpu_weight_bytes = gpu_weight_bytes.saturating_add(tensor.byte_len);
                }
            }
            backbone_shard_paths.push(p);
        }

        let ple_tensor = if config.text.ple_layer_ids.is_empty() {
            None
        } else {
            let tensor = GgufPleTensor::from_gguf_shard_set(&shards)?;
            for layer_idx in 0..config.text.num_hidden_layers {
                if config.text.is_ple_layer(layer_idx) {
                    let spec = PleHashSpec::from_config(&config.text, layer_idx)?;
                    tensor.validate_against_hash_spec(&spec)?;
                }
            }
            Some(tensor)
        };

        let ple_disk_bytes = ple_tensor
            .as_ref()
            .map_or(0, |t| t.total_rows.saturating_mul(t.row_bytes as u64));

        let mut identity_hasher = Sha256::new();
        identity_hasher.update(GGUF_WEIGHT_IDENTITY_VERSION.as_bytes());
        for shard in shards.shards() {
            let file_name = shard
                .path
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("memory.gguf");
            identity_hasher.update((file_name.len() as u64).to_le_bytes());
            identity_hasher.update(file_name.as_bytes());
            identity_hasher.update(shard.file_len.to_le_bytes());
            identity_hasher.update((shard.tensor_count() as u64).to_le_bytes());
        }
        let mut sorted_names: Vec<&str> =
            shards.tensor_names().iter().map(String::as_str).collect();
        sorted_names.sort_unstable();
        for name in sorted_names {
            if let Some(st) = shards.tensor(name) {
                identity_hasher.update((name.len() as u64).to_le_bytes());
                identity_hasher.update(name.as_bytes());
                identity_hasher.update((st.shard_index as u64).to_le_bytes());
                identity_hasher.update(st.info.ggml_type.as_u32().to_le_bytes());
                identity_hasher.update(st.info.data_offset.to_le_bytes());
                identity_hasher.update(st.info.byte_len.to_le_bytes());
                for &d in &st.info.dims {
                    identity_hasher.update(d.to_le_bytes());
                }
            }
        }
        // Explicitly domain-separate PLE format and source identity (split vs auxiliary)
        // so Cold Tier prefix-cache namespaces never collide across `BF16`, `Q8_0`,
        // and `IQ4_NL` PLE shards.
        identity_hasher.update(b"ple-source:");
        if let Some(ple) = &ple_tensor {
            identity_hasher.update([1u8]);
            let fmt_tag = ple.format.as_str().as_bytes();
            identity_hasher.update((fmt_tag.len() as u64).to_le_bytes());
            identity_hasher.update(fmt_tag);
            identity_hasher.update(ple.format.ggml_type().as_u32().to_le_bytes());
            identity_hasher.update((ple.head_dim as u64).to_le_bytes());
            identity_hasher.update((ple.row_bytes as u64).to_le_bytes());
            identity_hasher.update(ple.total_rows.to_le_bytes());
            identity_hasher.update(ple.file_offset.to_le_bytes());
            let is_aux = shards
                .tensor(PLE_TENSOR_NAME)
                .map_or(0u8, |st| u8::from(st.is_auxiliary));
            identity_hasher.update([is_aux]);
            let ple_file_name = ple
                .path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("ple.gguf");
            identity_hasher.update((ple_file_name.len() as u64).to_le_bytes());
            identity_hasher.update(ple_file_name.as_bytes());
        } else {
            identity_hasher.update([0u8]);
        }
        let weight_identity = hex_lower(&identity_hasher.finalize());

        Ok(Self {
            source_path,
            shards,
            config,
            backbone_shard_paths,
            ple_tensor,
            gpu_weight_bytes,
            ple_disk_bytes,
            weight_identity,
        })
    }

    /// Original path passed to [`Self::open`] or primary shard path.
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Underlying validated [`GgufShardSet`].
    pub fn shards(&self) -> &GgufShardSet {
        &self.shards
    }

    /// Parsed [`Qwen4Config`].
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Paths to backbone GGUF shards only (strictly excludes external PLE Shard 2).
    pub fn backbone_shard_paths(&self) -> &[PathBuf] {
        &self.backbone_shard_paths
    }

    /// Validated external NVMe PLE tensor descriptor (`per_layer_token_embd.weight`
    /// in `BF16`, `Q8_0`, or `IQ4_NL`), when PLE is enabled in config.
    pub fn ple_tensor(&self) -> Option<&GgufPleTensor> {
        self.ple_tensor.as_ref()
    }

    /// Active external GGUF PLE format (`Bf16`, `Q8_0`, or `Iq4Nl`), if PLE is enabled.
    pub fn ple_format(&self) -> Option<GgufPleFormat> {
        self.ple_tensor.as_ref().map(|t| t.format)
    }

    /// Resolve header-level GGML/float vocabulary descriptors for `token_embd.weight`
    /// and `output.weight` (falling back to tied `token_embd.weight` when `output.weight`
    /// is absent), ready for cross-format speculative drafters (`DFlash2`) and planners.
    pub fn vocabulary_descriptor(&self) -> Result<Qwen4GgufVocabularyDescriptor, Qwen4WeightError> {
        let vocab_size = self.config.text.vocab_size;
        let hidden_size = self.config.text.hidden_size;
        let embed = self.resolve_vocab_tensor_desc("token_embd.weight", vocab_size, hidden_size)?;
        let has_explicit_output = self
            .shards
            .tensor("output.weight")
            .is_some_and(|st| !st.is_auxiliary && st.shard_index < self.backbone_shard_paths.len());
        let (head, tied_embeddings) = if has_explicit_output {
            (
                self.resolve_vocab_tensor_desc("output.weight", vocab_size, hidden_size)?,
                false,
            )
        } else {
            (embed.clone(), true)
        };
        Ok(Qwen4GgufVocabularyDescriptor {
            vocab_size,
            hidden_size,
            tied_embeddings,
            embed,
            head,
        })
    }

    fn resolve_vocab_tensor_desc(
        &self,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Qwen4GgufVocabTensorDesc, Qwen4WeightError> {
        let st = self.require_backbone_tensor(name)?;
        let expected_dims = [in_features as u64, out_features as u64];
        if st.info.dims.as_slice() != expected_dims {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: name.to_owned(),
                expected: format!("{expected_dims:?}"),
                actual: st.info.dims.iter().map(|&d| d as usize).collect(),
            });
        }
        let dtype = if let Some(fmt) = ggml_type_to_weight_format(st.info.ggml_type) {
            Qwen4GgufVocabDtype::Ggml(fmt)
        } else if st.info.ggml_type == GgmlType::Bf16 {
            Qwen4GgufVocabDtype::Bf16
        } else if matches!(st.info.ggml_type, GgmlType::F32 | GgmlType::F16) {
            Qwen4GgufVocabDtype::F32
        } else {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: name.to_owned(),
                reason: format!(
                    "unsupported GGUF vocabulary tensor type {} (expected GGML linear format, BF16, F16, or F32)",
                    st.info.ggml_type
                ),
            });
        };
        let shard_path = self
            .backbone_shard_paths
            .get(st.shard_index)
            .cloned()
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: self.source_path.display().to_string(),
                reason: format!(
                    "vocabulary tensor '{name}' references invalid shard_index {}",
                    st.shard_index
                ),
            })?;
        Ok(Qwen4GgufVocabTensorDesc {
            tensor_name: name.to_owned(),
            shard_index: st.shard_index,
            shard_path,
            byte_offset: st.info.data_offset,
            byte_len: st.info.byte_len,
            ggml_type: st.info.ggml_type,
            dtype,
            out_features,
            in_features,
        })
    }

    /// GGUF `qwen4exp` checkpoints always pre-fold `1 + w` into every norm weight.
    pub const fn norm_weight_centering(&self) -> NormWeightCentering {
        NormWeightCentering::OneCentered
    }

    /// Backbone tensor byte footprint (strictly excludes external PLE Shard 2).
    pub const fn gpu_weight_bytes(&self) -> u64 {
        self.gpu_weight_bytes
    }

    /// External NVMe PLE shard byte footprint (`0` when PLE is absent).
    pub const fn ple_disk_bytes(&self) -> u64 {
        self.ple_disk_bytes
    }

    /// Deterministic SHA-256 identity derived from GGUF shard headers (0 payload reads).
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    /// Inspect GGUF header metadata (0 payload bytes read) to collect every GGML
    /// dense, embedding, and MoE kernel format required by this checkpoint.
    pub fn collect_ggml_formats(&self) -> Result<Qwen4GgufFormatSummary, Qwen4WeightError> {
        let ple_format = self.ple_format();
        let mut out = Qwen4GgufFormatSummary {
            has_ple_iq4_nl: ple_format == Some(GgufPleFormat::Iq4Nl),
            ple_format,
            ..Qwen4GgufFormatSummary::default()
        };
        let push_weight = |vec: &mut Vec<GgmlWeightFormat>, fmt: GgmlWeightFormat| {
            if !vec.contains(&fmt) {
                vec.push(fmt);
            }
        };
        let push_moe = |vec: &mut Vec<GgmlMoeFormat>, fmt: GgmlMoeFormat| {
            if !vec.contains(&fmt) {
                vec.push(fmt);
            }
        };

        let num_layers = self.config.text.num_hidden_layers;
        let has_explicit_output = self.shards.tensor("output.weight").is_some();

        for name in self.shards.tensor_names() {
            if name == PLE_TENSOR_NAME {
                continue;
            }
            let Some(st) = self.shards.tensor(name) else {
                continue;
            };
            if st.is_auxiliary {
                continue;
            }
            // Skip MTP layers beyond the trunk (`blk.{l}.*` where `l >= num_hidden_layers`).
            if is_trailing_mtp_tensor(name, num_layers) {
                continue;
            }

            if name == "token_embd.weight" {
                if let Some(fmt) = ggml_type_to_weight_format(st.info.ggml_type) {
                    push_weight(&mut out.embed_formats, fmt);
                    if !has_explicit_output {
                        push_weight(&mut out.linear_formats, fmt);
                        out.has_ggml_linear = true;
                    }
                } else if matches!(st.info.ggml_type, GgmlType::F32 | GgmlType::F16)
                    && !has_explicit_output
                {
                    out.has_f32_linear = true;
                } else if st.info.ggml_type == GgmlType::Bf16 && !has_explicit_output {
                    out.has_bf16_linear = true;
                }
                continue;
            }

            if name.ends_with(".ffn_gate_exps.weight")
                || name.ends_with(".ffn_up_exps.weight")
                || name.ends_with(".ffn_gate_up_exps.weight")
                || name.ends_with(".ffn_down_exps.weight")
            {
                let fmt = ggml_type_to_moe_format(st.info.ggml_type).ok_or_else(|| {
                    Qwen4WeightError::UnsupportedQuant {
                        name: name.clone(),
                        reason: format!(
                            "unsupported GGML MoE tensor type {} (expected IQ1/IQ2/IQ3/IQ4/Q2_0/MXFP4)",
                            st.info.ggml_type
                        ),
                    }
                })?;
                push_moe(&mut out.moe_formats, fmt);
                continue;
            }

            // Skip 1D vectors and conv1d weights (loaded as F32/BF16 buffers, not 2D linears).
            if name.ends_with("_norm.weight")
                || name.ends_with(".q_norm.weight")
                || name.ends_with(".k_norm.weight")
                || name.ends_with(".ple_norm_key.weight")
                || name.ends_with(".ple_norm_query.weight")
                || name.ends_with(".ple_norm_conv.weight")
                || name.ends_with(".ple_conv1d.weight")
                || name.ends_with(".ssm_conv1d.weight")
                || name.ends_with(".ssm_dt.bias")
                || name.ends_with(".ssm_a")
                || name.ends_with(".ssm_norm.weight")
            {
                continue;
            }

            if let Some(fmt) = ggml_type_to_weight_format(st.info.ggml_type) {
                push_weight(&mut out.linear_formats, fmt);
                if name == "output.weight" {
                    // `Qwen4Model::encode_lm_head_gather` dispatches `encode_ggml_embed_gather`
                    // directly on `lm_head` (`output.weight`), which may use a different GGML
                    // format from `token_embd.weight`.
                    push_weight(&mut out.embed_formats, fmt);
                }
                out.has_ggml_linear = true;
            } else if matches!(st.info.ggml_type, GgmlType::F32 | GgmlType::F16) {
                out.has_f32_linear = true;
            } else if st.info.ggml_type == GgmlType::Bf16 {
                out.has_bf16_linear = true;
            }
        }

        Ok(out)
    }

    /// Build a validated per-layer, per-expert on-disk byte-span index for
    /// [`MoeSlotPrecision::RawSplit`] GGML MoE streaming (0 payload bytes read).
    pub fn build_expert_disk_index(&self) -> Result<Vec<LayerExpertDiskIndex>, Qwen4WeightError> {
        let mut shard_lens = Vec::with_capacity(self.backbone_shard_paths.len());
        for path in &self.backbone_shard_paths {
            let len = fs::metadata(path)
                .map_err(|source| Qwen4WeightError::Io {
                    path: path.display().to_string(),
                    source,
                })?
                .len();
            shard_lens.push(len);
        }

        let text = &self.config.text;
        let num_layers = text.num_hidden_layers;
        let num_experts = text.num_experts;
        let h = text.hidden_size;
        let moe_inter = text.moe_intermediate_size;
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            let (
                gate_fmt,
                gate_shard,
                gate_base,
                gate_exp_stride,
                gate_row_stride,
                up_fmt,
                up_shard,
                up_base,
                up_exp_stride,
                up_row_stride,
            ) = self.resolve_gguf_gate_up_layout(layer_idx, num_experts, h, moe_inter)?;

            if gate_fmt != up_fmt {
                return Err(Qwen4WeightError::UnsupportedQuant {
                    name: format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                    reason: format!(
                        "GGML MoE gate ({gate_fmt:?}) and up ({up_fmt:?}) must share format"
                    ),
                });
            }

            let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
            let (down_fmt, down_shard, down_base, down_row_stride, down_raw_exp_bytes) =
                self.resolve_gguf_3d_moe_tensor(&down_name, num_experts, h, moe_inter)?;

            let gate_raw_exp_bytes = moe_inter.checked_mul(gate_row_stride).ok_or_else(|| {
                Qwen4WeightError::InvalidFile {
                    path: format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                    reason: "gate raw expert byte length overflow".to_owned(),
                }
            })?;
            let up_raw_exp_bytes = moe_inter.checked_mul(up_row_stride).ok_or_else(|| {
                Qwen4WeightError::InvalidFile {
                    path: format!("blk.{layer_idx}.ffn_up_exps.weight"),
                    reason: "up raw expert byte length overflow".to_owned(),
                }
            })?;

            let gate_slot_stride = gate_raw_exp_bytes.next_multiple_of(16);
            let up_slot_stride = up_raw_exp_bytes.next_multiple_of(16);
            let down_slot_stride = down_raw_exp_bytes.next_multiple_of(16);
            let precision = MoeSlotPrecision::RawSplit {
                gate_stride: gate_slot_stride,
                up_stride: up_slot_stride,
                down_stride: down_slot_stride,
            };
            let bytes_per_expert =
                precision
                    .bytes_per_expert()
                    .map_err(|err| Qwen4WeightError::UnsupportedQuant {
                        name: format!("blk.{layer_idx}.ffn_exps"),
                        reason: err.to_string(),
                    })?;

            let mut experts = Vec::with_capacity(num_experts);
            let mut on_disk_total_bytes = 0usize;
            for eid in 0..num_experts {
                let g_off = gate_base
                    .checked_add((eid as u64).saturating_mul(gate_exp_stride))
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                        reason: "gate expert file offset overflow".to_owned(),
                    })?;
                let u_off = up_base
                    .checked_add((eid as u64).saturating_mul(up_exp_stride))
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: format!("blk.{layer_idx}.ffn_up_exps.weight"),
                        reason: "up expert file offset overflow".to_owned(),
                    })?;
                let d_off = down_base
                    .checked_add((eid as u64).saturating_mul(down_raw_exp_bytes as u64))
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: down_name.clone(),
                        reason: "down expert file offset overflow".to_owned(),
                    })?;

                validate_gguf_span_bounds(
                    gate_shard,
                    g_off,
                    gate_raw_exp_bytes,
                    &shard_lens,
                    &format!("blk.{layer_idx}.ffn_gate_exps[{eid}]"),
                )?;
                validate_gguf_span_bounds(
                    up_shard,
                    u_off,
                    up_raw_exp_bytes,
                    &shard_lens,
                    &format!("blk.{layer_idx}.ffn_up_exps[{eid}]"),
                )?;
                validate_gguf_span_bounds(
                    down_shard,
                    d_off,
                    down_raw_exp_bytes,
                    &shard_lens,
                    &format!("blk.{layer_idx}.ffn_down_exps[{eid}]"),
                )?;

                let spans = ExpertDiskSpans {
                    gate: ExpertProjectionSpans::Ggml {
                        format: gate_fmt,
                        span: ShardReadSpan {
                            shard_index: gate_shard,
                            file_offset: g_off,
                            dst_offset: 0,
                            byte_len: gate_raw_exp_bytes,
                        },
                        slot_stride_bytes: gate_slot_stride,
                        row_stride_bytes: gate_row_stride,
                    },
                    up: ExpertProjectionSpans::Ggml {
                        format: up_fmt,
                        span: ShardReadSpan {
                            shard_index: up_shard,
                            file_offset: u_off,
                            dst_offset: 0,
                            byte_len: up_raw_exp_bytes,
                        },
                        slot_stride_bytes: up_slot_stride,
                        row_stride_bytes: up_row_stride,
                    },
                    down: ExpertProjectionSpans::Ggml {
                        format: down_fmt,
                        span: ShardReadSpan {
                            shard_index: down_shard,
                            file_offset: d_off,
                            dst_offset: 0,
                            byte_len: down_raw_exp_bytes,
                        },
                        slot_stride_bytes: down_slot_stride,
                        row_stride_bytes: down_row_stride,
                    },
                };
                on_disk_total_bytes = on_disk_total_bytes.saturating_add(spans.on_disk_bytes());
                experts.push(spans);
            }

            layers.push(LayerExpertDiskIndex {
                layer_idx,
                num_experts,
                hidden_size: h,
                intermediate_size: moe_inter,
                precision,
                bytes_per_expert,
                on_disk_total_bytes,
                needs_cpu_metadata_norm: false,
                experts,
            });
        }

        Ok(layers)
    }

    /// Total non-expert backbone weight bytes computed from a prebuilt disk index.
    pub fn non_expert_weight_bytes_from_index(&self, layers: &[LayerExpertDiskIndex]) -> usize {
        let raw_routed_bytes: usize = layers
            .iter()
            .map(|l| l.on_disk_total_bytes)
            .fold(0usize, usize::saturating_add);
        let gpu_weight_usize = usize::try_from(self.gpu_weight_bytes).unwrap_or(usize::MAX);
        gpu_weight_usize.saturating_sub(raw_routed_bytes)
    }

    /// Return `true` when every backbone GGUF shard is non-empty and its
    /// page-rounded length fits within `device.max_buffer_length()`, so
    /// zero-copy `MAP_PRIVATE` shard binding will not fail on hardware
    /// buffer-length limits.
    pub fn can_map_backbone_zero_copy(&self, device: &Device) -> bool {
        let max_buf_len = device.max_buffer_length();
        let page = crate::mmap::os_page_size().max(1);
        self.backbone_shard_paths.iter().all(|p| {
            std::fs::metadata(p).is_ok_and(|m| {
                let len = usize::try_from(m.len()).unwrap_or(usize::MAX);
                len > 0
                    && len <= usize::MAX - (page - 1)
                    && len.div_ceil(page) * page <= max_buf_len
            })
        })
    }

    /// Create an upload context bound to `device`.
    ///
    /// - When `streamed_moe == false`: maps every backbone shard once via
    ///   `16 KiB`-aligned `MAP_PRIVATE` zero-copy `mmap` (`Device::buffer_zero_copy_readonly`),
    ///   strictly excluding PLE Shard 2 (`per_layer_token_embd.weight`).
    /// - When `streamed_moe == true`: opens backbone shards with `F_NOCACHE` +
    ///   `F_RDAHEAD = 0` and reads only dense non-expert tensors via positional `pread`
    ///   into compact GPU buffers (0 routed-expert pages faulted into UMA).
    pub fn upload_context<'a>(
        &'a self,
        device: &'a Device,
        streamed_moe: bool,
    ) -> Result<Qwen4GgufUploadContext<'a>, Qwen4WeightError> {
        if streamed_moe {
            let mut nocache_files = Vec::with_capacity(self.backbone_shard_paths.len());
            for path in &self.backbone_shard_paths {
                let file = open_nocache_readonly(path).map_err(|source| Qwen4WeightError::Io {
                    path: path.display().to_string(),
                    source,
                })?;
                nocache_files.push(file);
            }
            return Ok(Qwen4GgufUploadContext {
                device,
                weights: self,
                mode: GgufUploadMode::StreamedPread { nocache_files },
            });
        }

        let max_buf_len = device.max_buffer_length();
        let mut mapped_shards = Vec::with_capacity(self.backbone_shard_paths.len());
        let mut shard_buffers = Vec::with_capacity(self.backbone_shard_paths.len());
        for path in &self.backbone_shard_paths {
            let mapped =
                Arc::new(
                    MappedShard::open(path).map_err(|source| Qwen4WeightError::Io {
                        path: path.display().to_string(),
                        source,
                    })?,
                );
            let aligned_len = mapped.aligned_mapping_len();
            if aligned_len == 0 {
                return Err(Qwen4WeightError::InvalidFile {
                    path: path.display().to_string(),
                    reason: "GGUF backbone shard is empty".to_owned(),
                });
            }
            if aligned_len > max_buf_len {
                return Err(Qwen4WeightError::InvalidFile {
                    path: path.display().to_string(),
                    reason: format!(
                        "page-aligned GGUF shard length {aligned_len} exceeds MTLDevice.maxBufferLength ({max_buf_len})"
                    ),
                });
            }
            let mapping = mapped.mapping_clone();
            let ptr = NonNull::new(mapping.as_ptr() as *mut c_void).ok_or_else(|| {
                Qwen4WeightError::InvalidFile {
                    path: path.display().to_string(),
                    reason: "mmap returned null base pointer".to_owned(),
                }
            })?;
            let holder = Mutex::new(Some(mapping));
            let buf = device.buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                if let Ok(mut guard) = holder.lock() {
                    *guard = None;
                }
            })?;
            mapped_shards.push(mapped);
            shard_buffers.push(buf);
        }

        Ok(Qwen4GgufUploadContext {
            device,
            weights: self,
            mode: GgufUploadMode::ResidentZeroCopy {
                mapped_shards,
                shard_buffers,
            },
        })
    }

    pub(crate) fn require_backbone_tensor(
        &self,
        name: &str,
    ) -> Result<&GgufShardTensor, Qwen4WeightError> {
        let st = self
            .shards
            .tensor(name)
            .ok_or_else(|| Qwen4WeightError::MissingTensor {
                name: name.to_owned(),
            })?;
        if st.is_auxiliary || st.shard_index >= self.backbone_shard_paths.len() {
            return Err(Qwen4WeightError::InvalidFile {
                path: self.source_path.display().to_string(),
                reason: format!(
                    "backbone tensor '{name}' unexpectedly resides in auxiliary/PLE shard {}",
                    st.shard_index
                ),
            });
        }
        Ok(st)
    }

    fn resolve_gguf_3d_moe_tensor(
        &self,
        name: &str,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<(GgmlMoeFormat, usize, u64, usize, usize), Qwen4WeightError> {
        let st = self.require_backbone_tensor(name)?;
        let expected_dims = [in_features as u64, out_features as u64, num_experts as u64];
        if st.info.dims.as_slice() != expected_dims {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: name.to_owned(),
                expected: format!("{expected_dims:?}"),
                actual: st.info.dims.iter().map(|&d| d as usize).collect(),
            });
        }
        let format = ggml_type_to_moe_format(st.info.ggml_type).ok_or_else(|| {
            Qwen4WeightError::UnsupportedQuant {
                name: name.to_owned(),
                reason: format!("unsupported GGML MoE tensor type {}", st.info.ggml_type),
            }
        })?;
        let row_stride = format.row_stride_bytes(in_features)?;
        let raw_expert_bytes =
            out_features
                .checked_mul(row_stride)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: name.to_owned(),
                    reason: "GGML MoE expert byte length overflow".to_owned(),
                })?;
        let expected_total = (num_experts as u64)
            .checked_mul(raw_expert_bytes as u64)
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: name.to_owned(),
                reason: "GGML MoE tensor byte length overflow".to_owned(),
            })?;
        if st.info.byte_len < expected_total {
            return Err(Qwen4WeightError::InvalidFile {
                path: name.to_owned(),
                reason: format!(
                    "GGML MoE tensor byte_len {} < expected {expected_total}",
                    st.info.byte_len
                ),
            });
        }
        Ok((
            format,
            st.shard_index,
            st.info.data_offset,
            row_stride,
            raw_expert_bytes,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn resolve_gguf_gate_up_layout(
        &self,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
    ) -> Result<
        (
            GgmlMoeFormat,
            usize,
            u64,
            u64,
            usize,
            GgmlMoeFormat,
            usize,
            u64,
            u64,
            usize,
        ),
        Qwen4WeightError,
    > {
        let merged_name = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
        if self.shards.tensor(&merged_name).is_some() {
            let (fmt, shard_idx, base_off, row_stride, merged_exp_bytes) = self
                .resolve_gguf_3d_moe_tensor(
                    &merged_name,
                    num_experts,
                    2 * moe_inter,
                    hidden_size,
                )?;
            let half_bytes = (moe_inter as u64)
                .checked_mul(row_stride as u64)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: merged_name.clone(),
                    reason: "merged gate_up half byte offset overflow".to_owned(),
                })?;
            let up_base =
                base_off
                    .checked_add(half_bytes)
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: merged_name,
                        reason: "merged gate_up up offset overflow".to_owned(),
                    })?;
            return Ok((
                fmt,
                shard_idx,
                base_off,
                merged_exp_bytes as u64,
                row_stride,
                fmt,
                shard_idx,
                up_base,
                merged_exp_bytes as u64,
                row_stride,
            ));
        }

        let gate_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
        let up_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
        let (g_fmt, g_shard, g_base, g_row, g_exp) =
            self.resolve_gguf_3d_moe_tensor(&gate_name, num_experts, moe_inter, hidden_size)?;
        let (u_fmt, u_shard, u_base, u_row, u_exp) =
            self.resolve_gguf_3d_moe_tensor(&up_name, num_experts, moe_inter, hidden_size)?;
        Ok((
            g_fmt,
            g_shard,
            g_base,
            g_exp as u64,
            g_row,
            u_fmt,
            u_shard,
            u_base,
            u_exp as u64,
            u_row,
        ))
    }
}

fn is_trailing_mtp_tensor(name: &str, num_layers: usize) -> bool {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(idx_str, _)| idx_str.parse::<usize>().ok())
        .is_some_and(|layer_idx| layer_idx >= num_layers)
}

fn validate_gguf_span_bounds(
    shard_index: usize,
    file_offset: u64,
    byte_len: usize,
    shard_lens: &[u64],
    label: &str,
) -> Result<(), Qwen4WeightError> {
    let shard_len = *shard_lens
        .get(shard_index)
        .ok_or_else(|| Qwen4WeightError::InvalidFile {
            path: label.to_owned(),
            reason: format!("shard_index {shard_index} out of bounds"),
        })?;
    let end =
        file_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| Qwen4WeightError::InvalidFile {
                path: label.to_owned(),
                reason: "span end offset overflow".to_owned(),
            })?;
    if end > shard_len {
        return Err(Qwen4WeightError::InvalidFile {
            path: label.to_owned(),
            reason: format!("span end {end} exceeds shard length {shard_len}"),
        });
    }
    Ok(())
}

fn pread_exact_at_file(file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)
    }
    #[cfg(not(unix))]
    {
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(dst)
    }
}

enum GgufUploadMode {
    ResidentZeroCopy {
        mapped_shards: Vec<Arc<MappedShard>>,
        shard_buffers: Vec<Buffer>,
    },
    StreamedPread {
        nocache_files: Vec<File>,
    },
}

/// GPU upload context for [`Qwen4GgufWeights`], supporting both whole-shard
/// zero-copy `MAP_PRIVATE` binding (full-resident) and `F_NOCACHE` dense-trunk
/// `pread` loading (streamed MoE).
pub struct Qwen4GgufUploadContext<'a> {
    device: &'a Device,
    weights: &'a Qwen4GgufWeights,
    mode: GgufUploadMode,
}

impl<'a> Qwen4GgufUploadContext<'a> {
    /// Whole-shard zero-copy `MTLBuffer`s for non-PLE backbone shards when running
    /// full-resident (empty in streamed mode; strictly excludes PLE-only Shard 2).
    pub fn shard_buffers(&self) -> Vec<Buffer> {
        match &self.mode {
            GgufUploadMode::ResidentZeroCopy { shard_buffers, .. } => shard_buffers.clone(),
            GgufUploadMode::StreamedPread { .. } => Vec::new(),
        }
    }

    fn resident_shard_buffer(
        &self,
        shard_index: usize,
        label: &str,
    ) -> Result<&Buffer, Qwen4WeightError> {
        match &self.mode {
            GgufUploadMode::ResidentZeroCopy { shard_buffers, .. } => shard_buffers
                .get(shard_index)
                .ok_or_else(|| Qwen4WeightError::InvalidFile {
                    path: label.to_owned(),
                    reason: format!("backbone shard_index {shard_index} is not GPU-mapped"),
                }),
            GgufUploadMode::StreamedPread { .. } => Err(Qwen4WeightError::InvalidFile {
                path: label.to_owned(),
                reason: "resident_shard_buffer called in streamed mode".to_owned(),
            }),
        }
    }

    /// Borrow whether tensor `name` exists on a non-PLE backbone shard.
    pub fn has_tensor(&self, name: &str) -> bool {
        self.weights.shards.tensor(name).is_some_and(|st| {
            !st.is_auxiliary && st.shard_index < self.weights.backbone_shard_paths.len()
        })
    }

    fn read_raw_bytes(
        &self,
        shard_index: usize,
        file_offset: u64,
        byte_len: usize,
        label: &str,
    ) -> Result<Vec<u8>, Qwen4WeightError> {
        let mut out = vec![0u8; byte_len];
        match &self.mode {
            GgufUploadMode::ResidentZeroCopy { mapped_shards, .. } => {
                let mapped = mapped_shards.get(shard_index).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: label.to_owned(),
                        reason: format!("backbone shard_index {shard_index} is not mapped"),
                    }
                })?;
                let start =
                    usize::try_from(file_offset).map_err(|_| Qwen4WeightError::InvalidFile {
                        path: label.to_owned(),
                        reason: "file offset exceeds usize".to_owned(),
                    })?;
                let end =
                    start
                        .checked_add(byte_len)
                        .ok_or_else(|| Qwen4WeightError::InvalidFile {
                            path: label.to_owned(),
                            reason: "slice end overflow".to_owned(),
                        })?;
                let slice = mapped.as_slice();
                if end > slice.len() {
                    return Err(Qwen4WeightError::InvalidFile {
                        path: label.to_owned(),
                        reason: format!(
                            "slice {start}..{end} exceeds shard length {}",
                            slice.len()
                        ),
                    });
                }
                out.copy_from_slice(&slice[start..end]);
            }
            GgufUploadMode::StreamedPread { nocache_files } => {
                let file = nocache_files.get(shard_index).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: label.to_owned(),
                        reason: format!("backbone shard_index {shard_index} is not open"),
                    }
                })?;
                pread_exact_at_file(file, file_offset, &mut out).map_err(|source| {
                    Qwen4WeightError::Io {
                        path: label.to_owned(),
                        source,
                    }
                })?;
            }
        }
        Ok(out)
    }

    /// Read a floating-point (`F32`, `F16`, or `BF16`) backbone tensor into FP32,
    /// validating that its GGML axis dimensions match one of `allowed_dims`.
    pub fn read_tensor_f32_dims(
        &self,
        name: &str,
        allowed_dims: &[&[u64]],
    ) -> Result<Vec<f32>, Qwen4WeightError> {
        let st = self.weights.require_backbone_tensor(name)?;
        let actual_dims = st.info.dims.as_slice();
        if !allowed_dims.contains(&actual_dims) {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: name.to_owned(),
                expected: format!("{allowed_dims:?}"),
                actual: actual_dims.iter().map(|&d| d as usize).collect(),
            });
        }
        let expected_elems = usize::try_from(st.info.element_count()?).map_err(|_| {
            Qwen4WeightError::InvalidFile {
                path: name.to_owned(),
                reason: "element count exceeds usize".to_owned(),
            }
        })?;
        let byte_len =
            usize::try_from(st.info.byte_len).map_err(|_| Qwen4WeightError::InvalidFile {
                path: name.to_owned(),
                reason: "tensor byte_len exceeds usize".to_owned(),
            })?;
        let raw = self.read_raw_bytes(st.shard_index, st.info.data_offset, byte_len, name)?;
        decode_gguf_float_bytes_to_f32(&raw, st.info.ggml_type, expected_elems, name)
    }

    /// Read a 1D floating-point (`F32`, `F16`, or `BF16`) backbone tensor
    /// (`dims == [expected_elems]`) into FP32.
    pub fn read_tensor_f32(
        &self,
        name: &str,
        expected_elems: usize,
    ) -> Result<Vec<f32>, Qwen4WeightError> {
        self.read_tensor_f32_dims(name, &[&[expected_elems as u64]])
    }

    /// Upload a 2D (or `[in_features]` 1D when `out_features == 1`) GGUF linear
    /// projection into [`GpuLinearWeight`]:
    /// - All 8 `GgmlWeightFormat`s -> [`GpuLinearWeight::Ggml`] (zero-copy whole-shard in
    ///   resident mode, compact `F_NOCACHE` `pread` buffer in streamed mode).
    /// - `F32` -> lossless [`GpuLinearWeight::F32`].
    /// - `F16` -> lossless `F16 -> F32` promotion into [`GpuLinearWeight::F32`].
    /// - `BF16` -> [`GpuLinearWeight::Bf16`].
    pub fn upload_linear(
        &self,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<GpuLinearWeight, Qwen4WeightError> {
        let mut parts = self.upload_linear_row_splits(name, &[out_features], in_features)?;
        Ok(parts.remove(0))
    }

    /// Upload a merged 2D GGUF linear tensor `[sum(row_splits), in_features]` split
    /// into contiguous row ranges with zero-copy offset arithmetic in resident mode.
    pub fn upload_linear_row_splits(
        &self,
        name: &str,
        row_splits: &[usize],
        in_features: usize,
    ) -> Result<Vec<GpuLinearWeight>, Qwen4WeightError> {
        let st = self.weights.require_backbone_tensor(name)?;
        let total_out: usize = row_splits.iter().copied().sum();
        let dims = st.info.dims.as_slice();
        let dims_ok = dims == [in_features as u64, total_out as u64]
            || (total_out == 1 && dims == [in_features as u64]);
        if !dims_ok {
            return Err(Qwen4WeightError::ShapeMismatch {
                name: name.to_owned(),
                expected: format!("[{in_features}, {total_out}]"),
                actual: dims.iter().map(|&d| d as usize).collect(),
            });
        }

        let mut results = Vec::with_capacity(row_splits.len());
        if let Some(format) = ggml_type_to_weight_format(st.info.ggml_type) {
            let row_bytes = format.row_bytes(in_features)?;
            let mut row_cursor = 0usize;
            for &rows in row_splits {
                let chunk_offset = st
                    .info
                    .data_offset
                    .checked_add((row_cursor as u64).saturating_mul(row_bytes as u64))
                    .ok_or_else(|| Qwen4WeightError::InvalidFile {
                        path: name.to_owned(),
                        reason: "GGML row split offset overflow".to_owned(),
                    })?;
                let chunk_bytes =
                    rows.checked_mul(row_bytes)
                        .ok_or_else(|| Qwen4WeightError::InvalidFile {
                            path: name.to_owned(),
                            reason: "GGML row split byte length overflow".to_owned(),
                        })?;
                let (weight, byte_offset) = match &self.mode {
                    GgufUploadMode::ResidentZeroCopy { .. } => (
                        self.resident_shard_buffer(st.shard_index, name)?.clone(),
                        chunk_offset,
                    ),
                    GgufUploadMode::StreamedPread { .. } => {
                        let raw =
                            self.read_raw_bytes(st.shard_index, chunk_offset, chunk_bytes, name)?;
                        (self.device.buffer_from_bytes(&raw)?, 0u64)
                    }
                };
                results.push(GpuLinearWeight::Ggml {
                    format,
                    shard_index: st.shard_index,
                    byte_offset,
                    weight,
                    out_features: rows,
                    in_features,
                });
                row_cursor += rows;
            }
            return Ok(results);
        }

        match st.info.ggml_type {
            GgmlType::F32 | GgmlType::Bf16 => {
                let is_f32 = st.info.ggml_type == GgmlType::F32;
                let elem_bytes = if is_f32 {
                    size_of::<f32>()
                } else {
                    size_of::<u16>()
                };
                let label = st.info.ggml_type;
                let row_bytes = in_features.checked_mul(elem_bytes).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: name.to_owned(),
                        reason: format!("{label} row byte length overflow"),
                    }
                })?;
                let mut row_cursor = 0usize;
                for &rows in row_splits {
                    let chunk_offset = st
                        .info
                        .data_offset
                        .checked_add((row_cursor as u64).saturating_mul(row_bytes as u64))
                        .ok_or_else(|| Qwen4WeightError::InvalidFile {
                            path: name.to_owned(),
                            reason: format!("{label} row split offset overflow"),
                        })?;
                    let chunk_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                        Qwen4WeightError::InvalidFile {
                            path: name.to_owned(),
                            reason: format!("{label} row split byte length overflow"),
                        }
                    })?;
                    let weight =
                        self.upload_dense_slice(st.shard_index, chunk_offset, chunk_bytes, name)?;
                    results.push(if is_f32 {
                        GpuLinearWeight::F32 {
                            out_features: rows,
                            in_features,
                            weight,
                        }
                    } else {
                        GpuLinearWeight::Bf16 {
                            out_features: rows,
                            in_features,
                            weight,
                        }
                    });
                    row_cursor += rows;
                }
                Ok(results)
            }
            GgmlType::F16 => {
                // Promote F16 2D linear weights (routers, HC, indexer, GDN gates) losslessly
                // to FP32 so zero mantissa precision is lost compared to BF16 truncation.
                let row_bytes = in_features.checked_mul(size_of::<u16>()).ok_or_else(|| {
                    Qwen4WeightError::InvalidFile {
                        path: name.to_owned(),
                        reason: "F16 row byte length overflow".to_owned(),
                    }
                })?;
                let mut row_cursor = 0usize;
                for &rows in row_splits {
                    let chunk_offset = st
                        .info
                        .data_offset
                        .checked_add((row_cursor as u64).saturating_mul(row_bytes as u64))
                        .ok_or_else(|| Qwen4WeightError::InvalidFile {
                            path: name.to_owned(),
                            reason: "F16 row split offset overflow".to_owned(),
                        })?;
                    let chunk_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                        Qwen4WeightError::InvalidFile {
                            path: name.to_owned(),
                            reason: "F16 row split byte length overflow".to_owned(),
                        }
                    })?;
                    let raw =
                        self.read_raw_bytes(st.shard_index, chunk_offset, chunk_bytes, name)?;
                    let elems = rows * in_features;
                    let f32_vals =
                        decode_gguf_float_bytes_to_f32(&raw, GgmlType::F16, elems, name)?;
                    let mut f32_bytes = Vec::with_capacity(elems * size_of::<f32>());
                    for v in f32_vals {
                        f32_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    let weight = self.device.buffer_from_bytes(&f32_bytes)?;
                    results.push(GpuLinearWeight::F32 {
                        out_features: rows,
                        in_features,
                        weight,
                    });
                    row_cursor += rows;
                }
                Ok(results)
            }
            other => Err(Qwen4WeightError::UnsupportedQuant {
                name: name.to_owned(),
                reason: format!("unsupported GGUF linear weight type {other}"),
            }),
        }
    }

    /// Bind full-resident 3D routed MoE expert slices (`gate`, `up`, `down`) for
    /// layer `layer_idx` directly against the zero-copy whole-shard buffers.
    pub fn bind_routed_experts_resident(
        &self,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
    ) -> Result<(GgufMoeSliceSpec, GgufMoeSliceSpec, GgufMoeSliceSpec), Qwen4WeightError> {
        let GgufUploadMode::ResidentZeroCopy { .. } = &self.mode else {
            return Err(Qwen4WeightError::InvalidFile {
                path: format!("blk.{layer_idx}.ffn_exps"),
                reason: "bind_routed_experts_resident requires full-resident upload context"
                    .to_owned(),
            });
        };
        let (
            g_fmt,
            g_shard,
            g_base,
            g_exp_stride,
            g_row_stride,
            u_fmt,
            u_shard,
            u_base,
            u_exp_stride,
            u_row_stride,
        ) = self.weights.resolve_gguf_gate_up_layout(
            layer_idx,
            num_experts,
            hidden_size,
            moe_inter,
        )?;
        if g_fmt != u_fmt {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                reason: format!("GGML MoE gate ({g_fmt:?}) and up ({u_fmt:?}) must share format"),
            });
        }
        let down_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
        let (d_fmt, d_shard, d_base, d_row_stride, d_exp_bytes) = self
            .weights
            .resolve_gguf_3d_moe_tensor(&down_name, num_experts, hidden_size, moe_inter)?;

        Ok((
            GgufMoeSliceSpec {
                format: g_fmt,
                shard_index: g_shard,
                byte_offset: g_base,
                expert_stride_bytes: g_exp_stride,
                row_stride_bytes: g_row_stride,
                buffer: self
                    .resident_shard_buffer(g_shard, &format!("blk.{layer_idx}.ffn_gate_exps"))?
                    .clone(),
            },
            GgufMoeSliceSpec {
                format: u_fmt,
                shard_index: u_shard,
                byte_offset: u_base,
                expert_stride_bytes: u_exp_stride,
                row_stride_bytes: u_row_stride,
                buffer: self
                    .resident_shard_buffer(u_shard, &format!("blk.{layer_idx}.ffn_up_exps"))?
                    .clone(),
            },
            GgufMoeSliceSpec {
                format: d_fmt,
                shard_index: d_shard,
                byte_offset: d_base,
                expert_stride_bytes: d_exp_bytes as u64,
                row_stride_bytes: d_row_stride,
                buffer: self.resident_shard_buffer(d_shard, &down_name)?.clone(),
            },
        ))
    }

    fn upload_dense_slice(
        &self,
        shard_index: usize,
        file_offset: u64,
        byte_len: usize,
        label: &str,
    ) -> Result<Buffer, Qwen4WeightError> {
        if let GgufUploadMode::ResidentZeroCopy { .. } = &self.mode {
            if file_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64) {
                if let Ok(offset_usize) = usize::try_from(file_offset) {
                    if let Ok(buf) = self.resident_shard_buffer(shard_index, label) {
                        if let Ok(view) = self.device.buffer_view(buf, offset_usize, byte_len) {
                            return Ok(view);
                        }
                    }
                }
            }
        }
        let raw = self.read_raw_bytes(shard_index, file_offset, byte_len, label)?;
        Ok(self.device.buffer_from_bytes(&raw)?)
    }
}

fn decode_gguf_float_bytes_to_f32(
    raw: &[u8],
    ggml_type: GgmlType,
    expected_elems: usize,
    name: &str,
) -> Result<Vec<f32>, Qwen4WeightError> {
    let mut out = Vec::with_capacity(expected_elems);
    match ggml_type {
        GgmlType::F32 => {
            let need = expected_elems * size_of::<f32>();
            if raw.len() != need {
                return Err(Qwen4WeightError::InvalidFile {
                    path: name.to_owned(),
                    reason: format!("expected {need} F32 bytes, got {}", raw.len()),
                });
            }
            for &chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
        }
        GgmlType::F16 => {
            let need = expected_elems * size_of::<u16>();
            if raw.len() != need {
                return Err(Qwen4WeightError::InvalidFile {
                    path: name.to_owned(),
                    reason: format!("expected {need} F16 bytes, got {}", raw.len()),
                });
            }
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        GgmlType::Bf16 => {
            let need = expected_elems * size_of::<u16>();
            if raw.len() != need {
                return Err(Qwen4WeightError::InvalidFile {
                    path: name.to_owned(),
                    reason: format!("expected {need} BF16 bytes, got {}", raw.len()),
                });
            }
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        other => {
            return Err(Qwen4WeightError::UnsupportedQuant {
                name: name.to_owned(),
                reason: format!("expected floating-point GGUF tensor (F32/F16/BF16), got {other}"),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn fresh_temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "genie_qwen4_weights_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct RawTensor {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn raw_tensor(
        name: impl Into<String>,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> RawTensor {
        RawTensor {
            name: name.into(),
            dtype,
            shape,
            bytes,
        }
    }

    fn write_safetensors_file(path: &Path, tensors: &[RawTensor]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for t in tensors {
            let start = payload.len();
            payload.extend_from_slice(&t.bytes);
            let end = payload.len();
            header.insert(
                t.name.to_owned(),
                serde_json::json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        fs::write(path, file_bytes).expect("write safetensors");
    }

    fn pack_affine_rows(quant_vals: &[u32], rows: usize, cols: usize, bits: QuantBits) -> Vec<u8> {
        let b = bits.bits() as usize;
        let words_per_row = bits.packed_words(cols);
        let mut out = Vec::with_capacity(rows * words_per_row * 4);
        for r in 0..rows {
            let mut words = vec![0u32; words_per_row];
            for c in 0..cols {
                let q = quant_vals[r * cols + c] & ((1u32 << b) - 1);
                let bit_pos = c * b;
                let w_idx = bit_pos >> 5;
                let bit_off = bit_pos & 31;
                words[w_idx] |= q << bit_off;
                if bit_off + b > 32 {
                    words[w_idx + 1] |= q >> (32 - bit_off);
                }
            }
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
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

    fn mini_config_json() -> &'static str {
        r#"{
            "model_type": "qwen4_moe",
            "eos_token_id": [2],
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 32,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "linear_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 64,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "hc_count": 4,
                "hc_lowrank": 64,
                "ple_layer_ids": [2],
                "ple_embed_dim": 128,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "rope_parameters": {
                    "type": "default",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [6, 5, 5]
                }
            }
        }"#
    }

    #[test]
    fn g128_to_g64_expansion_matches_direct_g128_dequantization_across_all_bit_widths() {
        let rows = 3usize;
        let cols = 256usize;
        let groups_128 = cols / QUANT_GROUP_128;

        for bits in [QuantBits::Q4, QuantBits::Q5, QuantBits::Q6, QuantBits::Q8] {
            let max_q = (1u32 << bits.bits()) - 1;
            let q_vals: Vec<u32> = (0..rows * cols)
                .map(|i| ((i as u32).wrapping_mul(37).wrapping_add(11)) % (max_q + 1))
                .collect();
            let packed = pack_affine_rows(&q_vals, rows, cols, bits);
            let scales_f32: Vec<f32> = (0..rows * groups_128)
                .map(|i| 0.025 * ((i % 7) as f32 + 1.0))
                .collect();
            let biases_f32: Vec<f32> = (0..rows * groups_128)
                .map(|i| -0.5 + 0.125 * (i as f32))
                .collect();

            // 1. BF16 source scales/biases -> bit-identical expansion!
            let s_bf16 = bf16_bytes(&scales_f32);
            let b_bf16 = bf16_bytes(&biases_f32);
            let s_g64 = expand_g128_metadata_to_g64_bf16(&s_bf16, Dtype::Bf16, rows, groups_128)
                .expect("expand BF16 scales");
            let b_g64 = expand_g128_metadata_to_g64_bf16(&b_bf16, Dtype::Bf16, rows, groups_128)
                .expect("expand BF16 biases");
            assert_eq!(s_g64.len(), rows * (cols / QUANT_GROUP_64) * 2);

            let w_row_bytes = bits.packed_words(cols) * 4;
            for r in 0..rows {
                let mut ref_g128 = vec![0.0f32; cols];
                let mut got_g64 = vec![0.0f32; cols];
                dequantize_affine_row_f32(
                    &packed[r * w_row_bytes..(r + 1) * w_row_bytes],
                    &s_bf16[r * groups_128 * 2..(r + 1) * groups_128 * 2],
                    &b_bf16[r * groups_128 * 2..(r + 1) * groups_128 * 2],
                    bits,
                    QUANT_GROUP_128,
                    Dtype::Bf16,
                    &mut ref_g128,
                )
                .unwrap();
                dequantize_affine_row_f32(
                    &packed[r * w_row_bytes..(r + 1) * w_row_bytes],
                    &s_g64[r * (groups_128 * 2) * 2..(r + 1) * (groups_128 * 2) * 2],
                    &b_g64[r * (groups_128 * 2) * 2..(r + 1) * (groups_128 * 2) * 2],
                    bits,
                    QUANT_GROUP_64,
                    Dtype::Bf16,
                    &mut got_g64,
                )
                .unwrap();
                assert_eq!(
                    got_g64, ref_g128,
                    "bit-exact G128->G64 parity failed for {bits:?}"
                );
            }

            // 2. F32 source scales/biases -> cast to BF16 + 2x expand matches BF16-rounded G128
            let s_f32_raw = f32_bytes(&scales_f32);
            let b_f32_raw = f32_bytes(&biases_f32);
            let s_g64_from_f32 =
                expand_g128_metadata_to_g64_bf16(&s_f32_raw, Dtype::F32, rows, groups_128)
                    .expect("expand F32 scales");
            let b_g64_from_f32 =
                expand_g128_metadata_to_g64_bf16(&b_f32_raw, Dtype::F32, rows, groups_128)
                    .expect("expand F32 biases");
            assert_eq!(s_g64_from_f32, s_g64);
            assert_eq!(b_g64_from_f32, b_g64);
        }
    }

    #[test]
    fn loads_hc_folded_and_separate_moe_fused_and_mmap_ple_tables() {
        let dir = fresh_temp_dir("full");
        fs::write(dir.join("config.json"), mini_config_json()).unwrap();

        let hc_hidden = 256usize; // 4 * 64
        let hc_lowrank = 64usize;
        let hc_count = 4usize;

        // Layer 0 attn_hyper_connection: FOLDED [68, 256] in Q8G128 (F32 scales/biases!)
        let folded_q: Vec<u32> = (0..(hc_lowrank + hc_count) * hc_hidden)
            .map(|i| (i % 251) as u32)
            .collect();
        let folded_w = pack_affine_rows(&folded_q, hc_lowrank + hc_count, hc_hidden, QuantBits::Q8);
        let folded_s = f32_bytes(&vec![0.05f32; (hc_lowrank + hc_count) * 2]);
        let folded_b = f32_bytes(&vec![-0.25f32; (hc_lowrank + hc_count) * 2]);

        // Layer 0 mlp_hyper_connection: SEPARATE [64, 256] + [4, 256] in Q4G64 (BF16)
        let sep_down_q: Vec<u32> = (0..hc_lowrank * hc_hidden)
            .map(|i| (i % 16) as u32)
            .collect();
        let sep_down_w = pack_affine_rows(&sep_down_q, hc_lowrank, hc_hidden, QuantBits::Q4);
        let sep_down_s = bf16_bytes(&vec![0.1f32; hc_lowrank * 4]);
        let sep_down_b = bf16_bytes(&vec![0.0f32; hc_lowrank * 4]);
        let sep_inj_q: Vec<u32> = (0..hc_count * hc_hidden).map(|i| (i % 16) as u32).collect();
        let sep_inj_w = pack_affine_rows(&sep_inj_q, hc_count, hc_hidden, QuantBits::Q4);
        let sep_inj_s = bf16_bytes(&vec![0.1f32; hc_count * 4]);
        let sep_inj_b = bf16_bytes(&vec![0.0f32; hc_count * 4]);

        // Fused gate_up_proj [2, 128, 64] & down_proj [2, 64, 64] in BF16
        let gate_up_vals: Vec<f32> = (0..2 * 128 * 64).map(|i| (i % 19) as f32 * 0.25).collect();
        let down_vals: Vec<f32> = vec![0.5f32; 2 * 64 * 64];

        // Sharded PLE table on layer 1 (2 shards of 5 and 3 rows, row_width=32, Q4G32!)
        let ple_width = 32usize; // ple_embed_dim(128) / ngram_heads(4)
        let ple_q0: Vec<u32> = (0..5 * ple_width)
            .map(|i| ((i * 5 + 3) % 16) as u32)
            .collect();
        let ple_w0 = pack_affine_rows(&ple_q0, 5, ple_width, QuantBits::Q4);
        let ple_s0 = bf16_bytes(&[0.25, 0.5, 0.75, 1.0, 0.125]);
        let ple_b0 = bf16_bytes(&[-1.0, -0.5, 0.0, 0.5, 1.0]);

        let ple_q1: Vec<u32> = (0..3 * ple_width)
            .map(|i| ((i * 7 + 1) % 16) as u32)
            .collect();
        let ple_w1 = pack_affine_rows(&ple_q1, 3, ple_width, QuantBits::Q4);
        let ple_s1 = bf16_bytes(&[0.5, 0.25, 1.0]);
        let ple_b1 = bf16_bytes(&[0.25, -0.25, -0.5]);

        let prefix = "model.language_model.";
        let tensors = vec![
            raw_tensor(
                format!("{prefix}embed_tokens.weight"),
                "BF16",
                vec![32, 64],
                bf16_bytes(&vec![0.1f32; 32 * 64]),
            ),
            raw_tensor(
                format!("{prefix}layers.0.attn_hyper_connection.hc_norm.weight"),
                "BF16",
                vec![hc_hidden],
                bf16_bytes(&vec![0.0f32; hc_hidden]),
            ),
            raw_tensor(
                format!("{prefix}layers.0.attn_hyper_connection.input_mix_weight_up.weight"),
                "BF16",
                vec![hc_hidden, hc_lowrank],
                bf16_bytes(&vec![0.1f32; hc_hidden * hc_lowrank]),
            ),
            raw_tensor(
                format!("{prefix}layers.0.attn_hyper_connection.input_mix_weight_down.weight"),
                "U32",
                vec![hc_lowrank + hc_count, hc_hidden / 4],
                folded_w,
            ),
            raw_tensor(
                format!("{prefix}layers.0.attn_hyper_connection.input_mix_weight_down.scales"),
                "F32",
                vec![hc_lowrank + hc_count, 2],
                folded_s,
            ),
            raw_tensor(
                format!("{prefix}layers.0.attn_hyper_connection.input_mix_weight_down.biases"),
                "F32",
                vec![hc_lowrank + hc_count, 2],
                folded_b,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.hc_norm.weight"),
                "BF16",
                vec![hc_hidden],
                bf16_bytes(&vec![0.0f32; hc_hidden]),
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.input_mix_weight_up.weight"),
                "BF16",
                vec![hc_hidden, hc_lowrank],
                bf16_bytes(&vec![0.1f32; hc_hidden * hc_lowrank]),
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.input_mix_weight_down.weight"),
                "U32",
                vec![hc_lowrank, hc_hidden / 8],
                sep_down_w,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.input_mix_weight_down.scales"),
                "BF16",
                vec![hc_lowrank, 4],
                sep_down_s,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.input_mix_weight_down.biases"),
                "BF16",
                vec![hc_lowrank, 4],
                sep_down_b,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.block_inject_weight.weight"),
                "U32",
                vec![hc_count, hc_hidden / 8],
                sep_inj_w,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.block_inject_weight.scales"),
                "BF16",
                vec![hc_count, 4],
                sep_inj_s,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp_hyper_connection.block_inject_weight.biases"),
                "BF16",
                vec![hc_count, 4],
                sep_inj_b,
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp.experts.gate_up_proj"),
                "BF16",
                vec![2, 128, 64],
                bf16_bytes(&gate_up_vals),
            ),
            raw_tensor(
                format!("{prefix}layers.0.mlp.experts.down_proj"),
                "BF16",
                vec![2, 64, 64],
                bf16_bytes(&down_vals),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"),
                "U32",
                vec![5, ple_width / 8],
                ple_w0.clone(),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales"),
                "BF16",
                vec![5, 1],
                ple_s0.clone(),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases"),
                "BF16",
                vec![5, 1],
                ple_b0.clone(),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight"),
                "U32",
                vec![3, ple_width / 8],
                ple_w1.clone(),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.shards.1.scales"),
                "BF16",
                vec![3, 1],
                ple_s1.clone(),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.shards.1.biases"),
                "BF16",
                vec![3, 1],
                ple_b1.clone(),
            ),
        ];
        write_safetensors_file(&dir.join("model.safetensors"), &tensors);

        let weights = Qwen4Weights::open(&dir).expect("open synthetic Qwen4 checkpoint");
        assert_eq!(weights.text_prefix(), "model.language_model.");

        // Verify PLE bytes are separated from GPU weight bytes!
        let expected_ple_bytes = (ple_w0.len()
            + ple_s0.len()
            + ple_b0.len()
            + ple_w1.len()
            + ple_s1.len()
            + ple_b1.len()) as u64;
        assert_eq!(weights.ple_disk_bytes(), expected_ple_bytes);
        assert!(weights.gpu_weight_bytes() > 0);

        // Verify folded HC with Q8G128 -> Q8G64 expansion
        let attn_hc = weights.resolve_hc_layer(0, HcSlotKind::Attn).unwrap();
        match attn_hc.down_and_inject {
            HcProjectionLayout::Folded { down_and_inject } => {
                assert_eq!(
                    down_and_inject.format,
                    LinearFormat::Affine {
                        bits: QuantBits::Q8,
                        group_size: QUANT_GROUP_128,
                        scale_dtype: Dtype::F32,
                    }
                );
                let loaded = weights.load_linear_g64_bytes(&down_and_inject).unwrap();
                match loaded {
                    LoadedLinearBytes::AffineG64 {
                        bits,
                        scales_bf16,
                        biases_bf16,
                        expanded_from_g128,
                        ..
                    } => {
                        assert_eq!(bits, QuantBits::Q8);
                        assert!(expanded_from_g128);
                        assert_eq!(scales_bf16.len(), (hc_lowrank + hc_count) * 4 * 2);
                        assert_eq!(biases_bf16.len(), (hc_lowrank + hc_count) * 4 * 2);
                    }
                    other => panic!("expected AffineG64, got {other:?}"),
                }
            }
            other => panic!("expected Folded HC, got {other:?}"),
        }

        // Verify separate HC with Q4G64
        let mlp_hc = weights.resolve_hc_layer(0, HcSlotKind::Mlp).unwrap();
        assert!(matches!(
            mlp_hc.down_and_inject,
            HcProjectionLayout::Separate { .. }
        ));

        // Verify fused MoE gate_up split
        let moe = weights.resolve_moe_experts(0).unwrap();
        match moe {
            MoeExpertLayout::FusedGateUp { gate_up, .. } => {
                let (gate_bytes, up_bytes) =
                    weights.split_fused_gate_up_g64_bytes(&gate_up).unwrap();
                match (gate_bytes, up_bytes) {
                    (
                        LoadedLinearBytes::Bf16 { weight: g },
                        LoadedLinearBytes::Bf16 { weight: u },
                    ) => {
                        assert_eq!(g.len(), 2 * 64 * 64 * 2);
                        assert_eq!(u.len(), 2 * 64 * 64 * 2);
                        // Expert 0 gate starts at row 0, up starts at row 64
                        assert_eq!(&g[0..64 * 2], &bf16_bytes(&gate_up_vals[0..64])[..]);
                        assert_eq!(
                            &u[0..64 * 2],
                            &bf16_bytes(&gate_up_vals[64 * 64..65 * 64])[..]
                        );
                    }
                    _ => panic!("expected BF16 split"),
                }
            }
            other => panic!("expected FusedGateUp, got {other:?}"),
        }

        // Verify lazy mmap PLE row lookups across shard boundary (row 2 in shard 0, row 6 in shard 1)
        let ple = weights.open_ple_table(1).expect("open mmap PLE table");
        assert_eq!(ple.layout(), PleMmapLayout::ShardedFlat { shard_count: 2 });
        assert_eq!(ple.row_count(), 8);
        assert_eq!(ple.row_width(), ple_width);
        assert_eq!(ple.disk_bytes(), expected_ple_bytes);

        let mut row2 = vec![0.0f32; ple_width];
        ple.read_row_f32(2, &mut row2).unwrap();
        for c in 0..ple_width {
            let expected = (ple_q0[2 * ple_width + c] as f32) * 0.75 + 0.0;
            assert!((row2[c] - expected).abs() < 1e-6);
        }

        let mut row6 = vec![0.0f32; ple_width];
        ple.read_row_f32(6, &mut row6).unwrap(); // shard 1, local row 1: scale=0.25, bias=-0.25
        for c in 0..ple_width {
            let expected = (ple_q1[ple_width + c] as f32) * 0.25 - 0.25;
            assert!((row6[c] - expected).abs() < 1e-6);
        }

        // Negative controls
        assert!(ple.read_row_f32(8, &mut row6).is_err());
        assert!(weights.open_ple_table(0).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn negative_controls_reject_path_traversal_bad_g32_linear_and_wrong_hc_shape() {
        // 1. Path traversal in model.safetensors.index.json
        let dir = fresh_temp_dir("traversal");
        fs::write(dir.join("config.json"), mini_config_json()).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map": {"model.embed_tokens.weight": "../escape.safetensors"}}"#,
        )
        .unwrap();
        assert!(Qwen4Weights::open(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);

        // 2. G32 rejected for GPU linear projection (only allowed on PLE tables)
        let dir2 = fresh_temp_dir("g32_linear");
        fs::write(dir2.join("config.json"), mini_config_json()).unwrap();
        let w = pack_affine_rows(&vec![1u32; 64 * 64], 64, 64, QuantBits::Q4);
        write_safetensors_file(
            &dir2.join("model.safetensors"),
            &[
                raw_tensor(
                    "language_model.model.layers.0.self_attn.o_proj.weight",
                    "U32",
                    vec![64, 8],
                    w,
                ),
                raw_tensor(
                    "language_model.model.layers.0.self_attn.o_proj.scales",
                    "BF16",
                    vec![64, 2], // 64 / 2 = group_size 32!
                    bf16_bytes(&vec![1.0f32; 64 * 2]),
                ),
                raw_tensor(
                    "language_model.model.layers.0.self_attn.o_proj.biases",
                    "BF16",
                    vec![64, 2],
                    bf16_bytes(&vec![0.0f32; 64 * 2]),
                ),
            ],
        );
        let loaded = Qwen4Weights::open(&dir2).unwrap();
        assert_eq!(loaded.text_prefix(), "language_model.model.");
        assert!(loaded
            .resolve_text_linear("layers.0.self_attn.o_proj", 64, 64)
            .is_err());
        let _ = fs::remove_dir_all(&dir2);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_upload_linear_expands_g128_metadata_while_keeping_u32_zero_copy() {
        let dir = fresh_temp_dir("gpu_g128");
        fs::write(dir.join("config.json"), mini_config_json()).unwrap();
        let rows = 8usize;
        let cols = 128usize;
        let q_vals: Vec<u32> = (0..rows * cols).map(|i| (i % 255) as u32).collect();
        let packed = pack_affine_rows(&q_vals, rows, cols, QuantBits::Q8);
        let scales = f32_bytes(&vec![0.5f32; rows]);
        let biases = f32_bytes(&vec![-1.0f32; rows]);
        write_safetensors_file(
            &dir.join("model.safetensors"),
            &[
                raw_tensor(
                    "model.layers.0.proj.weight",
                    "U32",
                    vec![rows, cols / 4],
                    packed.clone(),
                ),
                raw_tensor("model.layers.0.proj.scales", "F32", vec![rows, 1], scales),
                raw_tensor("model.layers.0.proj.biases", "F32", vec![rows, 1], biases),
            ],
        );

        let weights = Qwen4Weights::open(&dir).unwrap();
        let spec = weights
            .resolve_text_linear("layers.0.proj", rows, cols)
            .unwrap();
        let device = Device::open(&[]).expect("open Metal device");
        let upload = weights.upload_context(&device);
        let gpu_w = upload.upload_linear(&spec).expect("upload G128 linear");
        match gpu_w {
            GpuLinearWeight::AffineG64(aff) => {
                assert_eq!(aff.bits, QuantBits::Q8);
                assert_eq!(aff.group_size, QUANT_GROUP_64);
                assert!(aff.expanded_from_g128);
                assert_eq!(aff.weight.read_range(0, packed.len()).unwrap(), packed);
                assert_eq!(aff.scales.len(), rows * 2 * 2);
                assert_eq!(aff.biases.len(), rows * 2 * 2);
            }
            other => panic!("expected AffineG64, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    fn write_safetensors_file_with_mod16(
        path: &Path,
        tensors: &[RawTensor],
        data_base_mod16: usize,
        tensor_align: usize,
    ) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for t in tensors {
            if tensor_align > 0 {
                while !payload.len().is_multiple_of(tensor_align) {
                    payload.push(0);
                }
            }
            let start = payload.len();
            payload.extend_from_slice(&t.bytes);
            let end = payload.len();
            header.insert(
                t.name.to_owned(),
                serde_json::json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while (8 + header_bytes.len()) % 16 != data_base_mod16 {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out).expect("write safetensors");
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_upload_context_skips_zero_copy_for_unaligned_and_ple_shards() {
        let dir = fresh_temp_dir("gpu_unaligned_shards");
        fs::write(dir.join("config.json"), mini_config_json()).unwrap();

        let rows = 8usize;
        let cols = 64usize;
        let q_vals: Vec<u32> = (0..rows * cols).map(|i| (i % 255) as u32).collect();
        let packed = pack_affine_rows(&q_vals, rows, cols, QuantBits::Q8);
        let scales = bf16_bytes(&vec![0.5f32; rows]);
        let biases = bf16_bytes(&vec![-0.25f32; rows]);

        // Shard 0: aligned GPU shard (data_base % 16 == 0), plus one individually
        // unaligned (2 mod 4) scale tensor after a 2-byte dummy tensor.
        let shard0 = "model-00001-of-00003.safetensors";
        write_safetensors_file_with_mod16(
            &dir.join(shard0),
            &[
                raw_tensor(
                    "model.layers.0.aligned_proj.weight",
                    "U32",
                    vec![rows, cols / 4],
                    packed.clone(),
                ),
                raw_tensor(
                    "model.layers.0.dummy_scalar",
                    "BF16",
                    vec![1],
                    bf16_bytes(&[1.0f32]),
                ),
                raw_tensor(
                    "model.layers.0.aligned_proj.scales",
                    "BF16",
                    vec![rows, 1],
                    scales.clone(),
                ),
                raw_tensor(
                    "model.layers.0.aligned_proj.biases",
                    "BF16",
                    vec![rows, 1],
                    biases.clone(),
                ),
            ],
            0,
            0,
        );

        // Shard 1: unaligned GPU shard (data_base % 16 == 8), matching real
        // safetensors headers whose 8-byte alignment lands at 8 mod 16.
        let shard1 = "model-00002-of-00003.safetensors";
        write_safetensors_file_with_mod16(
            &dir.join(shard1),
            &[
                raw_tensor(
                    "model.layers.1.unaligned_proj.weight",
                    "U32",
                    vec![rows, cols / 4],
                    packed.clone(),
                ),
                raw_tensor(
                    "model.layers.1.unaligned_proj.scales",
                    "BF16",
                    vec![rows, 1],
                    scales.clone(),
                ),
                raw_tensor(
                    "model.layers.1.unaligned_proj.biases",
                    "BF16",
                    vec![rows, 1],
                    biases.clone(),
                ),
            ],
            8,
            16,
        );

        // Shard 2: PLE-dominated shard (large PLE table + small GPU tensor).
        let shard2 = "model-00003-of-00003.safetensors";
        let ple_rows = 16usize;
        let ple_width = 32usize;
        let ple_vals: Vec<f32> = (0..ple_rows * ple_width)
            .map(|i| ((i % 17) as f32) * 0.125)
            .collect();
        write_safetensors_file_with_mod16(
            &dir.join(shard2),
            &[
                raw_tensor(
                    "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                    "BF16",
                    vec![ple_rows, ple_width],
                    bf16_bytes(&ple_vals),
                ),
                raw_tensor(
                    "model.layers.2.tiny_proj.weight",
                    "BF16",
                    vec![4, 16],
                    bf16_bytes(&vec![0.5f32; 4 * 16]),
                ),
            ],
            0,
            16,
        );

        let index = serde_json::json!({
            "weight_map": {
                "model.layers.0.aligned_proj.weight": shard0,
                "model.layers.0.dummy_scalar": shard0,
                "model.layers.0.aligned_proj.scales": shard0,
                "model.layers.0.aligned_proj.biases": shard0,
                "model.layers.1.unaligned_proj.weight": shard1,
                "model.layers.1.unaligned_proj.scales": shard1,
                "model.layers.1.unaligned_proj.biases": shard1,
                "model.layers.1.ple.ple_embedding.ngram_embedding.weight": shard2,
                "model.layers.2.tiny_proj.weight": shard2,
            }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let weights = Qwen4Weights::open(&dir).unwrap();
        // Verify the test instrument actually produced the target offsets.
        let m0_w = weights
            .resolve_text_tensor("layers.0.aligned_proj.weight")
            .unwrap();
        let m0_s = weights
            .resolve_text_tensor("layers.0.aligned_proj.scales")
            .unwrap();
        let m1_w = weights
            .resolve_text_tensor("layers.1.unaligned_proj.weight")
            .unwrap();
        assert_eq!(m0_w.file_offset % 16, 0);
        assert_eq!(m0_s.file_offset % 4, 2);
        assert_eq!(m1_w.file_offset % 16, 8);

        let device = Device::open(&[]).expect("open Metal device");
        let upload = weights.upload_context(&device);
        assert!(
            upload.is_shard_zero_copy(0),
            "aligned GPU shard must use zero-copy"
        );
        assert!(
            !upload.is_shard_zero_copy(1),
            "unaligned GPU shard (8 mod 16) must skip zero-copy MTLBuffer to avoid double-residency"
        );
        assert!(
            !upload.is_shard_zero_copy(2),
            "PLE-dominated shard must never enter Metal zero-copy GPU memory"
        );

        // Aligned shard weight stays aligned; its 2-mod-4 scale falls back to an aligned copy.
        let s0 = weights
            .resolve_text_linear("layers.0.aligned_proj", rows, cols)
            .unwrap();
        let g0 = upload.upload_linear(&s0).unwrap();
        match g0 {
            GpuLinearWeight::AffineG64(aff) => {
                assert_eq!(aff.weight.gpu_address() % WEIGHT_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.scales.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.biases.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.weight.read_range(0, packed.len()).unwrap(), packed);
                assert_eq!(aff.scales.read_range(0, scales.len()).unwrap(), scales);
            }
            other => panic!("expected AffineG64, got {other:?}"),
        }

        // Unaligned shard weight is copied via F_NOCACHE into a 16-byte aligned buffer.
        let s1 = weights
            .resolve_text_linear("layers.1.unaligned_proj", rows, cols)
            .unwrap();
        let g1 = upload.upload_linear(&s1).unwrap();
        match g1 {
            GpuLinearWeight::AffineG64(aff) => {
                assert_eq!(aff.weight.gpu_address() % WEIGHT_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.scales.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.biases.gpu_address() % SCALE_BUFFER_ALIGNMENT as u64, 0);
                assert_eq!(aff.weight.read_range(0, packed.len()).unwrap(), packed);
            }
            other => panic!("expected AffineG64, got {other:?}"),
        }

        // PLE table opens only shard 2 via `F_NOCACHE` pread (retaining zero `MappedShard`s)
        // and remains readable after `Qwen4Weights` drops.
        let ple = weights.open_ple_table(1).unwrap();
        assert_eq!(ple.shards.iter().filter(|s| s.is_some()).count(), 0);
        assert_eq!(ple.nocache_files.iter().filter(|f| f.is_some()).count(), 1);
        assert!(ple.nocache_files[2].is_some());
        assert!(ple.nocache_files[0].is_none());
        assert!(ple.nocache_files[1].is_none());
        drop(upload);
        drop(weights);
        let mut row = vec![0.0f32; ple_width];
        ple.read_row_f32(3, &mut row).unwrap();
        for c in 0..ple_width {
            let want = bf16_to_f32(f32_to_bf16_rne(ple_vals[3 * ple_width + c]));
            assert!((row[c] - want).abs() < 1e-6);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn norm_weight_centering_matches_upstream_checkpoint_rule() {
        struct NormRuleCase<'a> {
            label: &'a str,
            specs: &'a [(&'a str, &'a [usize])],
            expected: NormWeightCentering,
        }

        let zeros = bf16_bytes(&[0.0f32; 16]);
        let cases = [
            NormRuleCase {
                label: "hf_prefix",
                specs: &[(
                    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                    &[16],
                )],
                expected: NormWeightCentering::ZeroCentered,
            },
            NormRuleCase {
                label: "mlx_vlm_flat_shards",
                specs: &[
                    (
                        "language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                        &[16],
                    ),
                    (
                        "language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
                        &[2, 8],
                    ),
                ],
                expected: NormWeightCentering::ZeroCentered,
            },
            NormRuleCase {
                label: "mlx_converted_per_head",
                specs: &[
                    ("model.layers.0.attn_hyper_connection.hc_norm.weight", &[16]),
                    (
                        "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
                        &[2, 8],
                    ),
                ],
                expected: NormWeightCentering::OneCentered,
            },
            NormRuleCase {
                label: "language_model_per_head_already_folded",
                specs: &[
                    (
                        "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                        &[16],
                    ),
                    (
                        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
                        &[2, 8],
                    ),
                ],
                expected: NormWeightCentering::OneCentered,
            },
        ];

        for case in &cases {
            let dir = fresh_temp_dir(&format!("norm_rule_{}", case.label));
            fs::write(dir.join("config.json"), mini_config_json()).unwrap();
            let tensors: Vec<RawTensor> = case
                .specs
                .iter()
                .map(|(name, shape)| raw_tensor(*name, "BF16", shape.to_vec(), zeros.clone()))
                .collect();
            write_safetensors_file(&dir.join("model.safetensors"), &tensors);

            let loaded = Qwen4Weights::open(&dir).unwrap();
            assert_eq!(
                loaded.norm_weight_centering(),
                case.expected,
                "case {} failed",
                case.label
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn norm_weight_centering_warning_handles_mixed_and_contradictory_layers() {
        let build_qwen4 = |tag: &str, prefix: &str, means: [f32; 5]| -> Qwen4Weights {
            let dir = fresh_temp_dir(tag);
            fs::write(dir.join("config.json"), mini_config_json()).unwrap();
            let names = [
                format!("{prefix}layers.0.attn_hyper_connection.hc_norm.weight"),
                format!("{prefix}layers.0.mlp_hyper_connection.hc_norm.weight"),
                format!("{prefix}layers.1.attn_hyper_connection.hc_norm.weight"),
                format!("{prefix}layers.1.mlp_hyper_connection.hc_norm.weight"),
                format!("{prefix}hyper_connection_mixer.hc_norm.weight"),
            ];
            let tensors: Vec<RawTensor> = names
                .iter()
                .zip(means.iter())
                .map(|(name, &val)| raw_tensor(name, "BF16", vec![16], bf16_bytes(&[val; 16])))
                .collect();
            write_safetensors_file(&dir.join("model.safetensors"), &tensors);
            let loaded = Qwen4Weights::open(&dir).unwrap();
            let _ = fs::remove_dir_all(&dir);
            loaded
        };

        // Realistic MLX one-centered checkpoint where Layer-0 mlp hc_norm is ~0.28
        // while other layers sit around 1.0-1.4 -> no false positive warning.
        let mlx_mixed = build_qwen4("warn_mlx_mixed", "model.", [1.15, 0.28, 1.25, 1.35, 1.10]);
        assert_eq!(
            mlx_mixed.norm_weight_centering(),
            NormWeightCentering::OneCentered
        );
        assert_eq!(mlx_mixed.norm_weight_centering_warning(), None);

        // Contradictory MLX one-centered checkpoint with raw zero-centered weights -> warns.
        let mlx_bad = build_qwen4("warn_mlx_bad", "model.", [0.02, -0.05, 0.08, 0.04, 0.01]);
        assert_eq!(
            mlx_bad.norm_weight_centering(),
            NormWeightCentering::OneCentered
        );
        let warn = mlx_bad
            .norm_weight_centering_warning()
            .expect("contradictory OneCentered checkpoint must warn");
        assert!(warn.starts_with("genie: warning: qwen4:"), "got: {warn}");

        // Normal HF zero-centered checkpoint -> no warning.
        let hf_ok = build_qwen4(
            "warn_hf_ok",
            "model.language_model.",
            [0.05, -0.02, 0.12, 0.08, 0.03],
        );
        assert_eq!(
            hf_ok.norm_weight_centering(),
            NormWeightCentering::ZeroCentered
        );
        assert_eq!(hf_ok.norm_weight_centering_warning(), None);

        // Contradictory HF zero-centered checkpoint with already-shifted weights -> warns.
        let hf_bad = build_qwen4(
            "warn_hf_bad",
            "model.language_model.",
            [1.10, 0.28, 1.22, 1.18, 1.05],
        );
        assert_eq!(
            hf_bad.norm_weight_centering(),
            NormWeightCentering::ZeroCentered
        );
        let warn = hf_bad
            .norm_weight_centering_warning()
            .expect("contradictory ZeroCentered checkpoint must warn");
        assert!(warn.starts_with("genie: warning: qwen4:"), "got: {warn}");
    }

    #[test]
    fn detect_vision_prefix_recognizes_model_vision_tower() {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.vision_tower.patch_embed.proj.weight".to_owned(),
            TensorMeta {
                name: "model.vision_tower.patch_embed.proj.weight".to_owned(),
                dtype: Dtype::Bf16,
                shape: vec![1152, 1536],
                shard_index: 0,
                file_offset: 0,
                byte_len: 0,
            },
        );
        assert_eq!(
            detect_vision_prefix(&tensors).as_deref(),
            Some("model.vision_tower.")
        );
    }

    #[test]
    fn planar_streaming_upload_repacks_q6_q8_g64_g128_and_releases_source_without_doubling_rss() {
        use metal::nn::activation::{LinearInput, RawBf16Act};
        use metal::nn::linear_dispatch::{
            encode_linear_typed, required_linear_kernels, LinearParams, LinearScratch, WeightFormat,
        };

        let Ok(probe) = Device::open(&[]) else {
            return;
        };
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        drop(probe);

        let kernels =
            required_linear_kernels(&[WeightFormat::Q6G64, WeightFormat::Q8G64], tier, true);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let gpu_allocated_bytes = |dev: &Device| -> usize {
            dev.recommended_max_working_set_bytes()
                .saturating_sub(dev.uma_headroom_bytes()) as usize
        };

        // 1. Owned `GpuAffineWeight -> Planar` immediate source-buffer release check:
        //    Verify live Metal device allocated bytes after converting 6 layer projections
        //    equals ONLY `sum(planar_bytes)` (all 6 source buffers deallocated immediately!).
        {
            let baseline_alloc = gpu_allocated_bytes(&device);
            let shapes = [
                (QuantBits::Q6, 256usize, 512usize),
                (QuantBits::Q6, 196, 512),
                (QuantBits::Q8, 260, 512),
                (QuantBits::Q8, 512, 256),
                (QuantBits::Q6, 384, 512),
                (QuantBits::Q8, 128, 512),
            ];
            let dir = fresh_temp_dir("planar_rss_guard");
            fs::write(dir.join("config.json"), mini_config_json()).unwrap();
            write_safetensors_file(
                &dir.join("model.safetensors"),
                &[raw_tensor(
                    "model.layers.0.input_layernorm.weight",
                    "BF16",
                    vec![16],
                    bf16_bytes(&[1.0f32; 16]),
                )],
            );
            let dummy_weights = Qwen4Weights::open(&dir).unwrap();
            let upload = dummy_weights.upload_context(&device);
            let mut budget = PlanarRepackBudget::from_device_with_reserve(&device, 0);

            let mut expected_planar_total = 0usize;
            let mut total_source_bytes = 0usize;
            let mut peak_observed_delta = 0usize;
            let mut converted = Vec::with_capacity(shapes.len());

            for &(bits, n, k) in &shapes {
                let w_bytes = bits.packed_words(k) * 4 * n;
                let sb_bytes = n * (k / 64) * 2;
                total_source_bytes += w_bytes + 2 * sb_bytes;
                let aff = GpuAffineWeight {
                    bits,
                    group_size: QUANT_GROUP_64,
                    out_features: n,
                    in_features: k,
                    weight: device.buffer(w_bytes).unwrap(),
                    scales: device.buffer(sb_bytes).unwrap(),
                    biases: device.buffer(sb_bytes).unwrap(),
                    expanded_from_g128: false,
                };
                let p_bytes = match bits {
                    QuantBits::Q6 => planar_q6_layout(n, k).unwrap().total_bytes,
                    QuantBits::Q8 => planar_q8_layout(n, k).unwrap().total_bytes,
                    _ => unreachable!(),
                };
                expected_planar_total += p_bytes;

                let res = upload
                    .repack_affine_to_planar_releasing_source(aff, &mut budget)
                    .unwrap();
                assert!(res.is_planar());
                let cur_delta = gpu_allocated_bytes(&device).saturating_sub(baseline_alloc);
                peak_observed_delta = peak_observed_delta.max(cur_delta);
                converted.push(res);
            }

            let steady_delta = gpu_allocated_bytes(&device).saturating_sub(baseline_alloc);
            assert_eq!(budget.repacked_count(), shapes.len());
            assert_eq!(budget.fallback_count(), 0);
            // Every source buffer was dropped immediately per projection, so steady-state
            // tracked GPU memory equals only the planar buffers (never `source + planar` = 2x!).
            assert!(
                steady_delta <= expected_planar_total + 64 * 1024,
                "source buffers leaked! steady_delta={steady_delta} > expected_planar_total={expected_planar_total} (total_source={total_source_bytes})"
            );
            assert!(
                peak_observed_delta <= expected_planar_total + 64 * 1024,
                "peak post-projection allocation {peak_observed_delta} exceeded 1x planar budget {expected_planar_total}"
            );
            drop(converted);
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. End-to-end safetensors checkpoint test (`Q6G64`, `Q8G128` on aligned zero-copy shard
        //    AND `Q6G128`, `Q8G64` on unaligned `F_NOCACHE` shard) + deterministic zero-copy fallback
        //    when `PlanarRepackBudget` forbids extra scratch!
        let dir = fresh_temp_dir("planar_streaming_e2e");
        fs::write(dir.join("config.json"), mini_config_json()).unwrap();

        let (rows, cols) = (100usize, 128usize); // unaligned rows (100 % 64 != 0) + G128-compatible cols
        let q6_vals: Vec<u32> = (0..rows * cols)
            .map(|i| ((i * 19 + 5) & 0x3F) as u32)
            .collect();
        let q8_vals: Vec<u32> = (0..rows * cols)
            .map(|i| ((i * 37 + 13) & 0xFF) as u32)
            .collect();
        let packed_q6 = pack_affine_rows(&q6_vals, rows, cols, QuantBits::Q6);
        let packed_q8 = pack_affine_rows(&q8_vals, rows, cols, QuantBits::Q8);

        let s64_f32: Vec<f32> = (0..rows * (cols / 64))
            .map(|i| 0.01 + (i % 11) as f32 * 0.002)
            .collect();
        let b64_f32: Vec<f32> = (0..rows * (cols / 64))
            .map(|i| ((i % 9) as f32 - 4.0) * 0.03)
            .collect();
        let s128_f32: Vec<f32> = (0..rows * (cols / 128))
            .map(|i| 0.006 + (i % 13) as f32 * 0.001)
            .collect();
        let b128_f32: Vec<f32> = (0..rows * (cols / 128))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.02)
            .collect();

        // Shard 0: 16-byte aligned zero-copy shard (`q6_g64` + `q8_g128`)
        write_safetensors_file_with_mod16(
            &dir.join("model-00001-of-00002.safetensors"),
            &[
                raw_tensor(
                    "model.layers.0.q6_zc.weight",
                    "U32",
                    vec![rows, QuantBits::Q6.packed_words(cols)],
                    packed_q6.clone(),
                ),
                raw_tensor(
                    "model.layers.0.q6_zc.scales",
                    "BF16",
                    vec![rows, cols / 64],
                    bf16_bytes(&s64_f32),
                ),
                raw_tensor(
                    "model.layers.0.q6_zc.biases",
                    "BF16",
                    vec![rows, cols / 64],
                    bf16_bytes(&b64_f32),
                ),
                raw_tensor("__genie_align_0", "U8", vec![8], vec![0u8; 8]),
                raw_tensor(
                    "model.layers.0.q8_g128_zc.weight",
                    "U32",
                    vec![rows, QuantBits::Q8.packed_words(cols)],
                    packed_q8.clone(),
                ),
                raw_tensor(
                    "model.layers.0.q8_g128_zc.scales",
                    "BF16",
                    vec![rows, cols / 128],
                    bf16_bytes(&s128_f32),
                ),
                raw_tensor(
                    "model.layers.0.q8_g128_zc.biases",
                    "BF16",
                    vec![rows, cols / 128],
                    bf16_bytes(&b128_f32),
                ),
            ],
            0,
            16,
        );

        // Shard 1: 8-mod-16 unaligned `F_NOCACHE` shard (`q6_g128_nc` + `q8_nc`)
        write_safetensors_file_with_mod16(
            &dir.join("model-00002-of-00002.safetensors"),
            &[
                raw_tensor(
                    "model.layers.1.q6_g128_nc.weight",
                    "U32",
                    vec![rows, QuantBits::Q6.packed_words(cols)],
                    packed_q6.clone(),
                ),
                raw_tensor(
                    "model.layers.1.q6_g128_nc.scales",
                    "BF16",
                    vec![rows, cols / 128],
                    bf16_bytes(&s128_f32),
                ),
                raw_tensor(
                    "model.layers.1.q6_g128_nc.biases",
                    "BF16",
                    vec![rows, cols / 128],
                    bf16_bytes(&b128_f32),
                ),
                raw_tensor(
                    "model.layers.1.q8_nc.weight",
                    "U32",
                    vec![rows, QuantBits::Q8.packed_words(cols)],
                    packed_q8.clone(),
                ),
                raw_tensor(
                    "model.layers.1.q8_nc.scales",
                    "BF16",
                    vec![rows, cols / 64],
                    bf16_bytes(&s64_f32),
                ),
                raw_tensor(
                    "model.layers.1.q8_nc.biases",
                    "BF16",
                    vec![rows, cols / 64],
                    bf16_bytes(&b64_f32),
                ),
            ],
            8,
            16,
        );

        let index = serde_json::json!({
            "weight_map": {
                "model.layers.0.q6_zc.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.q6_zc.scales": "model-00001-of-00002.safetensors",
                "model.layers.0.q6_zc.biases": "model-00001-of-00002.safetensors",
                "__genie_align_0": "model-00001-of-00002.safetensors",
                "model.layers.0.q8_g128_zc.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.q8_g128_zc.scales": "model-00001-of-00002.safetensors",
                "model.layers.0.q8_g128_zc.biases": "model-00001-of-00002.safetensors",
                "model.layers.1.q6_g128_nc.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.q6_g128_nc.scales": "model-00002-of-00002.safetensors",
                "model.layers.1.q6_g128_nc.biases": "model-00002-of-00002.safetensors",
                "model.layers.1.q8_nc.weight": "model-00002-of-00002.safetensors",
                "model.layers.1.q8_nc.scales": "model-00002-of-00002.safetensors",
                "model.layers.1.q8_nc.biases": "model-00002-of-00002.safetensors",
            }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let weights = Qwen4Weights::open(&dir).unwrap();
        let upload = weights.upload_context(&device);
        assert!(upload.is_shard_zero_copy(0));
        assert!(!upload.is_shard_zero_copy(1));

        let specs = [
            weights
                .resolve_text_linear("layers.0.q6_zc", rows, cols)
                .unwrap(),
            weights
                .resolve_text_linear("layers.0.q8_g128_zc", rows, cols)
                .unwrap(),
            weights
                .resolve_text_linear("layers.1.q6_g128_nc", rows, cols)
                .unwrap(),
            weights
                .resolve_text_linear("layers.1.q8_nc", rows, cols)
                .unwrap(),
        ];

        // A. Zero-budget gate: zero-copy shard projections MUST fall back cleanly to zero-copy `AffineG64`
        //    allocating ZERO extra bytes for `q6_zc`!
        {
            let alloc_before = gpu_allocated_bytes(&device);
            let mut zero_budget = PlanarRepackBudget::with_max_extra_bytes(0);
            let zc_fallback = upload
                .upload_linear_planar_streaming(&specs[0], &mut zero_budget)
                .unwrap();
            assert!(
                !zc_fallback.is_planar(),
                "zero-budget upload on zero-copy shard must fall back to AffineG64"
            );
            assert_eq!(zero_budget.fallback_count(), 1);
            assert_eq!(zero_budget.repacked_count(), 0);
            assert_eq!(
                gpu_allocated_bytes(&device),
                alloc_before,
                "zero-copy fallback must allocate zero extra GPU bytes"
            );
        }

        // B. Full streaming upload + GPU numerical parity between planar and fallback `AffineG64`:
        let mut full_budget = PlanarRepackBudget::with_max_extra_bytes(64 * 1024 * 1024);
        let loaded_planar = upload
            .upload_layer_linears_planar_streaming(&specs, &mut full_budget)
            .unwrap();
        assert_eq!(loaded_planar.len(), 4);
        assert!(loaded_planar.iter().all(|w| w.is_planar()));
        assert_eq!(full_budget.repacked_count(), 4);

        let m = 49usize;
        let x_bf16_vals: Vec<f32> = (0..m * cols)
            .map(|i| (((i * 23 + 7) % 61) as f32 - 30.0) * 0.03125)
            .collect();
        let x_bf16_buf = device.buffer_from_bytes(&bf16_bytes(&x_bf16_vals)).unwrap();
        let x_f32_rounded: Vec<f32> = x_bf16_vals
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16_rne(v)))
            .collect();
        let x_f32_bytes: Vec<u8> = x_f32_rounded.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_f32_buf = device.buffer_from_bytes(&x_f32_bytes).unwrap();
        let raw_bf16 = RawBf16Act::unpadded(x_bf16_buf, m, cols).unwrap();
        let act_scratch = device.buffer(64 * cols * 2).unwrap();
        let scratch = LinearScratch::new().with_activation(Some(&act_scratch));

        for (spec, planar_w) in specs.iter().zip(loaded_planar.iter()) {
            let ref_aff = GpuPlanarOrAffineWeight::from(upload.upload_linear(spec).unwrap());
            let out_planar = device.buffer(m * rows * 4).unwrap();
            let out_ref = device.buffer(m * rows * 4).unwrap();
            let enc = device.encode_plain().unwrap();
            encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, rows, cols),
                LinearInput::RawBf16(raw_bf16.clone()),
                planar_w.as_linear_weight().unwrap(),
                &out_planar,
                scratch,
            )
            .unwrap();
            metal::nn::linear_dispatch::encode_linear(
                &enc,
                LinearParams::f32_out(m, rows, cols),
                &x_f32_buf,
                ref_aff.as_linear_weight().unwrap(),
                &out_ref,
                scratch,
            )
            .unwrap();
            enc.finish().unwrap();

            let got_p = out_planar.read_f32().unwrap();
            let got_r = out_ref.read_f32().unwrap();
            for i in 0..m * rows {
                let diff = (got_p[i] - got_r[i]).abs();
                assert!(
                    diff < 1.5e-2,
                    "planar vs AffineG64 mismatch on '{}' at {i}: planar={}, ref={} (diff={diff})",
                    spec.module_key,
                    got_p[i],
                    got_r[i]
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_expert_disk_index_all_layouts_precisions_metadata_norm_and_truncation_rejection() {
        use metal::nn::moe_pool::MoeSlotPrecision;

        fn make_cfg(num_layers: usize, hidden: usize, inter: usize, num_experts: usize) -> String {
            let layer_types: Vec<&str> = (0..num_layers)
                .map(|i| {
                    if i % 4 == 3 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                })
                .collect();
            let lt_json = serde_json::to_string(&layer_types).unwrap();
            format!(
                r#"{{
                  "architectures": ["Qwen4MoeForConditionalGeneration"],
                  "model_type": "qwen4_moe",
                  "text_config": {{
                    "model_type": "qwen4_moe_text",
                    "hidden_size": {hidden},
                    "num_hidden_layers": {num_layers},
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "vocab_size": 32,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "full_attention_interval": 2,
                    "layer_types": {lt_json},
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 32,
                    "indexer_budget": 16,
                    "indexer_compress_ratio": 4,
                    "num_experts": {num_experts},
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": {inter},
                    "shared_expert_intermediate_size": {inter},
                    "norm_topk_prob": true,
                    "hc_count": 4,
                    "hc_lowrank": 16,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": 128,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 11,
                    "make_ngram_vocab_size_divisible_by": 4,
                    "split_ngram_parts": 2,
                    "seed": 42,
                    "output_gate_type": "sigmoid",
                    "eos_token_id": [15],
                    "rope_parameters": {{
                      "rope_theta": 10000000.0,
                      "partial_rotary_factor": 0.5,
                      "mrope_section": [8, 4, 4],
                      "mrope_interleaved": true
                    }}
                  }}
                }}"#
            )
        }

        fn scale_bytes_for(dtype: &str, vals: &[f32]) -> Vec<u8> {
            match dtype {
                "BF16" => bf16_bytes(vals),
                "F16" => {
                    let mut out = Vec::with_capacity(vals.len() * 2);
                    for &v in vals {
                        let bits = f32_to_f16_bits(v);
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                    out
                }
                "F32" => f32_bytes(vals),
                other => unreachable!("unsupported scale dtype {other}"),
            }
        }

        fn f32_to_f16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x007f_ffff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        }

        // 5 layers covering ALL 3 layouts (`SwitchMlp`, `FusedGateUp`, `PerExpert`) and
        // ALL precisions (`Q4G64 BF16`, `Q5G128 F16`, `Q6G64 F32`, `Q8G128 F32`, `BF16`)!
        let hidden = 128usize;
        let inter = 128usize;
        let num_experts = 3usize;
        let dir = fresh_temp_dir("expert_disk_index");
        fs::write(
            dir.join("config.json"),
            make_cfg(5, hidden, inter, num_experts),
        )
        .unwrap();

        let prefix = "model.language_model.";
        let embed_bytes = bf16_bytes(&vec![0.1f32; 32 * hidden]);
        let ple_width = 32usize;
        let ple_w = pack_affine_rows(&vec![3u32; 8 * ple_width], 8, ple_width, QuantBits::Q4);
        let ple_s = bf16_bytes(&[0.25f32; 8]);
        let ple_b = bf16_bytes(&[-0.1f32; 8]);
        let ple_disk_expected = ple_w.len() + ple_s.len() + ple_b.len();

        let mut tensors = vec![
            raw_tensor(
                format!("{prefix}embed_tokens.weight"),
                "BF16",
                vec![32, hidden],
                embed_bytes.clone(),
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.weight"),
                "U32",
                vec![8, ple_width / 8],
                ple_w,
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.scales"),
                "BF16",
                vec![8, 1],
                ple_s,
            ),
            raw_tensor(
                format!("{prefix}layers.1.ple.ple_embedding.ngram_embedding.biases"),
                "BF16",
                vec![8, 1],
                ple_b,
            ),
        ];

        // Helper to push stacked affine tensor.
        let push_stacked_aff = |tensors: &mut Vec<RawTensor>,
                                name: &str,
                                e: usize,
                                out_f: usize,
                                in_f: usize,
                                bits: QuantBits,
                                gs: usize,
                                s_dtype: &'static str| {
            let words = bits.packed_words(in_f);
            let groups = in_f / gs;
            let q_vals: Vec<u32> = (0..e * out_f * in_f)
                .map(|i| (i as u32) & ((1u32 << bits.bits()) - 1))
                .collect();
            let packed = pack_affine_rows(&q_vals, e * out_f, in_f, bits);
            let s_vals: Vec<f32> = (0..e * out_f * groups)
                .map(|i| 0.0625 + (i % 7) as f32 * 0.03125)
                .collect();
            let b_vals: Vec<f32> = (0..e * out_f * groups)
                .map(|i| ((i % 5) as f32 - 2.0) * 0.0625)
                .collect();
            tensors.push(raw_tensor(
                format!("{name}.weight"),
                "U32",
                vec![e, out_f, words],
                packed,
            ));
            tensors.push(raw_tensor(
                format!("{name}.scales"),
                s_dtype,
                vec![e, out_f, groups],
                scale_bytes_for(s_dtype, &s_vals),
            ));
            tensors.push(raw_tensor(
                format!("{name}.biases"),
                s_dtype,
                vec![e, out_f, groups],
                scale_bytes_for(s_dtype, &b_vals),
            ));
        };

        // Layer 0: SwitchMlp Q4G64 BF16 (direct NVMe DMA for packed + scales + biases).
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.0.mlp.switch_mlp.gate_proj"),
            num_experts,
            inter,
            hidden,
            QuantBits::Q4,
            64,
            "BF16",
        );
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.0.mlp.switch_mlp.up_proj"),
            num_experts,
            inter,
            hidden,
            QuantBits::Q4,
            64,
            "BF16",
        );
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.0.mlp.switch_mlp.down_proj"),
            num_experts,
            hidden,
            inter,
            QuantBits::Q4,
            64,
            "BF16",
        );

        // Layer 1: SwitchMlp Q5G128 F16 (requires G128->G64 + F16->BF16 metadata norm).
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.1.mlp.switch_mlp.gate_proj"),
            num_experts,
            inter,
            hidden,
            QuantBits::Q5,
            128,
            "F16",
        );
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.1.mlp.switch_mlp.up_proj"),
            num_experts,
            inter,
            hidden,
            QuantBits::Q5,
            128,
            "F16",
        );
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.1.mlp.switch_mlp.down_proj"),
            num_experts,
            hidden,
            inter,
            QuantBits::Q5,
            128,
            "F16",
        );

        // Layer 2: FusedGateUp Q6G64 F32 (requires F32->BF16 metadata norm + split offsets).
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.2.mlp.experts.gate_up_proj"),
            num_experts,
            2 * inter,
            hidden,
            QuantBits::Q6,
            64,
            "F32",
        );
        push_stacked_aff(
            &mut tensors,
            &format!("{prefix}layers.2.mlp.experts.down_proj"),
            num_experts,
            hidden,
            inter,
            QuantBits::Q6,
            64,
            "F32",
        );

        // Layer 3: PerExpert Q8G128 F32 (requires G128->G64 + F32->BF16 metadata norm).
        for e in 0..num_experts {
            for (proj, out_f, in_f) in [
                ("gate_proj", inter, hidden),
                ("up_proj", inter, hidden),
                ("down_proj", hidden, inter),
            ] {
                let words = QuantBits::Q8.packed_words(in_f);
                let groups = in_f / 128;
                let packed =
                    pack_affine_rows(&vec![7u32; out_f * in_f], out_f, in_f, QuantBits::Q8);
                let s_vals: Vec<f32> = (0..out_f * groups)
                    .map(|i| 0.125 + (i % 5) as f32 * 0.0625)
                    .collect();
                let b_vals: Vec<f32> = (0..out_f * groups)
                    .map(|i| ((i % 3) as f32 - 1.0) * 0.125)
                    .collect();
                tensors.push(raw_tensor(
                    format!("{prefix}layers.3.mlp.experts.{e}.{proj}.weight"),
                    "U32",
                    vec![out_f, words],
                    packed,
                ));
                tensors.push(raw_tensor(
                    format!("{prefix}layers.3.mlp.experts.{e}.{proj}.scales"),
                    "F32",
                    vec![out_f, groups],
                    f32_bytes(&s_vals),
                ));
                tensors.push(raw_tensor(
                    format!("{prefix}layers.3.mlp.experts.{e}.{proj}.biases"),
                    "F32",
                    vec![out_f, groups],
                    f32_bytes(&b_vals),
                ));
            }
        }

        // Layer 4: FusedGateUp BF16 (direct BF16 DMA, no metadata).
        tensors.push(raw_tensor(
            format!("{prefix}layers.4.mlp.experts.gate_up_proj"),
            "BF16",
            vec![num_experts, 2 * inter, hidden],
            bf16_bytes(&vec![0.25f32; num_experts * 2 * inter * hidden]),
        ));
        tensors.push(raw_tensor(
            format!("{prefix}layers.4.mlp.experts.down_proj"),
            "BF16",
            vec![num_experts, hidden, inter],
            bf16_bytes(&vec![-0.25f32; num_experts * hidden * inter]),
        ));

        let shard_path = dir.join("model.safetensors");
        write_safetensors_file(&shard_path, &tensors);

        let weights = Qwen4Weights::open(&dir).unwrap();
        let disk_index = weights.build_expert_disk_index().unwrap();
        assert_eq!(disk_index.len(), 5);

        let expected_precisions = [
            MoeSlotPrecision::from_affine_geometry(4, hidden, inter).unwrap(),
            MoeSlotPrecision::from_affine_geometry(5, hidden, inter).unwrap(),
            MoeSlotPrecision::from_affine_geometry(6, hidden, inter).unwrap(),
            MoeSlotPrecision::from_affine_geometry(8, hidden, inter).unwrap(),
            MoeSlotPrecision::from_bf16_geometry(hidden, inter).unwrap(),
        ];
        let expected_norm_flags = [false, true, true, true, false];

        let mut expected_routed_bytes = 0usize;
        for l in 0..5 {
            assert_eq!(disk_index[l].layer_idx, l);
            assert_eq!(disk_index[l].experts.len(), num_experts);
            assert_eq!(disk_index[l].precision, expected_precisions[l]);
            let bpe = expected_precisions[l].bytes_per_expert().unwrap();
            assert_eq!(disk_index[l].bytes_per_expert, bpe);
            assert_eq!(
                disk_index[l].needs_cpu_metadata_norm,
                expected_norm_flags[l]
            );
            expected_routed_bytes += bpe * num_experts;
        }

        // Post-normalization routed GPU bytes MUST match sum of MoeSlotPrecision::bytes_per_expert() * E.
        assert_eq!(
            weights.routed_expert_weight_bytes().unwrap(),
            expected_routed_bytes
        );
        // Non-expert weight bytes MUST exclude routed experts AND PLE disk bytes (leaving only embed_tokens).
        assert_eq!(weights.ple_disk_bytes(), ple_disk_expected as u64);
        assert_eq!(
            weights.non_expert_weight_bytes().unwrap(),
            embed_bytes.len()
        );

        // Verify lazy metadata normalization (`G128 + F16 -> G64 BF16` on Layer 1,
        // `G64 + F32 -> G64 BF16` on Layer 2, `G128 + F32 -> G64 BF16` on Layer 3).
        let raw_shard = fs::read(&shard_path).unwrap();
        for (l, exp_groups_out) in [
            (1usize, hidden / 64),
            (2usize, hidden / 64),
            (3usize, hidden / 64),
        ] {
            let proj = &disk_index[l].experts[1].gate;
            let ExpertProjectionSpans::Affine {
                scales,
                biases,
                group_size,
                ..
            } = *proj
            else {
                panic!("layer {l} expected Affine projection spans");
            };
            let raw_s = &raw_shard
                [scales.file_offset as usize..(scales.file_offset as usize + scales.byte_len)];
            let raw_b = &raw_shard
                [biases.file_offset as usize..(biases.file_offset as usize + biases.byte_len)];
            let (norm_s, norm_b) = proj
                .normalize_metadata_to_bf16(raw_s, raw_b)
                .unwrap_or_else(|e| panic!("layer {l} metadata norm failed: {e}"));
            let want_bytes = inter * exp_groups_out * 2;
            assert_eq!(norm_s.len(), want_bytes);
            assert_eq!(norm_b.len(), want_bytes);
            if group_size == 128 {
                // Every pair of G64 groups within one G128 group must hold identical BF16 scale/bias.
                for r in 0..inter {
                    let row_off = r * exp_groups_out * 2;
                    let s0 = u16::from_le_bytes([norm_s[row_off], norm_s[row_off + 1]]);
                    let s1 = u16::from_le_bytes([norm_s[row_off + 2], norm_s[row_off + 3]]);
                    let b0 = u16::from_le_bytes([norm_b[row_off], norm_b[row_off + 1]]);
                    let b1 = u16::from_le_bytes([norm_b[row_off + 2], norm_b[row_off + 3]]);
                    assert_eq!(
                        s0, s1,
                        "layer {l} row {r}: G128->G64 scale duplication mismatch"
                    );
                    assert_eq!(
                        b0, b1,
                        "layer {l} row {r}: G128->G64 bias duplication mismatch"
                    );
                }
            }
        }

        // Negative control: truncate shard on disk so the final expert span exceeds file_len
        // (`checked_add` + `file_len` validation MUST reject without panicking).
        let orig_len = fs::metadata(&shard_path).unwrap().len();
        fs::OpenOptions::new()
            .write(true)
            .open(&shard_path)
            .unwrap()
            .set_len(orig_len - 4)
            .unwrap();
        let trunc_err = weights
            .build_expert_disk_index()
            .expect_err("truncated shard must be rejected by build_expert_disk_index");
        assert!(
            matches!(trunc_err, Qwen4WeightError::InvalidFile { .. }),
            "expected InvalidFile on truncated shard, got {trunc_err:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
