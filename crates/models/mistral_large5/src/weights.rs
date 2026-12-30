#![forbid(unsafe_code)]

//! Alignment-safe `#![forbid(unsafe_code)]` safetensors weight loader for
//! `mistral_large5`.
//!
//! Capabilities:
//! - Supports mixed native OCP `MXFP4` (accepting BOTH canonical MLX `U32
//!   [E, out, in / 8]` and `U8 [E, out, in / 2]` + per-32 `U8` `UE8M0` scales
//!   with `UE8M0 != 0xFF` validation), affine `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`,
//!   and `BF16`/`F32` dense projections.
//! - Alignment-safe shard loader: uses hardware `MTLIOCommandQueue` DMA
//!   (`AnyIoTransport::open_auto`) on 16B-aligned shards (`data_base % 16 == 0`)
//!   and automatically falls back to `metal::io::PreadTransport` with a
//!   `genie: warning:` log and zero whole-shard `mmap` double-residency when
//!   `data_base % 16 != 0`.
//! - Context-First Default-Lazy MoE streaming: indexes byte spans for routed
//!   experts (`ExpertDiskIndex`) across all trunk MoE layers (and optional
//!   `mtp.layers.0`) with **zero cold routed-expert payload reads at `open()`**.
//! - Per-family [`blocks::NormWeightCentering`] inspection separating text
//!   trunk norms from Pixtral vision `attention_norm` and `ffn_norm` weights.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks::gguf::{
    discover_compatible_mmproj, inspect_mmproj_gguf, GgmlType, GgufError, GgufFile, GgufShardSet,
    GgufShardTensor, MmprojDiscovery, MmprojHeaderMetadata,
};
use blocks::gguf_tokenizer::{EncodeOptions, GgufTokenizer, GgufTokenizerError};
use blocks::{norm_weight_centering_warning, NormWeightCentering};
use metal::io::{
    AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, PreadTransport, ShardReadSpan,
    IO_TRANSPORT_ENV,
};
use metal::nn::ggml_linear::{
    encode_ggml_linear, GgmlLinearScratch, GgmlLinearShape, GgmlWeight, GgmlWeightFormat,
};
use metal::nn::moe::GgmlMoeFormat;
use metal::nn::moe_pool::{MoeLayerSlotPool, MoeSlotPrecision, MoeSlotWriteTarget, MoeW13Layout};
use metal::nn::mxfp4::{fp4_e2m1_to_f64, ue8m0_to_f64};
use metal::nn::{
    encode_linear, Buffer, Device, EmbedWeight, EmbedWeightFormat, Encoder, GpuError, LinearParams,
    LinearScratch, LinearWeight, WeightFormat,
};
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};

use crate::config::{
    discover_nemochonk_backbone_paths, is_nemochonk_mtp_only_gguf, FfnLayerType,
    MistralLarge5Config, MistralLarge5ConfigError, MistralLarge5LayerType,
    MistralLarge5VisionConfig, MXFP4_GROUP_SIZE, PIXTRAL_MMPROJ_PROJECTOR_TYPE, QUANT_GROUP_64,
};
use crate::ggml_dequant::{dequantize_ggml_matrix_to_f32, dequantize_ggml_moe_expert_to_f32};

/// Required byte alignment for packed/vectorized GPU weight buffers.
pub const WEIGHT_BUFFER_ALIGNMENT: usize = 16;
/// Required byte alignment for quantized scale/bias buffers.
pub const SCALE_BUFFER_ALIGNMENT: usize = 4;

/// Maximum accepted safetensors header length (`128 MiB`).
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;
/// Version tag for header-derived checkpoint weight identity digests.
const WEIGHT_IDENTITY_VERSION: &str = "genie.mistral_large5-weight-identity/1";

/// Supported safetensors scalar dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    Bf16,
    F16,
    U32,
    U8,
    I32,
    I64,
}

impl Dtype {
    fn from_safetensors_str(s: &str) -> Result<Self, MistralLarge5WeightsError> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "U32" => Ok(Self::U32),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            other => Err(MistralLarge5WeightsError::UnsupportedDtype(
                other.to_string(),
            )),
        }
    }

    pub const fn item_bytes(self) -> usize {
        match self {
            Self::I64 => 8,
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::U8 => 1,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::Bf16 | Self::F16)
    }
}

/// Supported affine group-64 quantization bit widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    Q3,
    Q4,
    Q5,
    Q6,
    Q8,
}

impl QuantBits {
    pub const fn bits(self) -> u32 {
        match self {
            Self::Q3 => 3,
            Self::Q4 => 4,
            Self::Q5 => 5,
            Self::Q6 => 6,
            Self::Q8 => 8,
        }
    }

    /// Packed byte width per 64-element group (`(64 * bits) / 8`).
    pub const fn packed_bytes_per_group(self) -> usize {
        (QUANT_GROUP_64 * (self.bits() as usize)) / 8
    }

    /// Return the 2D dense linear [`WeightFormat`] for this bit width, if supported.
    pub const fn try_weight_format(self) -> Option<WeightFormat> {
        match self {
            Self::Q3 => None,
            Self::Q4 => Some(WeightFormat::Q4G64),
            Self::Q5 => Some(WeightFormat::Q5G64),
            Self::Q6 => Some(WeightFormat::Q6G64),
            Self::Q8 => Some(WeightFormat::Q8G64),
        }
    }

    /// Return the [`EmbedWeightFormat`] for this bit width, if supported.
    pub const fn try_embed_format(self) -> Option<EmbedWeightFormat> {
        match self {
            Self::Q3 => None,
            Self::Q4 => Some(EmbedWeightFormat::Q4G64),
            Self::Q5 => Some(EmbedWeightFormat::Q5G64),
            Self::Q6 => Some(EmbedWeightFormat::Q6G64),
            Self::Q8 => Some(EmbedWeightFormat::Q8G64),
        }
    }

    /// Packed `u32` word count per row (`in_features % 64 == 0`).
    pub const fn packed_words_per_row(self, in_features: usize) -> usize {
        (in_features * (self.bits() as usize)) / 32
    }

    /// Detect affine bit width from `(in_features, packed_u32_words)`.
    pub fn detect(in_features: usize, packed_words: usize) -> Option<Self> {
        [Self::Q3, Self::Q4, Self::Q5, Self::Q6, Self::Q8]
            .into_iter()
            .find(|&cand| {
                in_features.is_multiple_of(QUANT_GROUP_64)
                    && cand.packed_words_per_row(in_features) == packed_words
            })
    }
}

/// Errors produced while indexing, validating, or uploading `mistral_large5` weights.
#[derive(Debug)]
pub enum MistralLarge5WeightsError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    InvalidSafetensors(String),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: String,
        actual: Vec<usize>,
    },
    UnsupportedDtype(String),
    UnsupportedQuantization(String),
    InvalidMxfp4Scale {
        tensor: String,
        expert_id: usize,
        offset: usize,
    },
    Transport(IoError),
    Gpu(GpuError),
}

impl fmt::Display for MistralLarge5WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "weight I/O error on '{}': {source}", path.display())
            }
            Self::Json { path, source } => {
                write!(f, "weight JSON error on '{}': {source}", path.display())
            }
            Self::InvalidSafetensors(msg) => write!(f, "invalid safetensors file: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing required tensor '{name}'"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected}, got {actual:?}"
            ),
            Self::UnsupportedDtype(dt) => write!(f, "unsupported tensor dtype '{dt}'"),
            Self::UnsupportedQuantization(msg) => write!(f, "unsupported quantization: {msg}"),
            Self::InvalidMxfp4Scale {
                tensor,
                expert_id,
                offset,
            } => write!(
                f,
                "invalid MXFP4 UE8M0 NaN scale byte (0xFF) in '{tensor}' expert {expert_id} at byte {offset}"
            ),
            Self::Transport(err) => write!(f, "weight transport error: {err}"),
            Self::Gpu(err) => write!(f, "weight GPU error: {err}"),
        }
    }
}

impl std::error::Error for MistralLarge5WeightsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            Self::Transport(err) => Some(err),
            Self::Gpu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<IoError> for MistralLarge5WeightsError {
    fn from(err: IoError) -> Self {
        Self::Transport(err)
    }
}

impl From<GpuError> for MistralLarge5WeightsError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Metadata for a single tensor in an indexed safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shard_index: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Absolute byte offset inside the shard file (`data_base + data_offsets[0]`).
    pub file_offset: u64,
    pub byte_len: usize,
}

impl TensorMeta {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Per-shard alignment summary recorded during header indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub file_len: u64,
    pub data_base: u64,
    pub is_aligned_16: bool,
}

/// Resolved tensor naming prefixes for a `mistral_large5` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPrefixes {
    /// Text trunk prefix (`"language_model.model."` or `"model."`).
    pub text_model: String,
    /// Untied `lm_head` prefix (`"language_model."` or `""`).
    pub lm_head: String,
    /// Optional native MTP prefix (`"language_model.mtp."` or `"mtp."`).
    pub mtp: Option<String>,
    /// Optional vision root prefix (`""` or `"model."`).
    pub vision_root: Option<String>,
}

/// Storage format of a stacked `[E, out, in]` routed-expert bank (`switch_mlp.{w1,w2}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertBankFormat {
    /// OCP `MXFP4` (`U32 [E, out, in / 8]` or `U8 [E, out, in / 2]` + `U8 [E, out, in / 32]` scales).
    Mxfp4,
    /// Group-64 MLX affine (`U32` packed + floating-point `scales` and `biases`).
    Affine { bits: QuantBits, scale_dtype: Dtype },
    /// Dense `BF16` (`[E, out, in]`).
    Bf16,
    /// Dense `F32` (`[E, out, in]`).
    F32,
    /// Heterogeneous 2-matrix GGML routed expert bank (`ffn_up_exps.weight` + `ffn_down_exps.weight`).
    Ggml {
        up_format: GgmlMoeFormat,
        down_format: GgmlMoeFormat,
    },
}

impl std::hash::Hash for ExpertBankFormat {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match *self {
            Self::Mxfp4 | Self::Bf16 | Self::F32 => {}
            Self::Affine { bits, scale_dtype } => {
                bits.hash(state);
                scale_dtype.hash(state);
            }
            Self::Ggml {
                up_format,
                down_format,
            } => {
                crate::ggml_dequant::moe_format_to_ggml_type(up_format)
                    .as_u32()
                    .hash(state);
                crate::ggml_dequant::moe_format_to_ggml_type(down_format)
                    .as_u32()
                    .hash(state);
            }
        }
    }
}

impl ExpertBankFormat {
    /// Derive [`MoeSlotPrecision`] for [`MoeLayerSlotPool::allocate_single`].
    pub fn slot_precision(
        self,
        latent_size: usize,
        moe_intermediate_size: usize,
    ) -> Result<MoeSlotPrecision, GpuError> {
        match self {
            Self::Mxfp4 => MoeSlotPrecision::from_mxfp4_geometry(
                latent_size,
                moe_intermediate_size,
                MoeW13Layout::Single,
            ),
            Self::Affine { bits, .. } => {
                if !latent_size.is_multiple_of(64) || !moe_intermediate_size.is_multiple_of(64) {
                    return Err(GpuError::Encode(format!(
                        "affine single-matrix MoE requires 64-aligned latent ({latent_size}) and inter ({moe_intermediate_size})"
                    )));
                }
                let group_bytes = bits.packed_bytes_per_group();
                let w1_groups = latent_size / 64;
                let w2_groups = moe_intermediate_size / 64;
                let prec = MoeSlotPrecision::Affine {
                    bits: bits.bits(),
                    w13_packed_stride: moe_intermediate_size * w1_groups * group_bytes,
                    w13_sb_stride: moe_intermediate_size * w1_groups * 2,
                    w2_packed_stride: latent_size * w2_groups * group_bytes,
                    w2_sb_stride: latent_size * w2_groups * 2,
                };
                prec.validate()?;
                Ok(prec)
            }
            Self::Bf16 => {
                let w1_stride = moe_intermediate_size * latent_size * 2;
                let w2_stride = latent_size * moe_intermediate_size * 2;
                let prec = MoeSlotPrecision::Bf16 {
                    w13_stride: w1_stride,
                    w2_stride,
                };
                prec.validate()?;
                Ok(prec)
            }
            Self::F32 => {
                let w1_stride = moe_intermediate_size * latent_size * 4;
                let w2_stride = latent_size * moe_intermediate_size * 4;
                let prec = MoeSlotPrecision::F32 {
                    w13_stride: w1_stride,
                    w2_stride,
                };
                prec.validate()?;
                Ok(prec)
            }
            Self::Ggml {
                up_format,
                down_format,
            } => {
                let up_row = up_format.row_stride_bytes(latent_size)?;
                let up_raw = moe_intermediate_size
                    .checked_mul(up_row)
                    .ok_or_else(|| GpuError::Encode("GGML MoE up expert byte overflow".into()))?;
                let down_row = down_format.row_stride_bytes(moe_intermediate_size)?;
                let down_raw = latent_size
                    .checked_mul(down_row)
                    .ok_or_else(|| GpuError::Encode("GGML MoE down expert byte overflow".into()))?;
                MoeSlotPrecision::from_raw_single_bytes(up_raw, down_raw)
            }
        }
    }
}

/// On-disk byte span descriptor for one stacked `[E, ...]` expert projection (`w1` or `w2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertProjectionDiskSpan {
    pub weight_name: String,
    pub weight_shard: usize,
    pub weight_base_offset: u64,
    pub weight_expert_bytes: usize,
    pub scales_name: Option<String>,
    pub scales_shard: Option<usize>,
    pub scales_base_offset: u64,
    pub scales_expert_bytes: usize,
    pub biases_name: Option<String>,
    pub biases_shard: Option<usize>,
    pub biases_base_offset: u64,
    pub biases_expert_bytes: usize,
}

impl ExpertProjectionDiskSpan {
    /// Return the exact `(shard_index, file_offset, byte_len)` of expert `expert_id`'s weight plane.
    pub fn weight_span(&self, expert_id: usize) -> (usize, u64, usize) {
        (
            self.weight_shard,
            self.weight_base_offset + (expert_id as u64) * (self.weight_expert_bytes as u64),
            self.weight_expert_bytes,
        )
    }

    /// Return the exact `(shard_index, file_offset, byte_len)` of expert `expert_id`'s scales plane.
    pub fn scales_span(&self, expert_id: usize) -> Option<(usize, u64, usize)> {
        self.scales_shard.map(|shard| {
            (
                shard,
                self.scales_base_offset + (expert_id as u64) * (self.scales_expert_bytes as u64),
                self.scales_expert_bytes,
            )
        })
    }

    /// Return the exact `(shard_index, file_offset, byte_len)` of expert `expert_id`'s biases plane.
    pub fn biases_span(&self, expert_id: usize) -> Option<(usize, u64, usize)> {
        self.biases_shard.map(|shard| {
            (
                shard,
                self.biases_base_offset + (expert_id as u64) * (self.biases_expert_bytes as u64),
                self.biases_expert_bytes,
            )
        })
    }

    pub const fn bytes_per_expert(&self) -> usize {
        self.weight_expert_bytes + self.scales_expert_bytes + self.biases_expert_bytes
    }
}

/// On-disk spans for one MoE layer's routed expert bank (`switch_mlp.{w1,w2}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBankSpans {
    pub layer_label: String,
    pub num_experts: usize,
    pub latent_size: usize,
    pub moe_intermediate_size: usize,
    pub format: ExpertBankFormat,
    pub w1: ExpertProjectionDiskSpan,
    pub w2: ExpertProjectionDiskSpan,
}

impl ExpertBankSpans {
    /// Total on-disk bytes for one routed expert (`w1 + w2`).
    pub const fn bytes_per_expert(&self) -> usize {
        self.w1.bytes_per_expert() + self.w2.bytes_per_expert()
    }

    /// Total on-disk bytes for all routed experts in this bank.
    pub const fn total_bank_bytes(&self) -> usize {
        self.bytes_per_expert() * self.num_experts
    }
}

/// Lazy on-disk index of every routed expert bank across the 28 trunk MoE layers
/// and optional `mtp.layers.0` — constructed purely from safetensors JSON headers
/// with **zero cold routed-expert reads at `open()`**.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertDiskIndex {
    /// Indexed by trunk layer index (`Some(bank)` for MoE layers, `None` for dense/none).
    pub trunk_layers: Vec<Option<ExpertBankSpans>>,
    /// Compact list of `(trunk_layer_idx, bank)` for all MoE layers.
    pub moe_layers: Vec<(usize, ExpertBankSpans)>,
    /// Optional native MTP `mtp.layers.0` expert bank (never read unless MTP is enabled).
    pub mtp_layer: Option<ExpertBankSpans>,
}

impl ExpertDiskIndex {
    /// Total on-disk bytes of all trunk routed experts.
    pub fn total_trunk_expert_bytes(&self) -> usize {
        self.moe_layers
            .iter()
            .map(|(_, b)| b.total_bank_bytes())
            .sum()
    }

    /// Total on-disk bytes of the optional MTP routed expert bank.
    pub fn total_mtp_expert_bytes(&self) -> usize {
        self.mtp_layer
            .as_ref()
            .map_or(0, ExpertBankSpans::total_bank_bytes)
    }

    /// Number of trunk MoE layers (`28` in canonical 40L `mistral_large5`).
    pub fn trunk_moe_layer_count(&self) -> usize {
        self.moe_layers.len()
    }
}

/// Per-family norm centering detection report separating text trunk norms
/// from Pixtral vision `attention_norm` and `ffn_norm` weights.
#[derive(Debug, Clone, PartialEq)]
pub struct NormCenteringReport {
    pub text_centering: NormWeightCentering,
    pub text_sample_means: Vec<f32>,
    pub vision_attention_centering: Option<NormWeightCentering>,
    pub vision_attention_sample_means: Vec<f32>,
    pub vision_ffn_centering: Option<NormWeightCentering>,
    pub vision_ffn_sample_means: Vec<f32>,
    pub warnings: Vec<String>,
}

/// Raw weight, optional scale, and optional bias byte buffers for one routed expert projection.
pub type ExpertProjectionBytes = (Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>);

/// Indexed safetensors directory (or GGUF transport facade) for `mistral_large5`.
#[derive(Debug)]
pub struct MistralLarge5Weights {
    pub root: PathBuf,
    pub shards: Vec<ShardInfo>,
    pub tensors: BTreeMap<String, TensorMeta>,
    pub prefixes: TensorPrefixes,
    pub alignment_warnings: Vec<String>,
    mmproj_path: Option<PathBuf>,
    weight_identity_hex: String,
    cold_expert_bytes_read: AtomicU64,
}

impl MistralLarge5Weights {
    /// Index all safetensors shard headers in `dir` without reading any weight payload
    /// (`0 B` cold routed-expert reads at `open()`).
    pub fn open_dir(dir: &Path) -> Result<Self, MistralLarge5WeightsError> {
        let index_path = dir.join("model.safetensors.index.json");
        let shard_paths: Vec<PathBuf> = if index_path.is_file() {
            let raw = fs::read_to_string(&index_path).map_err(|source| {
                MistralLarge5WeightsError::Io {
                    path: index_path.clone(),
                    source,
                }
            })?;
            let doc: JsonValue =
                serde_json::from_str(&raw).map_err(|source| MistralLarge5WeightsError::Json {
                    path: index_path.clone(),
                    source,
                })?;
            let weight_map = doc
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    MistralLarge5WeightsError::InvalidSafetensors(
                        "model.safetensors.index.json missing weight_map object".into(),
                    )
                })?;
            let mut unique = Vec::with_capacity(weight_map.len());
            for (tensor_name, val) in weight_map {
                let rel = val.as_str().ok_or_else(|| {
                    MistralLarge5WeightsError::InvalidSafetensors(format!(
                        "weight_map entry '{tensor_name}' must be a string"
                    ))
                })?;
                let rel_path = Path::new(rel);
                if rel.is_empty()
                    || rel_path.is_absolute()
                    || !rel_path
                        .components()
                        .all(|component| matches!(component, Component::Normal(_)))
                {
                    return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                        "weight_map entry '{tensor_name}' has invalid relative shard path '{rel}'"
                    )));
                }
                unique.push(rel.to_string());
            }
            unique.sort();
            unique.dedup();
            if unique.is_empty() {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(
                    "model.safetensors.index.json weight_map is empty".into(),
                ));
            }
            unique.into_iter().map(|rel| dir.join(rel)).collect()
        } else {
            let single = dir.join("model.safetensors");
            if single.is_file() {
                vec![single]
            } else {
                let mut found: Vec<PathBuf> = fs::read_dir(dir)
                    .map_err(|source| MistralLarge5WeightsError::Io {
                        path: dir.to_path_buf(),
                        source,
                    })?
                    .filter_map(|entry| entry.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
                    .collect();
                found.sort();
                if found.is_empty() {
                    return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                        "no .safetensors files found in '{}'",
                        dir.display()
                    )));
                }
                found
            }
        };

        let total_shards = shard_paths.len();
        let mut shards = Vec::with_capacity(total_shards);
        let mut tensors = BTreeMap::new();
        let mut alignment_warnings = Vec::new();
        let mut unaligned_shard_count = 0usize;
        let mut first_unaligned_detail: Option<String> = None;
        let mut hasher = Sha256::new();
        hasher.update(WEIGHT_IDENTITY_VERSION.as_bytes());

        for (shard_index, shard_path) in shard_paths.into_iter().enumerate() {
            let (info, entries, header_bytes) = parse_safetensors_header(&shard_path, shard_index)?;
            hasher.update(info.file_name.as_bytes());
            hasher.update(info.file_len.to_le_bytes());
            hasher.update(&header_bytes);

            let mut first_unaligned_tensor: Option<(String, u64)> = None;
            for meta in entries {
                if first_unaligned_tensor.is_none()
                    && meta.name.ends_with(".weight")
                    && meta.shape.len() >= 2
                    && !meta
                        .file_offset
                        .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                {
                    first_unaligned_tensor = Some((meta.name.clone(), meta.file_offset));
                }
                let tensor_name = meta.name.clone();
                if tensors.insert(tensor_name.clone(), meta).is_some() {
                    return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                        "duplicate tensor '{tensor_name}' in shard '{}'",
                        info.file_name
                    )));
                }
            }
            if !info.is_aligned_16 {
                unaligned_shard_count += 1;
                if first_unaligned_detail.is_none() {
                    first_unaligned_detail = Some(format!(
                        "shard '{}' has unaligned data_base={} (mod 16 = {})",
                        info.file_name,
                        info.data_base,
                        info.data_base % 16
                    ));
                }
            } else if let Some((tensor_name, file_offset)) = first_unaligned_tensor {
                unaligned_shard_count += 1;
                if first_unaligned_detail.is_none() {
                    first_unaligned_detail = Some(format!(
                        "shard '{}' has unaligned weight tensor '{}' at file_offset={} (mod 16 = {})",
                        info.file_name,
                        tensor_name,
                        file_offset,
                        file_offset % 16
                    ));
                }
            }
            shards.push(info);
        }

        if let Some(detail) = first_unaligned_detail {
            let summary = if unaligned_shard_count == 1 {
                format!(
                    "genie: warning: mistral_large5: {detail}; using PreadTransport aligned fallback with zero double-residency"
                )
            } else {
                format!(
                    "genie: warning: mistral_large5: {unaligned_shard_count}/{total_shards} shards have unaligned 16B offsets (first: {detail}); using PreadTransport aligned fallback with zero double-residency"
                )
            };
            if std::env::var(IO_TRANSPORT_ENV).is_ok_and(|v| v.eq_ignore_ascii_case("metal")) {
                eprintln!("{summary}");
            }
            alignment_warnings.push(summary);
        }

        let prefixes = detect_prefixes(&tensors)?;
        let digest = hasher.finalize();
        let mut weight_identity_hex = String::with_capacity(digest.len() * 2);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(weight_identity_hex, "{b:02x}");
        }

        Ok(Self {
            root: dir.to_path_buf(),
            shards,
            tensors,
            prefixes,
            alignment_warnings,
            mmproj_path: None,
            weight_identity_hex,
            cold_expert_bytes_read: AtomicU64::new(0),
        })
    }

    /// Build a transport/identity facade from an opened [`MistralLarge5GgufWeights`]
    /// so `MistralLarge5Model::weights()`, `PersistentWeightTransport`, and engine
    /// vision-availability checks work seamlessly across both safetensors and GGUF.
    pub fn from_gguf(gguf: &MistralLarge5GgufWeights) -> Self {
        let shards = gguf
            .shards
            .backbone_shards()
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                let path = gguf
                    .backbone_shard_paths
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| gguf.source_path.clone());
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model.gguf")
                    .to_string();
                ShardInfo {
                    path,
                    file_name,
                    file_len: s.file_len,
                    data_base: s.data_offset,
                    is_aligned_16: s.data_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64),
                }
            })
            .collect();
        let root = if gguf.source_path.is_dir() {
            gguf.source_path.clone()
        } else {
            gguf.source_path
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        };
        Self {
            root,
            shards,
            tensors: BTreeMap::new(),
            prefixes: TensorPrefixes {
                text_model: String::new(),
                lm_head: String::new(),
                mtp: None,
                vision_root: None,
            },
            alignment_warnings: Vec::new(),
            mmproj_path: gguf.mmproj_path.clone(),
            weight_identity_hex: gguf.weight_identity.clone(),
            cold_expert_bytes_read: AtomicU64::new(0),
        }
    }

    /// Optional companion `pixtral` `mmproj` path when backed by a GGUF checkpoint.
    pub fn mmproj_path(&self) -> Option<&Path> {
        self.mmproj_path.as_deref()
    }

    /// Deterministic header-derived identity digest for prefix-cache `NamespaceDigest`.
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity_hex
    }

    /// Cumulative cold routed-expert bytes read through direct host helpers (starts at `0` after `open_dir`).
    pub fn cold_expert_bytes_read(&self) -> u64 {
        self.cold_expert_bytes_read.load(Ordering::Relaxed)
    }

    pub fn shard_paths(&self) -> Vec<PathBuf> {
        self.shards.iter().map(|s| s.path.clone()).collect()
    }

    pub fn alignment_warnings(&self) -> &[String] {
        &self.alignment_warnings
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorMeta, MistralLarge5WeightsError> {
        self.tensors
            .get(name)
            .ok_or_else(|| MistralLarge5WeightsError::MissingTensor(name.to_string()))
    }

    /// Resolve the shared-expert intermediate width from `{w1_base}.weight`
    /// (`moe_intermediate_size * n_shared_experts` on canonical Mistral 5
    /// checkpoints, or `intermediate_size` on synthetic fixtures).
    pub fn resolve_shared_expert_intermediate(
        &self,
        w1_base: &str,
        tc: &crate::config::MistralLarge5TextConfig,
    ) -> Result<usize, MistralLarge5WeightsError> {
        let key = format!("{w1_base}.weight");
        let meta = self.tensor(&key)?;
        let expected_moe = tc
            .moe_intermediate_size
            .saturating_mul(tc.n_shared_experts.max(1));
        if meta.shape.len() != 2 {
            return Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: key,
                expected: format!("[{expected_moe}, _]"),
                actual: meta.shape.clone(),
            });
        }
        let out_features = meta.shape[0];
        if out_features == expected_moe || out_features == tc.intermediate_size {
            Ok(out_features)
        } else {
            Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: key,
                expected: format!("[{expected_moe} or {}, _]", tc.intermediate_size),
                actual: meta.shape.clone(),
            })
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn text_key(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefixes.text_model)
    }

    pub fn lm_head_key(&self, suffix: &str) -> String {
        format!("{}lm_head.{suffix}", self.prefixes.lm_head)
    }

    pub fn mtp_key(&self, suffix: &str) -> Option<String> {
        self.prefixes
            .mtp
            .as_ref()
            .map(|root| format!("{root}{suffix}"))
    }

    pub fn vision_key(&self, suffix: &str) -> Option<String> {
        self.prefixes
            .vision_root
            .as_ref()
            .map(|root| format!("{root}{suffix}"))
    }

    /// Whether the checkpoint contains a complete native MTP (`mtp.layers.0`) weight set.
    pub fn has_mtp_weights(&self) -> bool {
        let Some(eagle) = self.mtp_key("eagle_linear.weight") else {
            return false;
        };
        let Some(qkv) = self.mtp_key("layers.0.self_attn.qkv_proj.weight") else {
            return false;
        };
        let Some(w1) = self.mtp_key("layers.0.mlp.switch_mlp.w1.weight") else {
            return false;
        };
        self.has_tensor(&eagle) && self.has_tensor(&qkv) && self.has_tensor(&w1)
    }

    /// Whether the checkpoint contains a Pixtral vision encoder weight set
    /// (either embedded in safetensors or via a discovered companion `pixtral` `mmproj`).
    pub fn has_vision_weights(&self, cfg: &MistralLarge5Config) -> bool {
        let Some(vcfg) = &cfg.vision_config else {
            return false;
        };
        if self.mmproj_path.is_some() {
            return true;
        }
        let Some(patch) = self.vision_key("vision_tower.patch_conv.weight") else {
            return false;
        };
        let Some(ln_pre) = self.vision_key("vision_tower.ln_pre.weight") else {
            return false;
        };
        let Some(lin1) = self.vision_key("multi_modal_projector.linear_1.weight") else {
            return false;
        };
        if !self.has_tensor(&patch) || !self.has_tensor(&ln_pre) || !self.has_tensor(&lin1) {
            return false;
        }
        (0..vcfg.num_hidden_layers).all(|l| {
            self.vision_key(&format!(
                "vision_tower.transformer.layers.{l}.attention.q_proj.weight"
            ))
            .is_some_and(|k| self.has_tensor(&k))
        })
    }

    /// Read exact bytes of one tensor from disk (used for small 1D norms/logits and CPU reference).
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, MistralLarge5WeightsError> {
        let meta = self.tensor(name)?;
        self.read_file_span(meta.shard_index, meta.file_offset, meta.byte_len)
    }

    /// Read a byte range directly from shard `shard_index`.
    pub fn read_file_span(
        &self,
        shard_index: usize,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<Vec<u8>, MistralLarge5WeightsError> {
        let shard = self.shards.get(shard_index).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "shard_index {shard_index} out of bounds ({})",
                self.shards.len()
            ))
        })?;
        let mut file = File::open(&shard.path).map_err(|source| MistralLarge5WeightsError::Io {
            path: shard.path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(file_offset)).map_err(|source| {
            MistralLarge5WeightsError::Io {
                path: shard.path.clone(),
                source,
            }
        })?;
        let mut out = vec![0u8; byte_len];
        file.read_exact(&mut out)
            .map_err(|source| MistralLarge5WeightsError::Io {
                path: shard.path.clone(),
                source,
            })?;
        Ok(out)
    }

    /// Read raw bytes for one routed expert (`w1` or `w2`) and increment `cold_expert_bytes_read`.
    pub fn read_expert_projection_bytes(
        &self,
        bank: &ExpertBankSpans,
        is_w1: bool,
        expert_id: usize,
    ) -> Result<ExpertProjectionBytes, MistralLarge5WeightsError> {
        if expert_id >= bank.num_experts {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "expert_id {expert_id} out of bounds for '{}' (num_experts={})",
                bank.layer_label, bank.num_experts
            )));
        }
        let proj = if is_w1 { &bank.w1 } else { &bank.w2 };
        let (ws, wo, wl) = proj.weight_span(expert_id);
        let w = self.read_file_span(ws, wo, wl)?;
        self.cold_expert_bytes_read
            .fetch_add(wl as u64, Ordering::Relaxed);
        let s = match proj.scales_span(expert_id) {
            Some((ss, so, sl)) => {
                let bytes = self.read_file_span(ss, so, sl)?;
                self.cold_expert_bytes_read
                    .fetch_add(sl as u64, Ordering::Relaxed);
                if bank.format == ExpertBankFormat::Mxfp4 {
                    validate_mxfp4_scales(
                        proj.scales_name.as_deref().unwrap_or(&proj.weight_name),
                        expert_id,
                        &bytes,
                    )?;
                }
                Some(bytes)
            }
            None => None,
        };
        let b = match proj.biases_span(expert_id) {
            Some((bs, bo, bl)) => {
                let bytes = self.read_file_span(bs, bo, bl)?;
                self.cold_expert_bytes_read
                    .fetch_add(bl as u64, Ordering::Relaxed);
                Some(bytes)
            }
            None => None,
        };
        Ok((w, s, b))
    }

    /// Decode a 1D or ND floating-point tensor (`F32`, `BF16`, `F16`) to host `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, MistralLarge5WeightsError> {
        let meta = self.tensor(name)?;
        let raw = self.read_tensor_bytes(name)?;
        decode_bytes_to_f32(meta.dtype, &raw)
    }

    /// Detect the [`WeightFormat`] of a 2D linear projection stem (`MXFP4`, `Q{4,5,6,8}G64`, `BF16`, or `F32`).
    pub fn detect_linear_format(
        &self,
        stem: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<WeightFormat, MistralLarge5WeightsError> {
        let weight_key = format!("{stem}.weight");
        let meta = self.tensor(&weight_key)?;
        let scales_key = format!("{stem}.scales");
        let biases_key = format!("{stem}.biases");

        if let Some(s_meta) = self.tensors.get(&scales_key) {
            if let Some(b_meta) = self.tensors.get(&biases_key) {
                // MLX affine Q4/Q5/Q6/Q8G64
                if meta.dtype != Dtype::U32
                    || meta.shape.len() != 2
                    || meta.shape[0] != out_features
                {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: weight_key,
                        expected: format!("[{out_features}, packed_u32]"),
                        actual: meta.shape.clone(),
                    });
                }
                let bits = QuantBits::detect(in_features, meta.shape[1]).ok_or_else(|| {
                    MistralLarge5WeightsError::UnsupportedQuantization(format!(
                        "tensor '{weight_key}' packed shape {:?} does not match affine Q{{3,4,5,6,8}}G64 for in_features={in_features}",
                        meta.shape
                    ))
                })?;
                let groups = in_features / QUANT_GROUP_64;
                if s_meta.shape != [out_features, groups] {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: scales_key,
                        expected: format!("[{out_features}, {groups}]"),
                        actual: s_meta.shape.clone(),
                    });
                }
                if b_meta.shape != [out_features, groups] {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: biases_key,
                        expected: format!("[{out_features}, {groups}]"),
                        actual: b_meta.shape.clone(),
                    });
                }
                return bits.try_weight_format().ok_or_else(|| {
                    MistralLarge5WeightsError::UnsupportedQuantization(format!(
                        "2D dense linear '{weight_key}' uses affine {bits:?}G64, which is only supported for routed MoE experts"
                    ))
                });
            }

            // OCP MXFP4 (no biases, U8 scales [out, in/32], weight U32 [out, in/8] or U8 [out, in/2]).
            // If `.scales` is non-U8 (e.g. BF16/F16/F32), this is an affine-quantized stem missing `.biases`.
            if s_meta.dtype != Dtype::U8 {
                return Err(MistralLarge5WeightsError::MissingTensor(format!(
                    "missing '{biases_key}' for affine-quantized '{stem}' (scales dtype {:?})",
                    s_meta.dtype
                )));
            }
            if !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
                return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
                    "MXFP4 tensor '{weight_key}' requires in_features ({in_features}) divisible by {MXFP4_GROUP_SIZE}"
                )));
            }
            let valid_w = match meta.dtype {
                Dtype::U32 => meta.shape == [out_features, in_features / 8],
                Dtype::U8 => meta.shape == [out_features, in_features / 2],
                _ => false,
            };
            if !valid_w {
                return Err(MistralLarge5WeightsError::ShapeMismatch {
                    tensor: weight_key,
                    expected: format!(
                        "U32 [{out_features}, {}] or U8 [{out_features}, {}]",
                        in_features / 8,
                        in_features / 2
                    ),
                    actual: meta.shape.clone(),
                });
            }
            if s_meta.dtype != Dtype::U8 || s_meta.shape != [out_features, in_features / 32] {
                return Err(MistralLarge5WeightsError::ShapeMismatch {
                    tensor: scales_key,
                    expected: format!("U8 [{out_features}, {}]", in_features / 32),
                    actual: s_meta.shape.clone(),
                });
            }
            return Ok(WeightFormat::Mxfp4);
        }

        if meta.shape != [out_features, in_features] {
            return Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: weight_key,
                expected: format!("[{out_features}, {in_features}]"),
                actual: meta.shape.clone(),
            });
        }
        match meta.dtype {
            Dtype::Bf16 => Ok(WeightFormat::Bf16),
            Dtype::F32 => Ok(WeightFormat::F32),
            other => Err(MistralLarge5WeightsError::UnsupportedDtype(format!(
                "{weight_key}: {other:?}"
            ))),
        }
    }

    /// Build the lazy [`ExpertDiskIndex`] from headers alone (`0 B` payload reads).
    pub fn build_expert_disk_index(
        &self,
        cfg: &MistralLarge5Config,
    ) -> Result<ExpertDiskIndex, MistralLarge5WeightsError> {
        let tc = &cfg.text_config;
        let mut trunk_layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut moe_layers = Vec::new();
        for l in 0..tc.num_hidden_layers {
            if tc.ffn_layer_types[l] == FfnLayerType::Moe {
                let stem = self.text_key(&format!("layers.{l}.mlp.switch_mlp"));
                let bank = self.index_expert_bank(
                    &format!("layers.{l}"),
                    &stem,
                    tc.n_routed_experts,
                    tc.moe_latent_size,
                    tc.moe_intermediate_size,
                )?;
                moe_layers.push((l, bank.clone()));
                trunk_layers.push(Some(bank));
            } else {
                trunk_layers.push(None);
            }
        }
        let mtp_layer = if self.has_mtp_weights() {
            let stem = self
                .mtp_key("layers.0.mlp.switch_mlp")
                .expect("mtp prefix present");
            Some(self.index_expert_bank(
                "mtp.layers.0",
                &stem,
                tc.n_routed_experts,
                tc.moe_latent_size,
                tc.moe_intermediate_size,
            )?)
        } else {
            None
        };
        Ok(ExpertDiskIndex {
            trunk_layers,
            moe_layers,
            mtp_layer,
        })
    }

    fn index_expert_bank(
        &self,
        label: &str,
        switch_stem: &str,
        num_experts: usize,
        latent_size: usize,
        moe_intermediate_size: usize,
    ) -> Result<ExpertBankSpans, MistralLarge5WeightsError> {
        let (fmt1, w1) = self.index_expert_projection(
            &format!("{switch_stem}.w1"),
            num_experts,
            moe_intermediate_size,
            latent_size,
        )?;
        let (fmt2, w2) = self.index_expert_projection(
            &format!("{switch_stem}.w2"),
            num_experts,
            latent_size,
            moe_intermediate_size,
        )?;
        if fmt1 != fmt2 {
            return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
                "expert bank '{label}' has mismatched w1 ({fmt1:?}) vs w2 ({fmt2:?}) formats"
            )));
        }
        Ok(ExpertBankSpans {
            layer_label: label.to_string(),
            num_experts,
            latent_size,
            moe_intermediate_size,
            format: fmt1,
            w1,
            w2,
        })
    }

    fn index_expert_projection(
        &self,
        stem: &str,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<(ExpertBankFormat, ExpertProjectionDiskSpan), MistralLarge5WeightsError> {
        let weight_key = format!("{stem}.weight");
        let w_meta = self.tensor(&weight_key)?;
        let scales_key = format!("{stem}.scales");
        let biases_key = format!("{stem}.biases");

        if let Some(s_meta) = self.tensors.get(&scales_key) {
            if let Some(b_meta) = self.tensors.get(&biases_key) {
                if w_meta.dtype != Dtype::U32
                    || w_meta.shape.len() != 3
                    || w_meta.shape[0] != num_experts
                    || w_meta.shape[1] != out_features
                {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: weight_key,
                        expected: format!("U32 [{num_experts}, {out_features}, packed_u32]"),
                        actual: w_meta.shape.clone(),
                    });
                }
                let bits = QuantBits::detect(in_features, w_meta.shape[2]).ok_or_else(|| {
                    MistralLarge5WeightsError::UnsupportedQuantization(format!(
                        "'{weight_key}' shape {:?} incompatible with affine Q{{3,4,5,6,8}}G64 for in={in_features}",
                        w_meta.shape
                    ))
                })?;
                let groups = in_features / QUANT_GROUP_64;
                if s_meta.shape != [num_experts, out_features, groups] || !s_meta.dtype.is_float() {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: scales_key,
                        expected: format!("float [{num_experts}, {out_features}, {groups}]"),
                        actual: s_meta.shape.clone(),
                    });
                }
                if b_meta.shape != [num_experts, out_features, groups]
                    || b_meta.dtype != s_meta.dtype
                {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: biases_key,
                        expected: format!(
                            "{:?} [{num_experts}, {out_features}, {groups}]",
                            s_meta.dtype
                        ),
                        actual: b_meta.shape.clone(),
                    });
                }
                let span = ExpertProjectionDiskSpan {
                    weight_name: weight_key,
                    weight_shard: w_meta.shard_index,
                    weight_base_offset: w_meta.file_offset,
                    weight_expert_bytes: w_meta.byte_len / num_experts,
                    scales_name: Some(scales_key),
                    scales_shard: Some(s_meta.shard_index),
                    scales_base_offset: s_meta.file_offset,
                    scales_expert_bytes: s_meta.byte_len / num_experts,
                    biases_name: Some(biases_key),
                    biases_shard: Some(b_meta.shard_index),
                    biases_base_offset: b_meta.file_offset,
                    biases_expert_bytes: b_meta.byte_len / num_experts,
                };
                return Ok((
                    ExpertBankFormat::Affine {
                        bits,
                        scale_dtype: s_meta.dtype,
                    },
                    span,
                ));
            }

            // MXFP4: U32 [E, out, in/8] OR U8 [E, out, in/2], plus U8 scales [E, out, in/32]
            if !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
                return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
                    "MXFP4 expert bank '{weight_key}' requires in_features ({in_features}) divisible by {MXFP4_GROUP_SIZE}"
                )));
            }
            let valid_w = match w_meta.dtype {
                Dtype::U32 => w_meta.shape == [num_experts, out_features, in_features / 8],
                Dtype::U8 => w_meta.shape == [num_experts, out_features, in_features / 2],
                _ => false,
            };
            if !valid_w {
                return Err(MistralLarge5WeightsError::ShapeMismatch {
                    tensor: weight_key,
                    expected: format!(
                        "U32 [{num_experts}, {out_features}, {}] or U8 [{num_experts}, {out_features}, {}]",
                        in_features / 8,
                        in_features / 2
                    ),
                    actual: w_meta.shape.clone(),
                });
            }
            if s_meta.dtype != Dtype::U8
                || s_meta.shape != [num_experts, out_features, in_features / 32]
            {
                return Err(MistralLarge5WeightsError::ShapeMismatch {
                    tensor: scales_key,
                    expected: format!("U8 [{num_experts}, {out_features}, {}]", in_features / 32),
                    actual: s_meta.shape.clone(),
                });
            }
            let span = ExpertProjectionDiskSpan {
                weight_name: weight_key,
                weight_shard: w_meta.shard_index,
                weight_base_offset: w_meta.file_offset,
                weight_expert_bytes: w_meta.byte_len / num_experts,
                scales_name: Some(scales_key),
                scales_shard: Some(s_meta.shard_index),
                scales_base_offset: s_meta.file_offset,
                scales_expert_bytes: s_meta.byte_len / num_experts,
                biases_name: None,
                biases_shard: None,
                biases_base_offset: 0,
                biases_expert_bytes: 0,
            };
            return Ok((ExpertBankFormat::Mxfp4, span));
        }

        // Dense BF16 or F32
        if w_meta.shape != [num_experts, out_features, in_features] {
            return Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: weight_key,
                expected: format!("[{num_experts}, {out_features}, {in_features}]"),
                actual: w_meta.shape.clone(),
            });
        }
        let fmt = match w_meta.dtype {
            Dtype::Bf16 => ExpertBankFormat::Bf16,
            Dtype::F32 => ExpertBankFormat::F32,
            other => {
                return Err(MistralLarge5WeightsError::UnsupportedDtype(format!(
                    "{weight_key}: {other:?}"
                )))
            }
        };
        let span = ExpertProjectionDiskSpan {
            weight_name: weight_key,
            weight_shard: w_meta.shard_index,
            weight_base_offset: w_meta.file_offset,
            weight_expert_bytes: w_meta.byte_len / num_experts,
            scales_name: None,
            scales_shard: None,
            scales_base_offset: 0,
            scales_expert_bytes: 0,
            biases_name: None,
            biases_shard: None,
            biases_base_offset: 0,
            biases_expert_bytes: 0,
        };
        Ok((fmt, span))
    }

    /// Collect all linear [`WeightFormat`]s and embedding [`EmbedWeightFormat`] required by
    /// the text trunk (plus optional MTP and vision projections when requested) from headers alone.
    pub fn collect_weight_formats(
        &self,
        cfg: &MistralLarge5Config,
        include_mtp: bool,
        include_vision: bool,
    ) -> Result<(Vec<WeightFormat>, EmbedWeightFormat), MistralLarge5WeightsError> {
        let tc = &cfg.text_config;
        let mut formats = Vec::new();
        let mut push_unique = |fmt: WeightFormat| {
            if !formats.contains(&fmt) {
                formats.push(fmt);
            }
        };

        let embed_stem = self.text_key("embed_tokens");
        let embed_lin = self.detect_linear_format(&embed_stem, tc.vocab_size, tc.hidden_size)?;
        let embed_fmt = match embed_lin {
            WeightFormat::Q4G64 => EmbedWeightFormat::Q4G64,
            WeightFormat::Q5G64 => EmbedWeightFormat::Q5G64,
            WeightFormat::Q6G64 => EmbedWeightFormat::Q6G64,
            WeightFormat::Q8G64 => EmbedWeightFormat::Q8G64,
            WeightFormat::Bf16 => EmbedWeightFormat::Bf16,
            WeightFormat::F32 => EmbedWeightFormat::F32,
            other => {
                return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
                    "unsupported embed_tokens format {other:?}"
                )))
            }
        };

        let lm_head_stem = format!("{}lm_head", self.prefixes.lm_head);
        push_unique(self.detect_linear_format(&lm_head_stem, tc.vocab_size, tc.hidden_size)?);

        for l in 0..tc.num_hidden_layers {
            let p = self.text_key(&format!("layers.{l}."));
            match tc.layer_types[l] {
                MistralLarge5LayerType::LinearAttention => {
                    push_unique(self.detect_linear_format(
                        &format!("{p}self_attn.wqkv_gate"),
                        tc.gdp_wqkv_gate_dim(),
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}self_attn.w_decay_beta"),
                        tc.gdp_decay_beta_dim(),
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}self_attn.o_proj"),
                        tc.hidden_size,
                        tc.gdp_o_in_dim(),
                    )?);
                }
                MistralLarge5LayerType::FullAttention => {
                    push_unique(self.detect_linear_format(
                        &format!("{p}self_attn.qkv_proj"),
                        tc.full_attn_qkv_dim(),
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}self_attn.o_proj"),
                        tc.hidden_size,
                        tc.full_attn_q_dim(),
                    )?);
                    let wq_b = format!("{p}self_attn.indexer.wq_b");
                    if self.has_tensor(&format!("{wq_b}.weight")) {
                        push_unique(self.detect_linear_format(
                            &wq_b,
                            tc.index_n_heads * tc.index_head_dim,
                            tc.hidden_size,
                        )?);
                        push_unique(self.detect_linear_format(
                            &format!("{p}self_attn.indexer.wk"),
                            tc.index_head_dim,
                            tc.hidden_size,
                        )?);
                        push_unique(self.detect_linear_format(
                            &format!("{p}self_attn.indexer.weights_proj"),
                            tc.index_n_heads,
                            tc.hidden_size,
                        )?);
                    }
                }
            }
            match tc.ffn_layer_types[l] {
                FfnLayerType::None => {}
                FfnLayerType::Dense => {
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.w1"),
                        tc.intermediate_size,
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.w2"),
                        tc.hidden_size,
                        tc.intermediate_size,
                    )?);
                }
                FfnLayerType::Moe => {
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.gate"),
                        tc.n_routed_experts,
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.routed_expert_down_proj"),
                        tc.moe_latent_size,
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.routed_expert_up_proj"),
                        tc.hidden_size,
                        tc.moe_latent_size,
                    )?);
                    let shared_inter = self.resolve_shared_expert_intermediate(
                        &format!("{p}mlp.shared_experts.w1"),
                        tc,
                    )?;
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.shared_experts.w1"),
                        shared_inter,
                        tc.hidden_size,
                    )?);
                    push_unique(self.detect_linear_format(
                        &format!("{p}mlp.shared_experts.w2"),
                        tc.hidden_size,
                        shared_inter,
                    )?);
                }
            }
        }

        if include_mtp && self.has_mtp_weights() {
            let mtp = self
                .prefixes
                .mtp
                .as_deref()
                .unwrap_or("language_model.mtp.");
            push_unique(self.detect_linear_format(
                &format!("{mtp}eagle_linear"),
                tc.hidden_size,
                2 * tc.hidden_size,
            )?);
            let l0 = format!("{mtp}layers.0.");
            push_unique(self.detect_linear_format(
                &format!("{l0}self_attn.qkv_proj"),
                tc.full_attn_qkv_dim(),
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{l0}self_attn.o_proj"),
                tc.hidden_size,
                tc.full_attn_q_dim(),
            )?);
            if self.has_tensor(&format!("{l0}self_attn.indexer.wk.weight")) {
                let wq_b = format!("{l0}self_attn.indexer.wq_b");
                push_unique(self.detect_linear_format(
                    &wq_b,
                    tc.index_n_heads * tc.index_head_dim,
                    tc.hidden_size,
                )?);
                push_unique(self.detect_linear_format(
                    &format!("{l0}self_attn.indexer.wk"),
                    tc.index_head_dim,
                    tc.hidden_size,
                )?);
                push_unique(self.detect_linear_format(
                    &format!("{l0}self_attn.indexer.weights_proj"),
                    tc.index_n_heads,
                    tc.hidden_size,
                )?);
            }
            push_unique(self.detect_linear_format(
                &format!("{l0}mlp.gate"),
                tc.n_routed_experts,
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{l0}mlp.routed_expert_down_proj"),
                tc.moe_latent_size,
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{l0}mlp.routed_expert_up_proj"),
                tc.hidden_size,
                tc.moe_latent_size,
            )?);
            let mtp_shared_inter =
                self.resolve_shared_expert_intermediate(&format!("{l0}mlp.shared_experts.w1"), tc)?;
            push_unique(self.detect_linear_format(
                &format!("{l0}mlp.shared_experts.w1"),
                mtp_shared_inter,
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{l0}mlp.shared_experts.w2"),
                tc.hidden_size,
                mtp_shared_inter,
            )?);
        }

        if include_vision {
            if let Some(vcfg) = &cfg.vision_config {
                if self.has_vision_weights(cfg) {
                    push_unique(WeightFormat::Bf16);
                    push_unique(WeightFormat::F32);
                    if let Some(q0) =
                        self.vision_key("vision_tower.transformer.layers.0.attention.q_proj")
                    {
                        push_unique(self.detect_linear_format(
                            &q0,
                            vcfg.hidden_size,
                            vcfg.hidden_size,
                        )?);
                    }
                    if let Some(l1) = self.vision_key("multi_modal_projector.linear_1") {
                        push_unique(self.detect_linear_format(
                            &l1,
                            tc.hidden_size,
                            vcfg.hidden_size,
                        )?);
                    }
                }
            }
        }

        Ok((formats, embed_fmt))
    }

    /// Estimate non-expert trunk weight bytes (excluding routed experts, vision, and MTP)
    /// from headers alone (`0 B` payload reads), for `genie plan` and UMA budgeting.
    pub fn estimate_non_expert_trunk_bytes(&self) -> usize {
        let mut total = 0usize;
        for (name, meta) in &self.tensors {
            if name.contains(".switch_mlp.")
                || name.starts_with("vision_tower.")
                || name.starts_with("multi_modal_projector.")
                || name.starts_with("model.vision_tower.")
                || name.starts_with("model.multi_modal_projector.")
                || name.contains(".mtp.")
                || name.starts_with("mtp.")
            {
                continue;
            }
            total = total.saturating_add(meta.byte_len);
        }
        total
    }

    /// Estimate non-expert native MTP weight bytes (excluding routed experts
    /// `switch_mlp`) from headers alone (`0 B` payload reads), for upfront UMA
    /// budgeting prior to MoE slot pool sizing.
    pub fn estimate_mtp_non_expert_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|(name, _)| {
                (name.starts_with("mtp.") || name.contains(".mtp."))
                    && !name.contains(".switch_mlp.")
            })
            .map(|(_, m)| m.byte_len)
            .sum()
    }

    /// Estimate Pixtral vision + projector weight bytes from headers alone (`0 B` loaded for text-only).
    pub fn estimate_vision_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|(name, _)| {
                name.starts_with("vision_tower.")
                    || name.starts_with("multi_modal_projector.")
                    || name.starts_with("model.vision_tower.")
                    || name.starts_with("model.multi_modal_projector.")
            })
            .map(|(_, m)| m.byte_len)
            .sum()
    }
}

/// Inspect text trunk norms separately from Pixtral vision `attention_norm` and `ffn_norm`
/// weights using [`blocks::NormWeightCentering`] and [`blocks::norm_weight_centering_warning`].
///
/// Mistral 5 text norms are one-centered (`+0.0` load shift). Pixtral vision
/// `attention_norm` weights can exhibit near-zero learned scales (`mean ~ 0.05`)
/// while still being standard unshifted RMSNorm multipliers (`w * rms_norm(x)`),
/// so they are tracked separately from text trunk norms.
pub fn check_norm_centering_by_family(
    weights: &MistralLarge5Weights,
    cfg: &MistralLarge5Config,
) -> Result<NormCenteringReport, MistralLarge5WeightsError> {
    let tc = &cfg.text_config;
    let mut text_means = Vec::new();
    let sample_layers = tc.num_hidden_layers.min(4);
    for l in 0..sample_layers {
        let k = weights.text_key(&format!("layers.{l}.input_layernorm.weight"));
        if weights.has_tensor(&k) {
            let vals = weights.read_tensor_f32(&k)?;
            if !vals.is_empty() {
                let m = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64;
                text_means.push(m as f32);
            }
        }
    }
    let final_norm = weights.text_key("norm.weight");
    if weights.has_tensor(&final_norm) {
        let vals = weights.read_tensor_f32(&final_norm)?;
        if !vals.is_empty() {
            let m = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64;
            text_means.push(m as f32);
        }
    }

    let text_centering = NormWeightCentering::OneCentered;
    let mut warnings = Vec::new();
    if let Some(w) =
        norm_weight_centering_warning("mistral_large5.text", text_centering, &text_means)
    {
        eprintln!("{w}");
        warnings.push(w);
    }

    let mut vision_attn_means = Vec::new();
    let mut vision_ffn_means = Vec::new();
    let (vision_attention_centering, vision_ffn_centering) = if let Some(vcfg) = &cfg.vision_config
    {
        if weights.has_vision_weights(cfg) {
            let v_sample = vcfg.num_hidden_layers.min(4);
            for l in 0..v_sample {
                if let Some(ak) = weights.vision_key(&format!(
                    "vision_tower.transformer.layers.{l}.attention_norm.weight"
                )) {
                    if weights.has_tensor(&ak) {
                        let vals = weights.read_tensor_f32(&ak)?;
                        if !vals.is_empty() {
                            let m =
                                vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64;
                            vision_attn_means.push(m as f32);
                        }
                    }
                }
                if let Some(fk) = weights.vision_key(&format!(
                    "vision_tower.transformer.layers.{l}.ffn_norm.weight"
                )) {
                    if weights.has_tensor(&fk) {
                        let vals = weights.read_tensor_f32(&fk)?;
                        if !vals.is_empty() {
                            let m =
                                vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64;
                            vision_ffn_means.push(m as f32);
                        }
                    }
                }
            }
            // Pixtral RMSNorm uses direct multiplicative `w * rms_norm(x)` (`OneCentered`,
            // i.e. load_shift = 0.0); early vision encoder blocks intentionally train with
            // small positive weights (~0.03–0.18) growing monotonically with depth (~1.74 at
            // L29). Record both families' sampled means for auditability without false alerts.
            let attn_c = NormWeightCentering::OneCentered;
            let ffn_c = NormWeightCentering::OneCentered;
            (Some(attn_c), Some(ffn_c))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(NormCenteringReport {
        text_centering,
        text_sample_means: text_means,
        vision_attention_centering,
        vision_attention_sample_means: vision_attn_means,
        vision_ffn_centering,
        vision_ffn_sample_means: vision_ffn_means,
        warnings,
    })
}

/// Owned GPU 2D linear projection weight (`MXFP4`, affine `Q{4,5,6,8}G64`, `BF16`, `F32`, or GGML).
#[derive(Clone)]
pub enum GpuLinearWeight {
    Mxfp4 {
        packed: Buffer,
        scales: Buffer,
        out_features: usize,
        in_features: usize,
    },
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
    Ggml {
        format: GgmlWeightFormat,
        weight: Buffer,
        byte_offset: u64,
        byte_len: usize,
        out_features: usize,
        in_features: usize,
    },
}

impl GpuLinearWeight {
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Mxfp4 { out_features, .. }
            | Self::Affine { out_features, .. }
            | Self::Bf16 { out_features, .. }
            | Self::F32 { out_features, .. }
            | Self::Ggml { out_features, .. } => *out_features,
        }
    }

    pub const fn in_features(&self) -> usize {
        match self {
            Self::Mxfp4 { in_features, .. }
            | Self::Affine { in_features, .. }
            | Self::Bf16 { in_features, .. }
            | Self::F32 { in_features, .. }
            | Self::Ggml { in_features, .. } => *in_features,
        }
    }

    pub const fn is_ggml(&self) -> bool {
        matches!(self, Self::Ggml { .. })
    }

    pub const fn ggml_format(&self) -> Option<GgmlWeightFormat> {
        match self {
            Self::Ggml { format, .. } => Some(*format),
            _ => None,
        }
    }

    pub const fn format(&self) -> WeightFormat {
        match self {
            Self::Mxfp4 { .. } => WeightFormat::Mxfp4,
            Self::Affine { bits, .. } => match bits.try_weight_format() {
                Some(fmt) => fmt,
                None => panic!("Q3G64 dense 2D linear weights are unsupported"),
            },
            Self::Bf16 { .. } => WeightFormat::Bf16,
            Self::F32 { .. } => WeightFormat::F32,
            Self::Ggml { .. } => {
                panic!("format() is unsupported on GpuLinearWeight::Ggml; use ggml_format()")
            }
        }
    }

    pub fn as_linear_weight(&self) -> LinearWeight<'_> {
        match self {
            Self::Mxfp4 { packed, scales, .. } => LinearWeight::Mxfp4 { packed, scales },
            Self::Affine {
                bits: QuantBits::Q3,
                ..
            } => unreachable!("Q3G64 dense 2D linear weights are rejected at upload_linear"),
            Self::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q4G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q5G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q6G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q8G64 {
                packed,
                scales,
                biases,
            },
            Self::Bf16 { weight, .. } => LinearWeight::Bf16 { weight },
            Self::F32 { weight, .. } => LinearWeight::F32 { weight },
            Self::Ggml { .. } => {
                panic!("as_linear_weight() is unsupported on GpuLinearWeight::Ggml; dispatch via encode_gpu_linear")
            }
        }
    }

    /// Encode this linear weight onto `enc`, routing [`Self::Ggml`] through
    /// [`encode_ggml_linear`] and all other formats through [`encode_linear`].
    pub fn encode(
        &self,
        enc: &Encoder<'_>,
        params: LinearParams,
        input_f32: &Buffer,
        out_f32: &Buffer,
        lin_scratch: LinearScratch<'_>,
    ) -> Result<(), GpuError> {
        match self {
            Self::Ggml {
                format,
                weight,
                byte_offset,
                ..
            } => {
                let shape = GgmlLinearShape::new(
                    *format,
                    params.rows,
                    params.out_features,
                    params.in_features,
                )?;
                encode_ggml_linear(
                    enc,
                    shape,
                    input_f32,
                    GgmlWeight::new(*format, weight, *byte_offset),
                    out_f32,
                    GgmlLinearScratch {
                        x_half: lin_scratch.activation,
                        w_tiled: None,
                    },
                )?;
                Ok(())
            }
            _ => {
                encode_linear(
                    enc,
                    params,
                    input_f32,
                    self.as_linear_weight(),
                    out_f32,
                    lin_scratch,
                )?;
                Ok(())
            }
        }
    }

    pub fn as_embed_weight(&self) -> Result<EmbedWeight<'_>, MistralLarge5WeightsError> {
        match self {
            Self::Affine {
                bits: QuantBits::Q3,
                ..
            } => Err(MistralLarge5WeightsError::UnsupportedQuantization(
                "Q3G64 embed_tokens is unsupported".to_string(),
            )),
            Self::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => Ok(EmbedWeight::Q4G64 {
                packed,
                scales,
                biases,
            }),
            Self::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => Ok(EmbedWeight::Q5G64 {
                packed,
                scales,
                biases,
            }),
            Self::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => Ok(EmbedWeight::Q6G64 {
                packed,
                scales,
                biases,
            }),
            Self::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => Ok(EmbedWeight::Q8G64 {
                packed,
                scales,
                biases,
            }),
            Self::Bf16 { weight, .. } => Ok(EmbedWeight::Bf16 { table: weight }),
            Self::F32 { weight, .. } => Ok(EmbedWeight::F32 { table: weight }),
            Self::Ggml {
                format,
                weight,
                byte_offset,
                ..
            } => Ok(EmbedWeight::Ggml {
                format: *format,
                table: weight,
                table_offset_bytes: *byte_offset,
            }),
            Self::Mxfp4 { .. } => Err(MistralLarge5WeightsError::UnsupportedQuantization(
                "MXFP4 embed_tokens is unsupported".to_string(),
            )),
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        match self {
            Self::Mxfp4 { packed, scales, .. } => packed.len() + scales.len(),
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.len(),
            Self::Ggml { byte_len, .. } => *byte_len,
        }
    }
}

/// Persistent `#![forbid(unsafe_code)]` alignment-safe I/O transport handles
/// retained once on `MistralLarge5Model` for the lifetime of the loaded model
/// (zero per-layer / per-token thread-pool creation).
pub struct PersistentWeightTransport {
    aligned_transport: AnyIoTransport,
    pread_transport: PreadTransport,
    dma_fallback_to_pread: bool,
    pread_loaded_tensors: usize,
    dma_loaded_tensors: usize,
}

impl PersistentWeightTransport {
    pub fn open(
        device: &Device,
        weights: &MistralLarge5Weights,
    ) -> Result<Self, MistralLarge5WeightsError> {
        let shard_paths = weights.shard_paths();
        let pread_transport = PreadTransport::open(&shard_paths)?;
        let aligned_transport = AnyIoTransport::open_for_shared_stream(device, &shard_paths)?;
        Ok(Self {
            aligned_transport,
            pread_transport,
            dma_fallback_to_pread: false,
            pread_loaded_tensors: 0,
            dma_loaded_tensors: 0,
        })
    }

    pub const fn pread_loaded_tensors(&self) -> usize {
        self.pread_loaded_tensors
    }

    pub const fn dma_loaded_tensors(&self) -> usize {
        self.dma_loaded_tensors
    }

    pub fn transport_bytes_read(&self) -> u64 {
        self.aligned_transport
            .total_bytes_read()
            .saturating_add(self.pread_transport.total_bytes_read())
    }

    /// Apply fail-open `F_NOCACHE` hints across shard file descriptors when
    /// running in streamed MoE mode so cold expert reads bypass XNU's VFS
    /// Unified Buffer Cache (never call during full-resident sequential bulk load).
    pub fn set_nocache_hint(&self) {
        self.aligned_transport.set_nocache_hint();
        self.pread_transport.set_nocache_hint();
    }

    /// Stream one raw byte span directly into `dst` at `dst_offset` without intermediate copies.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_span_into(
        &mut self,
        weights: &MistralLarge5Weights,
        label: &str,
        shard_index: usize,
        file_offset: u64,
        byte_len: usize,
        dst: &Buffer,
        dst_offset: usize,
    ) -> Result<usize, MistralLarge5WeightsError> {
        let shard = &weights.shards[shard_index];
        let span = ShardReadSpan {
            shard_index,
            file_offset,
            byte_len,
            dst_offset,
        };
        let op = IoBatchOp { span, dst };
        if self.dma_fallback_to_pread
            || !shard.is_aligned_16
            || !file_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
            || !dst_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
        {
            self.pread_transport.load_batch_sync(&[op], None)?;
            self.pread_loaded_tensors += 1;
        } else {
            match self.aligned_transport.load_batch_sync(&[op], None) {
                Ok(()) => {
                    self.dma_loaded_tensors += 1;
                }
                Err(err) => {
                    eprintln!(
                        "genie: warning: mistral_large5: aligned I/O transfer failed for '{label}' ({err}); switching remaining uploads to PreadTransport"
                    );
                    self.dma_fallback_to_pread = true;
                    let retry = IoBatchOp { span, dst };
                    self.pread_transport.load_batch_sync(&[retry], None)?;
                    self.pread_loaded_tensors += 1;
                }
            }
        }
        Ok(byte_len)
    }

    /// Stream an entire contiguous MXFP4 expert bank (`0..bank.num_experts`) into an
    /// identity-capacity [`MoeLayerSlotPool`] in four bulk transfers (`w1.weight`,
    /// `w1.scales`, `w2.weight`, `w2.scales`) instead of `2 * num_experts` individual I/O
    /// command buffers, validating `UE8M0 != 0xFF` across all scale bytes.
    ///
    /// Returns `Ok(true)` when the bulk fast path ran, or `Ok(false)` when the bank/pool
    /// layout requires falling back to per-expert [`Self::stream_expert_into_slot`].
    pub fn stream_full_mxfp4_bank_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        if bank.format != ExpertBankFormat::Mxfp4
            || bank.num_experts == 0
            || pool.slot_count() < bank.num_experts
        {
            return Ok(false);
        }
        let n = bank.num_experts;
        let (w1_s, w1_off, w1_each) = bank.w1.weight_span(0);
        let Some((s1_s, s1_off, s1_each)) = bank.w1.scales_span(0) else {
            return Ok(false);
        };
        let (w2_s, w2_off, w2_each) = bank.w2.weight_span(0);
        let Some((s2_s, s2_off, s2_each)) = bank.w2.scales_span(0) else {
            return Ok(false);
        };
        let w1_total = n.checked_mul(w1_each).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors("w1 MXFP4 bank size overflow".to_string())
        })?;
        let s1_total = n.checked_mul(s1_each).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(
                "w1 MXFP4 scales size overflow".to_string(),
            )
        })?;
        let w2_total = n.checked_mul(w2_each).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors("w2 MXFP4 bank size overflow".to_string())
        })?;
        let s2_total = n.checked_mul(s2_each).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(
                "w2 MXFP4 scales size overflow".to_string(),
            )
        })?;

        // Verify slot pool is packed contiguously (`slot 1 offset == slot 0 byte length`).
        if n > 1 {
            let (
                MoeSlotWriteTarget::Mxfp4 {
                    packed_offset: w1_o0,
                    packed_bytes: w1_b0,
                    scales_offset: s1_o0,
                    scales_bytes: s1_b0,
                    ..
                },
                MoeSlotWriteTarget::Mxfp4 {
                    packed_offset: w1_o1,
                    scales_offset: s1_o1,
                    ..
                },
            ) = (pool.w1_slot_target(0)?, pool.w1_slot_target(1)?)
            else {
                return Ok(false);
            };
            if w1_o0 != 0
                || w1_b0 != w1_each
                || w1_o1 != w1_each
                || s1_o0 != 0
                || s1_b0 != s1_each
                || s1_o1 != s1_each
            {
                return Ok(false);
            }
            let (
                MoeSlotWriteTarget::Mxfp4 {
                    packed_offset: w2_o0,
                    packed_bytes: w2_b0,
                    scales_offset: s2_o0,
                    scales_bytes: s2_b0,
                    ..
                },
                MoeSlotWriteTarget::Mxfp4 {
                    packed_offset: w2_o1,
                    scales_offset: s2_o1,
                    ..
                },
            ) = (pool.w2_slot_target(0)?, pool.w2_slot_target(1)?)
            else {
                return Ok(false);
            };
            if w2_o0 != 0
                || w2_b0 != w2_each
                || w2_o1 != w2_each
                || s2_o0 != 0
                || s2_b0 != s2_each
                || s2_o1 != s2_each
            {
                return Ok(false);
            }
        }

        let s1_name = bank.w1.scales_name.as_deref().unwrap_or("w1.scales");
        let s2_name = bank.w2.scales_name.as_deref().unwrap_or("w2.scales");

        let (w1_packed_clone, w1_scales_clone) =
            if let MoeSlotWriteTarget::Mxfp4 { packed, scales, .. } = pool.w1_slot_target(0)? {
                if packed.len() < w1_total || scales.len() < s1_total {
                    return Ok(false);
                }
                (packed.clone(), scales.clone())
            } else {
                return Ok(false);
            };
        let (w2_packed_clone, w2_scales_clone) =
            if let MoeSlotWriteTarget::Mxfp4 { packed, scales, .. } = pool.w2_slot_target(0)? {
                if packed.len() < w2_total || scales.len() < s2_total {
                    return Ok(false);
                }
                (packed.clone(), scales.clone())
            } else {
                return Ok(false);
            };

        // Upload and validate both scale planes first so poisoned scales fail
        // before touching the large packed weight buffers.
        self.upload_span_into(
            weights,
            s1_name,
            s1_s,
            s1_off,
            s1_total,
            &w1_scales_clone,
            0,
        )?;
        validate_mxfp4_scales(s1_name, 0, &w1_scales_clone.as_bytes()[..s1_total])?;
        self.upload_span_into(
            weights,
            s2_name,
            s2_s,
            s2_off,
            s2_total,
            &w2_scales_clone,
            0,
        )?;
        validate_mxfp4_scales(s2_name, 0, &w2_scales_clone.as_bytes()[..s2_total])?;

        self.upload_span_into(
            weights,
            &bank.w1.weight_name,
            w1_s,
            w1_off,
            w1_total,
            &w1_packed_clone,
            0,
        )?;
        self.upload_span_into(
            weights,
            &bank.w2.weight_name,
            w2_s,
            w2_off,
            w2_total,
            &w2_packed_clone,
            0,
        )?;

        weights.cold_expert_bytes_read.fetch_add(
            (w1_total + s1_total + w2_total + s2_total) as u64,
            Ordering::Relaxed,
        );
        Ok(true)
    }

    /// Stream an entire contiguous native-BF16 affine expert bank (`0..bank.num_experts`,
    /// e.g. `Q3G64` with `BF16` scales and biases) into an identity-capacity [`MoeLayerSlotPool`]
    /// in six bulk transfers (`w1.{weight,scales,biases}`, `w2.{weight,scales,biases}`) with
    /// zero host dtype conversion.
    pub fn stream_full_affine_bf16_bank_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        let ExpertBankFormat::Affine {
            scale_dtype: Dtype::Bf16,
            ..
        } = bank.format
        else {
            return Ok(false);
        };
        if bank.num_experts == 0 || pool.slot_count() < bank.num_experts {
            return Ok(false);
        }
        let n = bank.num_experts;
        let (w1_s, w1_off, w1_each) = bank.w1.weight_span(0);
        let Some((s1_s, s1_off, s1_each)) = bank.w1.scales_span(0) else {
            return Ok(false);
        };
        let Some((b1_s, b1_off, b1_each)) = bank.w1.biases_span(0) else {
            return Ok(false);
        };
        let (w2_s, w2_off, w2_each) = bank.w2.weight_span(0);
        let Some((s2_s, s2_off, s2_each)) = bank.w2.scales_span(0) else {
            return Ok(false);
        };
        let Some((b2_s, b2_off, b2_each)) = bank.w2.biases_span(0) else {
            return Ok(false);
        };

        let overflow = || {
            MistralLarge5WeightsError::InvalidSafetensors(
                "affine BF16 expert bank size overflow".to_string(),
            )
        };
        let w1_total = n.checked_mul(w1_each).ok_or_else(overflow)?;
        let s1_total = n.checked_mul(s1_each).ok_or_else(overflow)?;
        let b1_total = n.checked_mul(b1_each).ok_or_else(overflow)?;
        let w2_total = n.checked_mul(w2_each).ok_or_else(overflow)?;
        let s2_total = n.checked_mul(s2_each).ok_or_else(overflow)?;
        let b2_total = n.checked_mul(b2_each).ok_or_else(overflow)?;

        if n > 1 {
            let (
                MoeSlotWriteTarget::Affine {
                    packed_offset: w1_o0,
                    packed_bytes: w1_b0,
                    scales_offset: s1_o0,
                    scales_bytes: s1_b0,
                    biases_offset: b1_o0,
                    biases_bytes: b1_b0,
                    ..
                },
                MoeSlotWriteTarget::Affine {
                    packed_offset: w1_o1,
                    scales_offset: s1_o1,
                    biases_offset: b1_o1,
                    ..
                },
            ) = (pool.w1_slot_target(0)?, pool.w1_slot_target(1)?)
            else {
                return Ok(false);
            };
            if w1_o0 != 0
                || w1_b0 != w1_each
                || w1_o1 != w1_each
                || s1_o0 != 0
                || s1_b0 != s1_each
                || s1_o1 != s1_each
                || b1_o0 != 0
                || b1_b0 != b1_each
                || b1_o1 != b1_each
            {
                return Ok(false);
            }
            let (
                MoeSlotWriteTarget::Affine {
                    packed_offset: w2_o0,
                    packed_bytes: w2_b0,
                    scales_offset: s2_o0,
                    scales_bytes: s2_b0,
                    biases_offset: b2_o0,
                    biases_bytes: b2_b0,
                    ..
                },
                MoeSlotWriteTarget::Affine {
                    packed_offset: w2_o1,
                    scales_offset: s2_o1,
                    biases_offset: b2_o1,
                    ..
                },
            ) = (pool.w2_slot_target(0)?, pool.w2_slot_target(1)?)
            else {
                return Ok(false);
            };
            if w2_o0 != 0
                || w2_b0 != w2_each
                || w2_o1 != w2_each
                || s2_o0 != 0
                || s2_b0 != s2_each
                || s2_o1 != s2_each
                || b2_o0 != 0
                || b2_b0 != b2_each
                || b2_o1 != b2_each
            {
                return Ok(false);
            }
        }

        let (w1_p, w1_s_buf, w1_b_buf) = match pool.w1_slot_target(0)? {
            MoeSlotWriteTarget::Affine {
                packed,
                scales,
                biases,
                ..
            } => {
                if packed.len() < w1_total || scales.len() < s1_total || biases.len() < b1_total {
                    return Ok(false);
                }
                (packed.clone(), scales.clone(), biases.clone())
            }
            _ => return Ok(false),
        };
        let (w2_p, w2_s_buf, w2_b_buf) = match pool.w2_slot_target(0)? {
            MoeSlotWriteTarget::Affine {
                packed,
                scales,
                biases,
                ..
            } => {
                if packed.len() < w2_total || scales.len() < s2_total || biases.len() < b2_total {
                    return Ok(false);
                }
                (packed.clone(), scales.clone(), biases.clone())
            }
            _ => return Ok(false),
        };

        let s1_name = bank.w1.scales_name.as_deref().unwrap_or("w1.scales");
        let b1_name = bank.w1.biases_name.as_deref().unwrap_or("w1.biases");
        let s2_name = bank.w2.scales_name.as_deref().unwrap_or("w2.scales");
        let b2_name = bank.w2.biases_name.as_deref().unwrap_or("w2.biases");
        self.upload_span_into(
            weights,
            &bank.w1.weight_name,
            w1_s,
            w1_off,
            w1_total,
            &w1_p,
            0,
        )?;
        self.upload_span_into(weights, s1_name, s1_s, s1_off, s1_total, &w1_s_buf, 0)?;
        self.upload_span_into(weights, b1_name, b1_s, b1_off, b1_total, &w1_b_buf, 0)?;
        self.upload_span_into(
            weights,
            &bank.w2.weight_name,
            w2_s,
            w2_off,
            w2_total,
            &w2_p,
            0,
        )?;
        self.upload_span_into(weights, s2_name, s2_s, s2_off, s2_total, &w2_s_buf, 0)?;
        self.upload_span_into(weights, b2_name, b2_s, b2_off, b2_total, &w2_b_buf, 0)?;

        weights.cold_expert_bytes_read.fetch_add(
            (w1_total + s1_total + b1_total + w2_total + s2_total + b2_total) as u64,
            Ordering::Relaxed,
        );
        Ok(true)
    }

    /// Bulk-stream an entire contiguous 2-matrix GGML expert bank (`up` + `down`) into an
    /// identity-capacity `SingleRaw` [`MoeLayerSlotPool`] when slot strides equal raw expert
    /// byte lengths (no 16B inter-slot padding). Returns `Ok(false)` when per-expert strided
    /// uploads are required.
    pub fn stream_full_ggml_bank_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        let ExpertBankFormat::Ggml { .. } = bank.format else {
            return Ok(false);
        };
        if bank.num_experts == 0 || pool.slot_count() < bank.num_experts {
            return Ok(false);
        }
        let n = bank.num_experts;
        let (up_s, up_off, up_each) = bank.w1.weight_span(0);
        let (dn_s, dn_off, dn_each) = bank.w2.weight_span(0);
        let (up_buf, dn_buf) = match pool.raw_single_buffers() {
            Ok((u, d)) => (u.clone(), d.clone()),
            Err(_) => return Ok(false),
        };
        let (up_stride, dn_stride) = match pool.precision() {
            MoeSlotPrecision::RawSplit {
                gate_stride: 0,
                up_stride,
                down_stride,
            } => (up_stride, down_stride),
            _ => return Ok(false),
        };
        if up_stride != up_each || dn_stride != dn_each {
            return Ok(false);
        }
        let up_total = n.checked_mul(up_each).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors("GGML up bank size overflow".into())
        })?;
        let dn_total = n.checked_mul(dn_each).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors("GGML down bank size overflow".into())
        })?;
        if up_buf.len() < up_total || dn_buf.len() < dn_total {
            return Ok(false);
        }
        self.upload_span_into(
            weights,
            &bank.w1.weight_name,
            up_s,
            up_off,
            up_total,
            &up_buf,
            0,
        )?;
        self.upload_span_into(
            weights,
            &bank.w2.weight_name,
            dn_s,
            dn_off,
            dn_total,
            &dn_buf,
            0,
        )?;
        weights
            .cold_expert_bytes_read
            .fetch_add((up_total + dn_total) as u64, Ordering::Relaxed);
        Ok(true)
    }

    /// Stream a wave of 2-matrix GGML `(expert_id, dst_slot)` misses directly into a
    /// `SingleRaw` [`MoeLayerSlotPool`] in one disk-sorted batch (`2 * loads.len()` spans).
    pub fn stream_ggml_wave_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        loads: &[(u32, u32)],
        pool: &mut MoeLayerSlotPool,
    ) -> Result<(), MistralLarge5WeightsError> {
        if loads.is_empty() {
            return Ok(());
        }
        let ExpertBankFormat::Ggml { .. } = bank.format else {
            for &(eid, slot) in loads {
                self.stream_expert_into_slot(weights, bank, eid as usize, pool, slot as usize)?;
            }
            return Ok(());
        };
        let (up_buf, dn_buf) = {
            let (u, d) = pool.raw_single_buffers()?;
            (u.clone(), d.clone())
        };
        let (up_stride, dn_stride) = match pool.precision() {
            MoeSlotPrecision::RawSplit {
                gate_stride: 0,
                up_stride,
                down_stride,
            } => (up_stride, down_stride),
            _ => {
                return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                    "GGML 2-matrix bank requires SingleRaw MoeLayerSlotPool".to_string(),
                ));
            }
        };
        let mut sorted: Vec<(usize, usize)> = loads
            .iter()
            .map(|&(eid, slot)| (eid as usize, slot as usize))
            .collect();
        for &(eid, slot) in &sorted {
            if eid >= bank.num_experts {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "expert_id {eid} >= num_experts {}",
                    bank.num_experts
                )));
            }
            if slot >= pool.slot_count() {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "slot {slot} >= slot_count {}",
                    pool.slot_count()
                )));
            }
        }
        sorted.sort_by_key(|&(eid, _)| {
            let (s, off, _) = bank.w1.weight_span(eid);
            (s, off)
        });
        let mut entries = Vec::with_capacity(sorted.len() * 2);
        for &(eid, slot) in &sorted {
            let (up_s, up_off, up_len) = bank.w1.weight_span(eid);
            let (dn_s, dn_off, dn_len) = bank.w2.weight_span(eid);
            entries.push((up_s, up_off, up_len, &up_buf, slot * up_stride));
            entries.push((dn_s, dn_off, dn_len, &dn_buf, slot * dn_stride));
        }
        let total_bytes = self.submit_io_batches(weights, &bank.layer_label, &entries)?;
        weights
            .cold_expert_bytes_read
            .fetch_add(total_bytes, Ordering::Relaxed);
        Ok(())
    }

    /// Bulk-stream an entire contiguous expert bank (`MXFP4`, native-`BF16` affine, or 2-matrix GGML)
    /// into an identity-capacity [`MoeLayerSlotPool`].
    pub fn stream_full_bank_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        match bank.format {
            ExpertBankFormat::Mxfp4 => self.stream_full_mxfp4_bank_into_pool(weights, bank, pool),
            ExpertBankFormat::Affine {
                scale_dtype: Dtype::Bf16,
                ..
            } => self.stream_full_affine_bf16_bank_into_pool(weights, bank, pool),
            ExpertBankFormat::Ggml { .. } => {
                self.stream_full_ggml_bank_into_pool(weights, bank, pool)
            }
            _ => Ok(false),
        }
    }

    /// Partition `(shard_index, file_offset, byte_len, dst, dst_offset)` spans into 16B-aligned
    /// hardware DMA vs `PreadTransport` batches and execute them synchronously with automatic
    /// DMA-to-pread fallback.
    fn submit_io_batches(
        &mut self,
        weights: &MistralLarge5Weights,
        layer_label: &str,
        entries: &[(usize, u64, usize, &Buffer, usize)],
    ) -> Result<u64, MistralLarge5WeightsError> {
        let mut aligned_ops: Vec<IoBatchOp<'_>> = Vec::with_capacity(entries.len());
        let mut pread_ops: Vec<IoBatchOp<'_>> = Vec::new();
        let mut total_bytes: u64 = 0;

        for &(shard_index, file_offset, byte_len, dst, dst_offset) in entries {
            total_bytes = total_bytes.saturating_add(byte_len as u64);
            let span = ShardReadSpan {
                shard_index,
                file_offset,
                byte_len,
                dst_offset,
            };
            let shard = &weights.shards[shard_index];
            let can_dma = !self.dma_fallback_to_pread
                && shard.is_aligned_16
                && file_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                && dst_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT);
            if can_dma {
                aligned_ops.push(IoBatchOp { span, dst });
            } else {
                pread_ops.push(IoBatchOp { span, dst });
            }
        }

        if !aligned_ops.is_empty() {
            let count = aligned_ops.len();
            match self.aligned_transport.load_batch_sync(&aligned_ops, None) {
                Ok(()) => {
                    self.dma_loaded_tensors += count;
                }
                Err(err) => {
                    eprintln!(
                        "genie: warning: mistral_large5: batched aligned I/O failed for '{layer_label}' ({err}); switching remaining uploads to PreadTransport"
                    );
                    self.dma_fallback_to_pread = true;
                    self.pread_transport.load_batch_sync(&aligned_ops, None)?;
                    self.pread_loaded_tensors += count;
                }
            }
        }
        if !pread_ops.is_empty() {
            let count = pread_ops.len();
            self.pread_transport.load_batch_sync(&pread_ops, None)?;
            self.pread_loaded_tensors += count;
        }
        Ok(total_bytes)
    }

    /// Stream an entire wave of `(expert_id, dst_slot)` misses into `pool` for either
    /// `MXFP4` or native-`BF16` affine (`Q3G64`) expert banks.
    pub fn stream_bank_wave_into_pool_cached(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        loads: &[(u32, u32)],
        pool: &mut MoeLayerSlotPool,
        validated_scales: Option<&mut [u64; 8]>,
    ) -> Result<(), MistralLarge5WeightsError> {
        match bank.format {
            ExpertBankFormat::Mxfp4 => self.stream_mxfp4_wave_into_pool_cached(
                weights,
                bank,
                loads,
                pool,
                validated_scales,
            ),
            ExpertBankFormat::Affine {
                scale_dtype: Dtype::Bf16,
                ..
            } => self.stream_affine_bf16_wave_into_pool(weights, bank, loads, pool),
            ExpertBankFormat::Ggml { .. } => {
                self.stream_ggml_wave_into_pool(weights, bank, loads, pool)
            }
            _ => {
                for &(eid, slot) in loads {
                    self.stream_expert_into_slot(weights, bank, eid as usize, pool, slot as usize)?;
                }
                Ok(())
            }
        }
    }

    /// Stream an entire wave of native-`BF16` affine (e.g. `Q3G64`) `(expert_id, dst_slot)`
    /// misses directly into `pool` in a single batched I/O submission (`6 * loads.len()` spans
    /// sorted by disk offset, zero per-expert `File::open` syscalls, and **zero host dtype
    /// conversion**).
    pub fn stream_affine_bf16_wave_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        loads: &[(u32, u32)],
        pool: &mut MoeLayerSlotPool,
    ) -> Result<(), MistralLarge5WeightsError> {
        if loads.is_empty() {
            return Ok(());
        }
        if !matches!(
            bank.format,
            ExpertBankFormat::Affine {
                scale_dtype: Dtype::Bf16,
                ..
            }
        ) {
            for &(eid, slot) in loads {
                self.stream_expert_into_slot(weights, bank, eid as usize, pool, slot as usize)?;
            }
            return Ok(());
        }

        let mut sorted: Vec<(usize, usize)> = loads
            .iter()
            .map(|&(eid, slot)| (eid as usize, slot as usize))
            .collect();
        for &(eid, slot) in &sorted {
            if eid >= bank.num_experts {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "expert_id {eid} >= num_experts {}",
                    bank.num_experts
                )));
            }
            if slot >= pool.slot_count() {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "slot {slot} >= slot_count {}",
                    pool.slot_count()
                )));
            }
        }
        sorted.sort_by_key(|&(eid, _)| {
            let (s, off, _) = bank.w1.weight_span(eid);
            (s, off)
        });

        let (w1_p_buf, w1_s_buf, w1_b_buf, w1_p_stride, w1_s_stride, w1_b_stride) =
            match pool.w1_slot_target(0)? {
                MoeSlotWriteTarget::Affine {
                    packed,
                    packed_bytes,
                    scales,
                    scales_bytes,
                    biases,
                    biases_bytes,
                    ..
                } => (
                    packed.clone(),
                    scales.clone(),
                    biases.clone(),
                    packed_bytes,
                    scales_bytes,
                    biases_bytes,
                ),
                _ => {
                    return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                        "Affine BF16 bank requires SingleAffine MoeLayerSlotPool".to_string(),
                    ));
                }
            };
        let (w2_p_buf, w2_s_buf, w2_b_buf, w2_p_stride, w2_s_stride, w2_b_stride) =
            match pool.w2_slot_target(0)? {
                MoeSlotWriteTarget::Affine {
                    packed,
                    packed_bytes,
                    scales,
                    scales_bytes,
                    biases,
                    biases_bytes,
                    ..
                } => (
                    packed.clone(),
                    scales.clone(),
                    biases.clone(),
                    packed_bytes,
                    scales_bytes,
                    biases_bytes,
                ),
                _ => {
                    return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                        "Affine BF16 bank requires SingleAffine MoeLayerSlotPool".to_string(),
                    ));
                }
            };

        let mut entries = Vec::with_capacity(sorted.len() * 6);
        for &(eid, slot) in &sorted {
            let (w1_s, w1_off, w1_len) = bank.w1.weight_span(eid);
            let (s1_s, s1_off, s1_len) = bank.w1.scales_span(eid).expect("affine w1 scales");
            let (b1_s, b1_off, b1_len) = bank.w1.biases_span(eid).expect("affine w1 biases");
            let (w2_s, w2_off, w2_len) = bank.w2.weight_span(eid);
            let (s2_s, s2_off, s2_len) = bank.w2.scales_span(eid).expect("affine w2 scales");
            let (b2_s, b2_off, b2_len) = bank.w2.biases_span(eid).expect("affine w2 biases");

            entries.extend_from_slice(&[
                (w1_s, w1_off, w1_len, &w1_p_buf, slot * w1_p_stride),
                (s1_s, s1_off, s1_len, &w1_s_buf, slot * w1_s_stride),
                (b1_s, b1_off, b1_len, &w1_b_buf, slot * w1_b_stride),
                (w2_s, w2_off, w2_len, &w2_p_buf, slot * w2_p_stride),
                (s2_s, s2_off, s2_len, &w2_s_buf, slot * w2_s_stride),
                (b2_s, b2_off, b2_len, &w2_b_buf, slot * w2_b_stride),
            ]);
        }

        let total_bytes = self.submit_io_batches(weights, &bank.layer_label, &entries)?;
        weights
            .cold_expert_bytes_read
            .fetch_add(total_bytes, Ordering::Relaxed);
        Ok(())
    }

    /// Stream an entire wave of MXFP4 `(expert_id, dst_slot)` misses into `pool` in a
    /// single batched I/O submission (`4 * loads.len()` spans sorted by disk offset, zero
    /// per-expert `File::open` syscalls, validating `UE8M0 != 0xFF` on every loaded scale plane).
    pub fn stream_mxfp4_wave_into_pool(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        loads: &[(u32, u32)],
        pool: &mut MoeLayerSlotPool,
    ) -> Result<(), MistralLarge5WeightsError> {
        self.stream_mxfp4_wave_into_pool_cached(weights, bank, loads, pool, None)
    }

    /// Batch-stream a wave of `(expert_id, dst_slot)` pairs into `pool`, inspecting
    /// `UE8M0 != 0xFF` scales directly via zero-copy `Buffer::as_bytes()` and skipping
    /// experts already validated in `validated_scales` (`[u64; 8]` 512-bit bitset).
    pub fn stream_mxfp4_wave_into_pool_cached(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        loads: &[(u32, u32)],
        pool: &mut MoeLayerSlotPool,
        validated_scales: Option<&mut [u64; 8]>,
    ) -> Result<(), MistralLarge5WeightsError> {
        if loads.is_empty() {
            return Ok(());
        }
        if bank.format != ExpertBankFormat::Mxfp4 {
            for &(eid, slot) in loads {
                self.stream_expert_into_slot(weights, bank, eid as usize, pool, slot as usize)?;
            }
            return Ok(());
        }

        // Sort by `(w1 shard, w1 file_offset)` for sequential NVMe read locality.
        let mut sorted: Vec<(usize, usize)> = loads
            .iter()
            .map(|&(eid, slot)| (eid as usize, slot as usize))
            .collect();
        // Note: `validated_scales` is a fixed 512-bit cache; banks with > 512
        // experts remain valid and simply re-validate experts with `eid >= 512`
        // on each wave.
        for &(eid, slot) in &sorted {
            if eid >= bank.num_experts {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "expert_id {eid} >= num_experts {}",
                    bank.num_experts
                )));
            }
            if slot >= pool.slot_count() {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "slot {slot} >= slot_count {}",
                    pool.slot_count()
                )));
            }
        }
        sorted.sort_by_key(|&(eid, _)| {
            let (s, off, _) = bank.w1.weight_span(eid);
            (s, off)
        });

        // Resolve the 4 backing GPU buffers once from slot 0.
        let (w1_packed_buf, w1_scales_buf, w1_p_stride, w1_s_stride) =
            match pool.w1_slot_target(0)? {
                MoeSlotWriteTarget::Mxfp4 {
                    packed,
                    packed_bytes,
                    scales,
                    scales_bytes,
                    ..
                } => (packed.clone(), scales.clone(), packed_bytes, scales_bytes),
                _ => {
                    return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                        "MXFP4 bank requires SingleMxfp4 MoeLayerSlotPool".to_string(),
                    ));
                }
            };
        let (w2_packed_buf, w2_scales_buf, w2_p_stride, w2_s_stride) =
            match pool.w2_slot_target(0)? {
                MoeSlotWriteTarget::Mxfp4 {
                    packed,
                    packed_bytes,
                    scales,
                    scales_bytes,
                    ..
                } => (packed.clone(), scales.clone(), packed_bytes, scales_bytes),
                _ => {
                    return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                        "MXFP4 bank requires SingleMxfp4 MoeLayerSlotPool".to_string(),
                    ));
                }
            };

        let mut entries = Vec::with_capacity(sorted.len() * 4);
        for &(eid, slot) in &sorted {
            let (w1_s, w1_off, w1_len) = bank.w1.weight_span(eid);
            let (s1_s, s1_off, s1_len) = bank.w1.scales_span(eid).expect("mxfp4 w1 scales");
            let (w2_s, w2_off, w2_len) = bank.w2.weight_span(eid);
            let (s2_s, s2_off, s2_len) = bank.w2.scales_span(eid).expect("mxfp4 w2 scales");

            entries.extend_from_slice(&[
                (w1_s, w1_off, w1_len, &w1_packed_buf, slot * w1_p_stride),
                (s1_s, s1_off, s1_len, &w1_scales_buf, slot * w1_s_stride),
                (w2_s, w2_off, w2_len, &w2_packed_buf, slot * w2_p_stride),
                (s2_s, s2_off, s2_len, &w2_scales_buf, slot * w2_s_stride),
            ]);
        }
        let total_bytes = self.submit_io_batches(weights, &bank.layer_label, &entries)?;

        // Validate `UE8M0 != 0xFF` directly from the shared UMA scale buffers
        // via zero-copy `as_bytes()` (skipping experts already verified in the
        // layer's 512-bit `validated_scales` bitset).
        let s1_name = bank.w1.scales_name.as_deref().unwrap_or("w1.scales");
        let s2_name = bank.w2.scales_name.as_deref().unwrap_or("w2.scales");
        let s1_all = w1_scales_buf.as_bytes();
        let s2_all = w2_scales_buf.as_bytes();
        let mut bitset = validated_scales;
        for &(eid, slot) in &sorted {
            let already_valid = if let Some(ref bits) = bitset {
                eid < 512 && ((bits[eid >> 6] >> (eid & 63)) & 1) != 0
            } else {
                false
            };
            if already_valid {
                continue;
            }
            let s1_off = slot.checked_mul(w1_s_stride).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "w1 scale offset overflow for slot {slot} (stride {w1_s_stride})"
                ))
            })?;
            let s1_end = s1_off.checked_add(w1_s_stride).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "w1 scale end overflow for slot {slot} (stride {w1_s_stride})"
                ))
            })?;
            let s1_raw = s1_all.get(s1_off..s1_end).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "w1 scale buffer too small for slot {slot} (need {s1_end}, len {})",
                    s1_all.len()
                ))
            })?;
            validate_mxfp4_scales(s1_name, eid, s1_raw)?;
            let s2_off = slot.checked_mul(w2_s_stride).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "w2 scale offset overflow for slot {slot} (stride {w2_s_stride})"
                ))
            })?;
            let s2_end = s2_off.checked_add(w2_s_stride).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "w2 scale end overflow for slot {slot} (stride {w2_s_stride})"
                ))
            })?;
            let s2_raw = s2_all.get(s2_off..s2_end).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "w2 scale buffer too small for slot {slot} (need {s2_end}, len {})",
                    s2_all.len()
                ))
            })?;
            validate_mxfp4_scales(s2_name, eid, s2_raw)?;
            if let Some(ref mut bits) = bitset {
                if eid < 512 {
                    bits[eid >> 6] |= 1u64 << (eid & 63);
                }
            }
        }

        weights
            .cold_expert_bytes_read
            .fetch_add(total_bytes, Ordering::Relaxed);
        Ok(())
    }

    /// Stream one routed expert (`expert_id`) from `bank` directly into `pool` slot `slot`,
    /// validating `UE8M0 != 0xFF` on MXFP4 scale planes.
    pub fn stream_expert_into_slot(
        &mut self,
        weights: &MistralLarge5Weights,
        bank: &ExpertBankSpans,
        expert_id: usize,
        pool: &mut MoeLayerSlotPool,
        slot: usize,
    ) -> Result<(), MistralLarge5WeightsError> {
        if expert_id >= bank.num_experts {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "expert_id {expert_id} >= num_experts {}",
                bank.num_experts
            )));
        }
        match bank.format {
            ExpertBankFormat::Mxfp4 => {
                // Direct aligned I/O into the single-matrix MXFP4 pool slots.
                let (w1_s, w1_off, w1_len) = bank.w1.weight_span(expert_id);
                let (s1_s, s1_off, s1_len) =
                    bank.w1.scales_span(expert_id).expect("mxfp4 w1 scales");
                let (w2_s, w2_off, w2_len) = bank.w2.weight_span(expert_id);
                let (s2_s, s2_off, s2_len) =
                    bank.w2.scales_span(expert_id).expect("mxfp4 w2 scales");

                let s1_bytes = weights.read_file_span(s1_s, s1_off, s1_len)?;
                validate_mxfp4_scales(
                    bank.w1.scales_name.as_deref().unwrap_or("w1.scales"),
                    expert_id,
                    &s1_bytes,
                )?;
                let s2_bytes = weights.read_file_span(s2_s, s2_off, s2_len)?;
                validate_mxfp4_scales(
                    bank.w2.scales_name.as_deref().unwrap_or("w2.scales"),
                    expert_id,
                    &s2_bytes,
                )?;

                if let MoeSlotWriteTarget::Mxfp4 {
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    ..
                } = pool.w1_slot_target(slot)?
                {
                    let packed_clone = packed.clone();
                    let scales_clone = scales.clone();
                    self.upload_span_into(
                        weights,
                        &bank.w1.weight_name,
                        w1_s,
                        w1_off,
                        w1_len,
                        &packed_clone,
                        packed_offset,
                    )?;
                    let mut scales_mut = scales_clone;
                    scales_mut.write_range(scales_offset, &s1_bytes)?;
                } else {
                    return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                        "MXFP4 bank requires SingleMxfp4 MoeLayerSlotPool".to_string(),
                    ));
                }

                if let MoeSlotWriteTarget::Mxfp4 {
                    packed,
                    packed_offset,
                    scales,
                    scales_offset,
                    ..
                } = pool.w2_slot_target(slot)?
                {
                    let packed_clone = packed.clone();
                    let scales_clone = scales.clone();
                    self.upload_span_into(
                        weights,
                        &bank.w2.weight_name,
                        w2_s,
                        w2_off,
                        w2_len,
                        &packed_clone,
                        packed_offset,
                    )?;
                    let mut scales_mut = scales_clone;
                    scales_mut.write_range(scales_offset, &s2_bytes)?;
                } else {
                    return Err(MistralLarge5WeightsError::UnsupportedQuantization(
                        "MXFP4 bank requires SingleMxfp4 MoeLayerSlotPool".to_string(),
                    ));
                }
                weights.cold_expert_bytes_read.fetch_add(
                    (w1_len + s1_len + w2_len + s2_len) as u64,
                    Ordering::Relaxed,
                );
                Ok(())
            }
            ExpertBankFormat::Affine {
                scale_dtype: Dtype::Bf16,
                ..
            } => self.stream_affine_bf16_wave_into_pool(
                weights,
                bank,
                &[(expert_id as u32, slot as u32)],
                pool,
            ),
            ExpertBankFormat::Affine { scale_dtype, .. } => {
                // SLOW PATH (F16/F32 scale/bias affine routed experts): convert scale/bias
                // planes to BF16 per expert slot on host.
                let (w1_p, s1_raw, b1_raw) =
                    weights.read_expert_projection_bytes(bank, true, expert_id)?;
                let (w2_p, s2_raw, b2_raw) =
                    weights.read_expert_projection_bytes(bank, false, expert_id)?;
                let s1 = convert_meta_bytes_to_bf16(scale_dtype, s1_raw.as_deref().unwrap_or(&[]))?;
                let b1 = convert_meta_bytes_to_bf16(scale_dtype, b1_raw.as_deref().unwrap_or(&[]))?;
                let s2 = convert_meta_bytes_to_bf16(scale_dtype, s2_raw.as_deref().unwrap_or(&[]))?;
                let b2 = convert_meta_bytes_to_bf16(scale_dtype, b2_raw.as_deref().unwrap_or(&[]))?;
                pool.write_w1_slot_bytes(slot, &w1_p, Some((&s1, &b1)))?;
                pool.write_w2_slot_bytes(slot, &w2_p, Some((&s2, &b2)))?;
                Ok(())
            }
            ExpertBankFormat::Bf16 | ExpertBankFormat::F32 => {
                // SLOW PATH (dense BF16/F32 routed experts): host read into slot pool.
                let (w1, _, _) = weights.read_expert_projection_bytes(bank, true, expert_id)?;
                let (w2, _, _) = weights.read_expert_projection_bytes(bank, false, expert_id)?;
                pool.write_w1_slot_bytes(slot, &w1, None)?;
                pool.write_w2_slot_bytes(slot, &w2, None)?;
                Ok(())
            }
            ExpertBankFormat::Ggml { .. } => self.stream_ggml_wave_into_pool(
                weights,
                bank,
                &[(expert_id as u32, slot as u32)],
                pool,
            ),
        }
    }
}

enum TransportHandle<'a> {
    Owned(PersistentWeightTransport),
    Borrowed(&'a mut PersistentWeightTransport),
}

impl TransportHandle<'_> {
    fn as_ref(&self) -> &PersistentWeightTransport {
        match self {
            Self::Owned(t) => t,
            Self::Borrowed(t) => t,
        }
    }

    fn as_mut(&mut self) -> &mut PersistentWeightTransport {
        match self {
            Self::Owned(t) => t,
            Self::Borrowed(t) => t,
        }
    }
}

/// Alignment-safe `#![forbid(unsafe_code)]` GPU weight uploader backed by
/// [`PersistentWeightTransport`] (`AnyIoTransport` hardware `MTLIOCommandQueue` DMA on
/// 16B-aligned shards + `PreadTransport` on unaligned shards, zero whole-shard `mmap`
/// double-residency).
pub struct MappedMistralLarge5Weights<'a> {
    device: &'a Device,
    weights: &'a MistralLarge5Weights,
    transport: TransportHandle<'a>,
    uploaded_bytes: usize,
}

impl<'a> MappedMistralLarge5Weights<'a> {
    pub fn open(
        device: &'a Device,
        weights: &'a MistralLarge5Weights,
    ) -> Result<Self, MistralLarge5WeightsError> {
        let transport = PersistentWeightTransport::open(device, weights)?;
        Ok(Self {
            device,
            weights,
            transport: TransportHandle::Owned(transport),
            uploaded_bytes: 0,
        })
    }

    /// Borrow an existing [`PersistentWeightTransport`] without spawning any new I/O threads.
    pub fn with_transport(
        device: &'a Device,
        weights: &'a MistralLarge5Weights,
        transport: &'a mut PersistentWeightTransport,
    ) -> Self {
        Self {
            device,
            weights,
            transport: TransportHandle::Borrowed(transport),
            uploaded_bytes: 0,
        }
    }

    pub const fn uploaded_bytes(&self) -> usize {
        self.uploaded_bytes
    }

    pub fn pread_loaded_tensors(&self) -> usize {
        self.transport.as_ref().pread_loaded_tensors()
    }

    pub fn dma_loaded_tensors(&self) -> usize {
        self.transport.as_ref().dma_loaded_tensors()
    }

    pub fn transport_bytes_read(&self) -> u64 {
        self.transport.as_ref().transport_bytes_read()
    }

    /// Stream one raw byte span directly into `dst` at `dst_offset` without intermediate copies.
    pub fn upload_span_into(
        &mut self,
        label: &str,
        shard_index: usize,
        file_offset: u64,
        byte_len: usize,
        dst: &Buffer,
        dst_offset: usize,
    ) -> Result<usize, MistralLarge5WeightsError> {
        self.transport.as_mut().upload_span_into(
            self.weights,
            label,
            shard_index,
            file_offset,
            byte_len,
            dst,
            dst_offset,
        )
    }

    /// Upload a raw tensor directly into a fresh 16B-aligned Metal [`Buffer`].
    pub fn upload_raw_tensor(&mut self, name: &str) -> Result<Buffer, MistralLarge5WeightsError> {
        let meta = self.weights.tensor(name)?;
        let buf = self.device.buffer(meta.byte_len)?;
        self.upload_span_into(
            name,
            meta.shard_index,
            meta.file_offset,
            meta.byte_len,
            &buf,
            0,
        )?;
        self.uploaded_bytes += buf.len();
        Ok(buf)
    }

    /// Upload a 1D or ND floating-point tensor (`BF16`/`F16`/`F32`) converted to `F32` on GPU.
    pub fn upload_f32_tensor(
        &mut self,
        name: &str,
        expected_len: usize,
    ) -> Result<Buffer, MistralLarge5WeightsError> {
        let vals = self.weights.read_tensor_f32(name)?;
        if vals.len() != expected_len {
            return Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: name.to_string(),
                expected: format!("[{expected_len}]"),
                actual: vec![vals.len()],
            });
        }
        let buf = self.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?;
        self.uploaded_bytes += buf.len();
        Ok(buf)
    }

    /// Upload a 1D norm weight tensor to `F32` on GPU, applying `centering.load_shift()`.
    pub fn upload_norm_f32(
        &mut self,
        name: &str,
        expected_len: usize,
        centering: NormWeightCentering,
    ) -> Result<Buffer, MistralLarge5WeightsError> {
        let mut vals = self.weights.read_tensor_f32(name)?;
        if vals.len() != expected_len {
            return Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: name.to_string(),
                expected: format!("[{expected_len}]"),
                actual: vec![vals.len()],
            });
        }
        let shift = centering.load_shift();
        if shift != 0.0 {
            for v in &mut vals {
                *v += shift;
            }
        }
        let buf = self.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?;
        self.uploaded_bytes += buf.len();
        Ok(buf)
    }

    fn upload_metadata_bf16(&mut self, name: &str) -> Result<Buffer, MistralLarge5WeightsError> {
        let meta = self.weights.tensor(name)?;
        if meta.dtype == Dtype::Bf16 {
            self.upload_raw_tensor(name)
        } else {
            let vals = self.weights.read_tensor_f32(name)?;
            let mut bf16_bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            let buf = self.device.buffer_from_bytes(&bf16_bytes)?;
            self.uploaded_bytes += buf.len();
            // Host dtype conversion; do not classify as a pread transport load.
            Ok(buf)
        }
    }

    /// Upload one 2D linear projection (`MXFP4`, affine `Q{4,5,6,8}G64`, `BF16`, or `F32`).
    pub fn upload_linear(
        &mut self,
        stem: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<GpuLinearWeight, MistralLarge5WeightsError> {
        let fmt = self
            .weights
            .detect_linear_format(stem, out_features, in_features)?;
        let weight_key = format!("{stem}.weight");
        match fmt {
            WeightFormat::Mxfp4 => {
                let scales_key = format!("{stem}.scales");
                let scale_bytes = self.weights.read_tensor_bytes(&scales_key)?;
                validate_mxfp4_scales(&scales_key, 0, &scale_bytes)?;
                let packed = self.upload_raw_tensor(&weight_key)?;
                let scales = self.device.buffer_from_bytes(&scale_bytes)?;
                self.uploaded_bytes += scales.len();
                Ok(GpuLinearWeight::Mxfp4 {
                    packed,
                    scales,
                    out_features,
                    in_features,
                })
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
                let packed = self.upload_raw_tensor(&weight_key)?;
                let scales = self.upload_metadata_bf16(&format!("{stem}.scales"))?;
                let biases = self.upload_metadata_bf16(&format!("{stem}.biases"))?;
                Ok(GpuLinearWeight::Affine {
                    bits,
                    packed,
                    scales,
                    biases,
                    out_features,
                    in_features,
                })
            }
            WeightFormat::Bf16 => {
                let weight = self.upload_raw_tensor(&weight_key)?;
                Ok(GpuLinearWeight::Bf16 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            WeightFormat::F32 => {
                let weight = self.upload_raw_tensor(&weight_key)?;
                Ok(GpuLinearWeight::F32 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            other => Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
                "unsupported linear format {other:?} for '{stem}'"
            ))),
        }
    }

    /// Stream one routed expert (`expert_id`) from `bank` directly into `pool` slot `slot`,
    /// validating `UE8M0 != 0xFF` on MXFP4 scale planes.
    pub fn stream_expert_into_slot(
        &mut self,
        bank: &ExpertBankSpans,
        expert_id: usize,
        pool: &mut MoeLayerSlotPool,
        slot: usize,
    ) -> Result<(), MistralLarge5WeightsError> {
        self.transport
            .as_mut()
            .stream_expert_into_slot(self.weights, bank, expert_id, pool, slot)
    }

    /// Bulk-stream an entire contiguous MXFP4 expert bank into an identity slot pool.
    pub fn stream_full_mxfp4_bank_into_pool(
        &mut self,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        self.transport
            .as_mut()
            .stream_full_mxfp4_bank_into_pool(self.weights, bank, pool)
    }

    /// Bulk-stream an entire contiguous native-`BF16` affine expert bank into an identity slot pool.
    pub fn stream_full_affine_bf16_bank_into_pool(
        &mut self,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        self.transport
            .as_mut()
            .stream_full_affine_bf16_bank_into_pool(self.weights, bank, pool)
    }

    /// Bulk-stream an entire contiguous expert bank (`MXFP4` or native-`BF16` affine)
    /// into an identity slot pool.
    pub fn stream_full_bank_into_pool(
        &mut self,
        bank: &ExpertBankSpans,
        pool: &mut MoeLayerSlotPool,
    ) -> Result<bool, MistralLarge5WeightsError> {
        self.transport
            .as_mut()
            .stream_full_bank_into_pool(self.weights, bank, pool)
    }
}

fn convert_meta_bytes_to_bf16(
    dtype: Dtype,
    raw: &[u8],
) -> Result<Vec<u8>, MistralLarge5WeightsError> {
    if dtype == Dtype::Bf16 {
        return Ok(raw.to_vec());
    }
    let vals = decode_bytes_to_f32(dtype, raw)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    Ok(out)
}

/// Reject any `UE8M0 == 0xFF` (NaN) scale byte in an MXFP4 scale plane.
pub fn validate_mxfp4_scales(
    tensor: &str,
    expert_id: usize,
    scales: &[u8],
) -> Result<(), MistralLarge5WeightsError> {
    if let Some(offset) = scales.iter().position(|&b| b == 0xFF) {
        return Err(MistralLarge5WeightsError::InvalidMxfp4Scale {
            tensor: tensor.to_string(),
            expert_id,
            offset,
        });
    }
    Ok(())
}

fn parse_safetensors_header(
    path: &Path,
    shard_index: usize,
) -> Result<(ShardInfo, Vec<TensorMeta>, Vec<u8>), MistralLarge5WeightsError> {
    let mut file = File::open(path).map_err(|source| MistralLarge5WeightsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "shard '{}' is too short ({file_len} bytes)",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "shard '{}' has invalid header length {header_len}",
            path.display()
        )));
    }
    let data_base = 8u64.checked_add(header_len as u64).ok_or_else(|| {
        MistralLarge5WeightsError::InvalidSafetensors("header length overflow".into())
    })?;
    if data_base > file_len {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "shard '{}' header extends past EOF ({data_base} > {file_len})",
            path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let header_val: HashMap<String, JsonValue> =
        serde_json::from_slice(&header_bytes).map_err(|source| {
            MistralLarge5WeightsError::Json {
                path: path.to_path_buf(),
                source,
            }
        })?;

    let mut entries = Vec::with_capacity(header_val.len());
    for (name, val) in header_val {
        if name == "__metadata__" {
            continue;
        }
        let obj = val.as_object().ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' header entry must be a JSON object"
            ))
        })?;
        let dtype_str = obj
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "tensor '{name}' missing dtype"
                ))
            })?;
        let dtype = Dtype::from_safetensors_str(dtype_str)?;
        let shape_arr = obj
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "tensor '{name}' missing shape"
                ))
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elems = 1usize;
        for d in shape_arr {
            let dim = d.as_u64().ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "tensor '{name}' shape dimension must be non-negative integer"
                ))
            })? as usize;
            elems = elems.checked_mul(dim).ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "tensor '{name}' element count overflow"
                ))
            })?;
            shape.push(dim);
        }
        let offsets = obj
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "tensor '{name}' missing data_offsets"
                ))
            })?;
        if offsets.len() != 2 {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' data_offsets must have length 2"
            )));
        }
        let start = offsets[0].as_u64().ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' invalid data_offsets[0]"
            ))
        })?;
        let end = offsets[1].as_u64().ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' invalid data_offsets[1]"
            ))
        })?;
        if end < start {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' has inverted data_offsets [{start}, {end}]"
            )));
        }
        let byte_len = (end - start) as usize;
        let expected_bytes = elems.checked_mul(dtype.item_bytes()).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' byte length overflow"
            ))
        })?;
        if byte_len != expected_bytes {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' byte_len {byte_len} != expected {expected_bytes}"
            )));
        }
        let file_offset = data_base.checked_add(start).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors("file_offset overflow".into())
        })?;
        let abs_end = data_base.checked_add(end).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors("file_end overflow".into())
        })?;
        if abs_end > file_len {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' extends past EOF ({abs_end} > {file_len})"
            )));
        }
        entries.push(TensorMeta {
            name,
            shard_index,
            dtype,
            shape,
            file_offset,
            byte_len,
        });
    }

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.safetensors")
        .to_string();
    let info = ShardInfo {
        path: path.to_path_buf(),
        file_name,
        file_len,
        data_base,
        is_aligned_16: data_base.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64),
    };
    Ok((info, entries, header_bytes))
}

fn detect_prefixes(
    tensors: &BTreeMap<String, TensorMeta>,
) -> Result<TensorPrefixes, MistralLarge5WeightsError> {
    let (text_model, lm_head) = if tensors.contains_key("language_model.model.embed_tokens.weight")
    {
        (
            "language_model.model.".to_string(),
            if tensors.contains_key("language_model.lm_head.weight") {
                "language_model.".to_string()
            } else {
                String::new()
            },
        )
    } else if tensors.contains_key("model.embed_tokens.weight") {
        ("model.".to_string(), String::new())
    } else {
        return Err(MistralLarge5WeightsError::MissingTensor(
            "language_model.model.embed_tokens.weight".to_string(),
        ));
    };

    let mtp = if tensors.contains_key("language_model.mtp.eagle_linear.weight") {
        Some("language_model.mtp.".to_string())
    } else if tensors.contains_key("mtp.eagle_linear.weight") {
        Some("mtp.".to_string())
    } else {
        None
    };

    let vision_root = if tensors.contains_key("vision_tower.patch_conv.weight") {
        Some(String::new())
    } else if tensors.contains_key("model.vision_tower.patch_conv.weight") {
        Some("model.".to_string())
    } else {
        None
    };

    Ok(TensorPrefixes {
        text_model,
        lm_head,
        mtp,
        vision_root,
    })
}

// ---------------------------------------------------------------------------
// Scalar & Dequantization Helpers (pure safe Rust)
// ---------------------------------------------------------------------------

pub use blocks::bf16_to_f32;

#[inline]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        let mant = bits & 0x007F_FFFF;
        return ((bits >> 16) | u32::from(mant != 0)) as u16;
    }
    let rounding = 0x7FFF_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

#[inline]
pub fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        let sig = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let round_up = (sig & mask) > half || ((sig & mask) == half && ((sig >> shift) & 1) != 0);
        return sign | ((sig >> shift) as u16).wrapping_add(u16::from(round_up));
    }
    let f16_exp = (unbiased + 15) as u32;
    let rounding = 0x0FFF_u32 + ((mant >> 13) & 1);
    let rounded = mant.wrapping_add(rounding);
    if rounded >= 0x0080_0000 {
        let next_exp = f16_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp << 10) as u16);
    }
    sign | ((f16_exp << 10) as u16) | ((rounded >> 13) as u16)
}

pub fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_bytes_to_f32(
    dtype: Dtype,
    raw: &[u8],
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    match dtype {
        Dtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(
                    "F32 buffer length not divisible by 4".into(),
                ));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        Dtype::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(
                    "BF16 buffer length not divisible by 2".into(),
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        Dtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(
                    "F16 buffer length not divisible by 2".into(),
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        other => Err(MistralLarge5WeightsError::UnsupportedDtype(format!(
            "cannot decode {other:?} as float"
        ))),
    }
}

/// Dequantize a group-64 MLX affine matrix `[out_features, in_features]` into host FP32.
pub fn dequantize_affine_g64_to_f32(
    bits: QuantBits,
    packed_bytes: &[u8],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    if !in_features.is_multiple_of(QUANT_GROUP_64) {
        return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
            "affine G64 in_features ({in_features}) must be divisible by {QUANT_GROUP_64}"
        )));
    }
    let groups = in_features / QUANT_GROUP_64;
    let b = bits.bits() as usize;
    let mask = (1u64 << b) - 1;
    let words_per_row = bits.packed_words_per_row(in_features);
    if packed_bytes.len() != out_features * words_per_row * 4
        || scales.len() != out_features * groups
        || biases.len() != out_features * groups
    {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(
            "affine G64 dequantization buffer length mismatch".into(),
        ));
    }
    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let row_bytes = &packed_bytes[r * words_per_row * 4..(r + 1) * words_per_row * 4];
        for g in 0..groups {
            let s = scales[r * groups + g];
            let bias = biases[r * groups + g];
            let c0 = g * QUANT_GROUP_64;
            for i in 0..QUANT_GROUP_64 {
                let bit_pos = (c0 + i) * b;
                let byte_idx = bit_pos / 8;
                let bit_shift = bit_pos % 8;
                let mut acc = 0u64;
                for k in 0..3 {
                    if let Some(&byte) = row_bytes.get(byte_idx + k) {
                        acc |= u64::from(byte) << (k * 8);
                    }
                }
                let q = ((acc >> bit_shift) & mask) as f32;
                out[r * in_features + c0 + i] = q * s + bias;
            }
        }
    }
    Ok(out)
}

/// Dequantize an OCP `MXFP4` matrix `[out_features, in_features]` (`E2M1` nibbles +
/// per-32 `UE8M0` scales) into host FP32, rejecting `UE8M0 == 0xFF`.
pub fn dequantize_mxfp4_to_f32(
    packed_bytes: &[u8],
    scale_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    if !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
            "MXFP4 in_features ({in_features}) must be divisible by {MXFP4_GROUP_SIZE}"
        )));
    }
    let groups = in_features / MXFP4_GROUP_SIZE;
    let row_packed = in_features / 2;
    if packed_bytes.len() != out_features * row_packed || scale_bytes.len() != out_features * groups
    {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(
            "MXFP4 dequantization buffer length mismatch".into(),
        ));
    }
    validate_mxfp4_scales("mxfp4_dequant", 0, scale_bytes)?;
    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let w_row = &packed_bytes[r * row_packed..(r + 1) * row_packed];
        let s_row = &scale_bytes[r * groups..(r + 1) * groups];
        for (g, &e) in s_row.iter().enumerate() {
            let scale = ue8m0_to_f64(e);
            let k0 = g * MXFP4_GROUP_SIZE;
            let b0 = g * 16;
            for b in 0..16 {
                let byte = w_row[b0 + b];
                out[r * in_features + k0 + 2 * b] = (fp4_e2m1_to_f64(byte & 0x0F) * scale) as f32;
                out[r * in_features + k0 + 2 * b + 1] = (fp4_e2m1_to_f64(byte >> 4) * scale) as f32;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// GGUF v3 Backbone Loader, Pre-Baked Inverters, & Norm Validation Gates
// ---------------------------------------------------------------------------

/// Version tag for Cold Tier / hotset GGUF weight identity digests.
const GGUF_WEIGHT_IDENTITY_VERSION: &str = "genie.mistral_large5-gguf-weight-identity/1";
/// Byte sample width read from head and tail of each shard/mmproj for `weight_identity()`.
const GGUF_IDENTITY_SAMPLE_BYTES: usize = 4096;

/// Saturating logit magnitude for inverting pre-baked `hc_*` sigmoid endpoints (`0.0` / `1.0`).
///
/// `1 / (1 + exp(+104.0f32)) == +0.0f32` exact and `1 / (1 + exp(-104.0f32)) == 1.0f32` exact
/// without `NaN` or `inf` in FP32 Metal shaders.
pub const PREBAKED_SIGMOID_SATURATION_LOGIT: f32 = 104.0;

/// Map a dense GGML weight dtype to [`GgmlWeightFormat`] (all 16 supported dense formats).
pub const fn ggml_type_to_weight_format(ty: GgmlType) -> Option<GgmlWeightFormat> {
    match ty {
        GgmlType::Q8_0 => Some(GgmlWeightFormat::Q8_0),
        GgmlType::Q5_K => Some(GgmlWeightFormat::Q5K),
        GgmlType::Q6_K => Some(GgmlWeightFormat::Q6K),
        GgmlType::Q4_K => Some(GgmlWeightFormat::Q4K),
        GgmlType::Iq4Xs => Some(GgmlWeightFormat::Iq4Xs),
        GgmlType::Iq4Nl => Some(GgmlWeightFormat::Iq4Nl),
        GgmlType::Iq3S => Some(GgmlWeightFormat::Iq3S),
        GgmlType::Q2_0 => Some(GgmlWeightFormat::Q2_0),
        GgmlType::Iq3Xxs => Some(GgmlWeightFormat::Iq3Xxs),
        GgmlType::Iq2S => Some(GgmlWeightFormat::Iq2S),
        GgmlType::Iq2Xs => Some(GgmlWeightFormat::Iq2Xs),
        GgmlType::Iq2Xxs => Some(GgmlWeightFormat::Iq2Xxs),
        GgmlType::Iq1M => Some(GgmlWeightFormat::Iq1M),
        GgmlType::Iq1S => Some(GgmlWeightFormat::Iq1S),
        GgmlType::Q2_K => Some(GgmlWeightFormat::Q2K),
        GgmlType::Q3_K => Some(GgmlWeightFormat::Q3K),
        _ => None,
    }
}

/// Map a 3D routed MoE GGML weight dtype to [`GgmlMoeFormat`] (all 12 supported MoE formats).
pub const fn ggml_type_to_moe_format(ty: GgmlType) -> Option<GgmlMoeFormat> {
    match ty {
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
        GgmlType::Q1_0 => Some(GgmlMoeFormat::Q1_0),
        GgmlType::Mxfp4 => Some(GgmlMoeFormat::Mxfp4),
        _ => None,
    }
}

/// Map a GGUF file read-only via private `MAP_PRIVATE` zero-copy `MTLBuffer` when
/// its page-rounded length fits within `device.max_buffer_length()`.
pub(crate) fn map_gguf_shard_zero_copy(device: &Device, path: &Path) -> Option<Buffer> {
    let shard = crate::mmap::MappedShard::open(path).ok()?;
    let aligned_len = shard.aligned_mapping_len();
    if aligned_len == 0 || aligned_len > device.max_buffer_length() {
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
}

#[inline]
fn invert_unit_sigmoid(val: f32) -> f32 {
    let clamped = f64::from(val).clamp(0.0, 1.0);
    if clamped <= 0.0 {
        -PREBAKED_SIGMOID_SATURATION_LOGIT
    } else if clamped >= 1.0 {
        PREBAKED_SIGMOID_SATURATION_LOGIT
    } else {
        ((clamped / (1.0 - clamped)).ln() as f32).clamp(
            -PREBAKED_SIGMOID_SATURATION_LOGIT,
            PREBAKED_SIGMOID_SATURATION_LOGIT,
        )
    }
}

/// Invert pre-baked GGUF `hc_*_read.weight` (`sigmoid(read_logit) in [0, 1]`) into raw
/// `read_logit` with boundary-safe `±104.0f32` saturation at exact `0.0` / `1.0` endpoints.
pub fn invert_gguf_hc_read_weights(
    name: &str,
    vals: &[f32],
    streams: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    if vals.len() != streams {
        return Err(MistralLarge5WeightsError::ShapeMismatch {
            tensor: name.to_string(),
            expected: format!("[{streams}]"),
            actual: vec![vals.len()],
        });
    }
    let mut out = Vec::with_capacity(streams);
    for (idx, &g) in vals.iter().enumerate() {
        if !g.is_finite() || !(-1e-6..=1.0 + 1e-6).contains(&g) {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "pre-baked '{name}[{idx}]' = {g} outside valid sigmoid range [0, 1]"
            )));
        }
        out.push(invert_unit_sigmoid(g));
    }
    Ok(out)
}

/// Invert pre-baked GGUF `hc_*_write.weight` (`2 * sigmoid(write_logit) in [0, 2]`) into raw
/// `write_logit` with boundary-safe `±104.0f32` saturation.
pub fn invert_gguf_hc_write_weights(
    name: &str,
    vals: &[f32],
    streams: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    if vals.len() != streams {
        return Err(MistralLarge5WeightsError::ShapeMismatch {
            tensor: name.to_string(),
            expected: format!("[{streams}]"),
            actual: vec![vals.len()],
        });
    }
    let mut out = Vec::with_capacity(streams);
    for (idx, &w) in vals.iter().enumerate() {
        if !w.is_finite() || !(-1e-6..=2.0 + 1e-6).contains(&w) {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "pre-baked '{name}[{idx}]' = {w} outside valid 2*sigmoid range [0, 2]"
            )));
        }
        out.push(invert_unit_sigmoid(0.5 * w));
    }
    Ok(out)
}

/// Invert pre-baked diagonal GGUF `hc_*_mix.weight` (`[S, S]` diagonal in `[0, 1]`,
/// off-diagonals `<= 1e-6`) into raw `retention_logit` under `wide_residual_max_forget = 1.0`.
pub fn invert_gguf_hc_mix_weights(
    name: &str,
    vals: &[f32],
    streams: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    let expected = streams * streams;
    if vals.len() != expected {
        return Err(MistralLarge5WeightsError::ShapeMismatch {
            tensor: name.to_string(),
            expected: format!("[{streams}, {streams}]"),
            actual: vec![vals.len()],
        });
    }
    let mut out = Vec::with_capacity(streams);
    for r in 0..streams {
        for c in 0..streams {
            let v = vals[r * streams + c];
            if !v.is_finite() {
                return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                    "non-finite value {v} in '{name}[{r},{c}]'"
                )));
            }
            if r != c {
                if v.abs() > 1e-6 {
                    return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                        "non-diagonal entry '{name}[{r},{c}]' = {v} exceeds 1e-6 tolerance"
                    )));
                }
            } else {
                if !(-1e-6..=1.0 + 1e-6).contains(&v) {
                    return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                        "diagonal retention '{name}[{r},{r}]' = {v} outside valid range [0, 1]"
                    )));
                }
                out.push(invert_unit_sigmoid(v));
            }
        }
    }
    Ok(out)
}

/// Invert pre-baked GGUF `blk.{l}.ssm_a.weight` (`-exp(A_log) <= 0`) into raw `A_log`
/// without clamping the upper end (live checkpoints reach `-2549.75`, `ln = +7.84`).
pub fn invert_gguf_ssm_a_weights(
    name: &str,
    vals: &[f32],
    heads: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    if vals.len() != heads {
        return Err(MistralLarge5WeightsError::ShapeMismatch {
            tensor: name.to_string(),
            expected: format!("[{heads}]"),
            actual: vec![vals.len()],
        });
    }
    let mut out = Vec::with_capacity(heads);
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v > 1e-6 {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "pre-baked '{name}[{idx}]' = {v} must be finite and <= 0 (-exp(A_log))"
            )));
        }
        let neg_a = (-v).max(0.0);
        if neg_a <= 0.0 {
            out.push(-PREBAKED_SIGMOID_SATURATION_LOGIT);
        } else {
            out.push((f64::from(neg_a).ln() as f32).max(-PREBAKED_SIGMOID_SATURATION_LOGIT));
        }
    }
    Ok(out)
}

/// Un-reorder GGUF `blk.{l}.ssm_conv1d.weight` (`[conv_channels, kernel_size]` row-major,
/// i.e. GGML `dims = [kernel_size, conv_channels]`) from `[step, head, dim]` into Genie's
/// canonical `[head, step, dim]` layout for the `k` and `v` channel bands (`q` unchanged).
pub fn unreorder_gguf_ssm_conv1d_weights(
    raw: &[f32],
    heads: usize,
    steps: usize,
    dk: usize,
    dv: usize,
    kernel_size: usize,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    let q_dim = heads * dk;
    let k_dim = heads * steps * dk;
    let v_dim = heads * steps * dv;
    let channels = q_dim + k_dim + v_dim;
    let expected = channels * kernel_size;
    if raw.len() != expected {
        return Err(MistralLarge5WeightsError::ShapeMismatch {
            tensor: "ssm_conv1d.weight".to_string(),
            expected: format!("[{channels}, {kernel_size}]"),
            actual: vec![raw.len()],
        });
    }
    let mut out = vec![0.0f32; expected];
    // q band unchanged
    out[..q_dim * kernel_size].copy_from_slice(&raw[..q_dim * kernel_size]);
    // k band: [s, h, d] -> [h, s, d]
    let k_base = q_dim;
    for s in 0..steps {
        for h in 0..heads {
            let src_ch = k_base + (s * heads + h) * dk;
            let dst_ch = k_base + (h * steps + s) * dk;
            let len = dk * kernel_size;
            out[dst_ch * kernel_size..dst_ch * kernel_size + len]
                .copy_from_slice(&raw[src_ch * kernel_size..src_ch * kernel_size + len]);
        }
    }
    // v band: [s, h, d] -> [h, s, d]
    let v_base = q_dim + k_dim;
    for s in 0..steps {
        for h in 0..heads {
            let src_ch = v_base + (s * heads + h) * dv;
            let dst_ch = v_base + (h * steps + s) * dv;
            let len = dv * kernel_size;
            out[dst_ch * kernel_size..dst_ch * kernel_size + len]
                .copy_from_slice(&raw[src_ch * kernel_size..src_ch * kernel_size + len]);
        }
    }
    Ok(out)
}

/// Validate a `nemochonk` text trunk norm weight tensor under `WidePositiveScale`:
/// all finite, `mean in [0.25, 25.0]`, and `positive_fraction >= 0.90`.
pub fn validate_nemochonk_text_norm_scale(
    name: &str,
    vals: &[f32],
) -> Result<f32, MistralLarge5WeightsError> {
    if vals.is_empty() {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "norm tensor '{name}' is empty"
        )));
    }
    let mut sum = 0.0f64;
    let mut pos = 0usize;
    for &v in vals {
        if !v.is_finite() {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "norm tensor '{name}' contains non-finite value {v}"
            )));
        }
        sum += f64::from(v);
        if v > 0.0 {
            pos += 1;
        }
    }
    let mean = (sum / vals.len() as f64) as f32;
    let pos_frac = pos as f64 / vals.len() as f64;
    if !(0.25..=25.0).contains(&mean) || pos_frac < 0.90 {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "norm tensor '{name}' failed WidePositiveScale gate: mean={mean:.5} (expected [0.25, 25.0]), pos_frac={pos_frac:.3} (expected >= 0.90)"
        )));
    }
    Ok(mean)
}

/// Per-tensor ViT norm check for `pixtral` `mmproj`: all finite, `mean > 0.010`,
/// `pos_frac >= 0.55`, and predominantly positive L1 mass (`mean / abs_mean >= 0.70`).
/// Early Pixtral `v.pre_ln` / `v.blk.{0,1}.ln{1,2}` tensors carry small-magnitude
/// negative channels (`pos_frac ~ 0.61–0.69`, `mean / abs_mean >= 0.86`) while
/// remaining `OneCentered`.
pub fn validate_pixtral_vit_norm_tensor(
    name: &str,
    vals: &[f32],
) -> Result<(f32, f32), MistralLarge5WeightsError> {
    if vals.is_empty() {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "Pixtral norm tensor '{name}' is empty"
        )));
    }
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut pos = 0usize;
    for &v in vals {
        if !v.is_finite() {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "Pixtral norm tensor '{name}' contains non-finite value {v}"
            )));
        }
        sum += f64::from(v);
        abs_sum += f64::from(v.abs());
        if v > 0.0 {
            pos += 1;
        }
    }
    let mean = (sum / vals.len() as f64) as f32;
    let abs_mean = (abs_sum / vals.len() as f64) as f32;
    let pos_frac = (pos as f64 / vals.len() as f64) as f32;
    let pos_mass_ratio = if abs_mean > 0.0 { mean / abs_mean } else { 0.0 };
    if mean <= 0.010 || pos_frac < 0.55 || pos_mass_ratio < 0.70 {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "Pixtral norm tensor '{name}' failed per-tensor positive-scale gate: mean={mean:.5} (expected > 0.010), pos_frac={pos_frac:.3} (expected >= 0.55), mean/abs_mean={pos_mass_ratio:.3} (expected >= 0.70)"
        )));
    }
    Ok((mean, pos_frac))
}

/// Two-level aggregate ViT norm gate across all `v.blk.{0..L-1}.ln{1,2}` and `mm.input_norm`.
pub fn validate_pixtral_mmproj_aggregate_norms(
    block_norm_means: &[f32],
    mm_input_norm_mean: f32,
) -> Result<(), MistralLarge5WeightsError> {
    if block_norm_means.is_empty() {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(
            "Pixtral mmproj has no transformer block norms".to_string(),
        ));
    }
    let avg = (block_norm_means.iter().map(|&v| f64::from(v)).sum::<f64>()
        / block_norm_means.len() as f64) as f32;
    if !(0.25..=8.0).contains(&avg) {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "Pixtral mmproj ViT block norm tower average {avg:.5} outside [0.25, 8.0]"
        )));
    }
    if !(0.10..=8.0).contains(&mm_input_norm_mean) {
        return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
            "Pixtral mmproj mm.input_norm mean {mm_input_norm_mean:.5} outside [0.10, 8.0]"
        )));
    }
    Ok(())
}

/// Thin wrapper around [`blocks::gguf_tokenizer::GgufTokenizer`] for `nemochonk`
/// (`"tekken-num3"` pre-tokenizer).
pub struct MistralLarge5GgufTokenizer {
    inner: GgufTokenizer,
}

impl fmt::Debug for MistralLarge5GgufTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MistralLarge5GgufTokenizer")
            .field("vocab_size", &self.inner.vocab_size())
            .finish()
    }
}

impl MistralLarge5GgufTokenizer {
    pub fn from_gguf(file: &GgufFile) -> Result<Self, GgufTokenizerError> {
        Ok(Self {
            inner: GgufTokenizer::from_gguf(file)?,
        })
    }

    pub fn from_shard_set(shards: &GgufShardSet) -> Result<Self, GgufTokenizerError> {
        Ok(Self {
            inner: GgufTokenizer::from_shard_set(shards)?,
        })
    }

    pub const fn inner(&self) -> &GgufTokenizer {
        &self.inner
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.inner.token_id(text)
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.inner.token_text(id)
    }

    pub const fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }

    pub const fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    pub const fn padding_token_id(&self) -> Option<u32> {
        self.inner.padding_token_id()
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, GgufTokenizerError> {
        self.inner.encode(text, add_special)
    }

    pub fn encode_with_options(
        &self,
        text: &str,
        options: EncodeOptions,
    ) -> Result<Vec<u32>, GgufTokenizerError> {
        self.inner.encode_with_options(text, options)
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String, GgufTokenizerError> {
        self.inner.decode(token_ids)
    }

    pub fn decode_with_special(
        &self,
        token_ids: &[u32],
        include_special: bool,
    ) -> Result<String, GgufTokenizerError> {
        self.inner.decode_with_special(token_ids, include_special)
    }
}

/// Header-level GGUF byte span for one vocabulary matrix (`token_embd.weight` or `output.weight`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5GgufVocabularySpan {
    pub tensor_name: String,
    pub shard_index: usize,
    pub shard_path: PathBuf,
    pub ggml_type: GgmlType,
    pub data_offset: u64,
    pub byte_len: u64,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

/// Header-level GGUF vocabulary descriptor exported for T9/T10 `DFlash2` drafter bridging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5GgufVocabularyDescriptor {
    pub token_embd: MistralLarge5GgufVocabularySpan,
    pub output: MistralLarge5GgufVocabularySpan,
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

/// Header-validated `nemochonk` (`NemoChonk-Nano-95B`) GGUF v3 backbone index with
/// optional lazy companion `pixtral` `mmproj` metadata (`0 B` payload reads at `open()`).
#[derive(Debug, Clone)]
pub struct MistralLarge5GgufWeights {
    pub source_path: PathBuf,
    pub backbone_shard_paths: Vec<PathBuf>,
    pub shards: GgufShardSet,
    pub config: MistralLarge5Config,
    pub expert_disk_index: ExpertDiskIndex,
    pub mmproj_path: Option<PathBuf>,
    pub mmproj_metadata: Option<MmprojHeaderMetadata>,
    pub dense_ggml_formats: Vec<GgmlWeightFormat>,
    pub embed_ggml_format: Option<GgmlWeightFormat>,
    pub moe_ggml_formats: Vec<GgmlMoeFormat>,
    pub non_expert_trunk_bytes: usize,
    pub total_expert_bytes: usize,
    pub mmproj_weight_bytes: usize,
    pub weight_identity: String,
    pub vocabulary_descriptor: MistralLarge5GgufVocabularyDescriptor,
}

fn map_gguf_err(path: &Path, err: GgufError) -> MistralLarge5WeightsError {
    MistralLarge5WeightsError::InvalidSafetensors(format!("{}: {err}", path.display()))
}

fn map_cfg_err(err: MistralLarge5ConfigError) -> MistralLarge5WeightsError {
    MistralLarge5WeightsError::InvalidSafetensors(err.to_string())
}

fn read_head_mid_tail_samples(
    path: &Path,
    file_len: u64,
) -> Result<[Vec<u8>; 3], MistralLarge5WeightsError> {
    let mut file = File::open(path).map_err(|source| MistralLarge5WeightsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let sample_len = usize::try_from(file_len.min(GGUF_IDENTITY_SAMPLE_BYTES as u64)).unwrap_or(0);
    let mut head = vec![0u8; sample_len];
    file.read_exact(&mut head)
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mid_start = (file_len / 2).min(file_len.saturating_sub(sample_len as u64));
    file.seek(SeekFrom::Start(mid_start))
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut mid = vec![0u8; sample_len];
    file.read_exact(&mut mid)
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let tail_start = file_len.saturating_sub(sample_len as u64);
    file.seek(SeekFrom::Start(tail_start))
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut tail = vec![0u8; sample_len];
    file.read_exact(&mut tail)
        .map_err(|source| MistralLarge5WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok([head, mid, tail])
}

fn compute_gguf_weight_identity(
    shards: &GgufShardSet,
    shard_paths: &[PathBuf],
    mmproj_path: Option<&Path>,
    mmproj_meta: Option<&MmprojHeaderMetadata>,
) -> Result<String, MistralLarge5WeightsError> {
    let mut hasher = Sha256::new();
    hasher.update(GGUF_WEIGHT_IDENTITY_VERSION.as_bytes());
    hasher.update((shards.backbone_shards().len() as u64).to_le_bytes());

    for (idx, shard) in shards.backbone_shards().iter().enumerate() {
        let p = shard_paths.get(idx).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "GGUF shard path list length {} is shorter than backbone shard count {}",
                shard_paths.len(),
                shards.backbone_shards().len()
            ))
        })?;
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        hasher.update((fname.len() as u64).to_le_bytes());
        hasher.update(fname.as_bytes());
        hasher.update(shard.file_len.to_le_bytes());
        hasher.update(shard.data_offset.to_le_bytes());
        hasher.update(shard.alignment.to_le_bytes());
        let [head, mid, tail] = read_head_mid_tail_samples(p, shard.file_len)?;
        hasher.update(&head);
        hasher.update(&mid);
        hasher.update(&tail);
    }

    let mut names: Vec<&str> = shards.tensor_names().iter().map(String::as_str).collect();
    names.sort_unstable();
    hasher.update((names.len() as u64).to_le_bytes());
    for name in names {
        if let Some(st) = shards.tensor(name) {
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update((st.shard_index as u32).to_le_bytes());
            hasher.update(st.info.ggml_type.as_u32().to_le_bytes());
            hasher.update(st.info.data_offset.to_le_bytes());
            hasher.update(st.info.byte_len.to_le_bytes());
            hasher.update((st.info.dims.len() as u32).to_le_bytes());
            for &d in &st.info.dims {
                hasher.update(d.to_le_bytes());
            }
        }
    }

    match (mmproj_path, mmproj_meta) {
        (Some(mp), Some(meta)) => {
            hasher.update([1u8]);
            let fname = mp.file_name().and_then(|s| s.to_str()).unwrap_or("");
            hasher.update((fname.len() as u64).to_le_bytes());
            hasher.update(fname.as_bytes());
            hasher.update(meta.file_size_bytes.to_le_bytes());
            hasher.update((meta.tensor_count as u64).to_le_bytes());
            hasher.update(meta.precision.name().as_bytes());
            let [head, mid, tail] = read_head_mid_tail_samples(mp, meta.file_size_bytes)?;
            hasher.update(&head);
            hasher.update(&mid);
            hasher.update(&tail);
        }
        _ => {
            hasher.update([0u8]);
        }
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

impl MistralLarge5GgufWeights {
    /// Open and header-validate a `nemochonk` GGUF v3 checkpoint from a `.gguf` file or directory,
    /// auto-discovering any compatible companion `pixtral` `mmproj` (`0 B` vision or expert reads).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MistralLarge5WeightsError> {
        Self::open_with_mmproj(path, None)
    }

    /// Open and header-validate a `nemochonk` GGUF v3 checkpoint with an optional explicit
    /// `pixtral` `mmproj` path (fail-closed if explicit, fail-open if auto-discovered).
    pub fn open_with_mmproj(
        path: impl AsRef<Path>,
        explicit_mmproj: Option<&Path>,
    ) -> Result<Self, MistralLarge5WeightsError> {
        let source_path = path.as_ref().to_path_buf();
        let backbone_shard_paths =
            discover_nemochonk_backbone_paths(&source_path).map_err(map_cfg_err)?;
        let shards = GgufShardSet::open_explicit(&backbone_shard_paths, &[])
            .map_err(|e| map_gguf_err(&source_path, e))?;
        if shards.primary().is_mmproj()
            || shards.primary().is_ple_only()
            || shards.primary().is_speculator_draft()
        {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(format!(
                "{}: cannot open mmproj/PLE/speculator GGUF as a nemochonk backbone",
                source_path.display()
            )));
        }
        if is_nemochonk_mtp_only_gguf(shards.primary()) {
            return Err(MistralLarge5WeightsError::InvalidSafetensors(
                "standalone nemochonk MTP drafter GGUF cannot be opened as a backbone (pair backbone GGUF with SafeTensors DFlash2)".to_string(),
            ));
        }

        let mut config = MistralLarge5Config::from_gguf_shard_set(&shards).map_err(map_cfg_err)?;
        let tc = &config.text_config;

        // Header-only companion `pixtral` mmproj discovery (`0 B` payload reads!).
        let anchor_path = backbone_shard_paths
            .first()
            .cloned()
            .unwrap_or_else(|| source_path.clone());
        let (mmproj_path, mmproj_metadata, mmproj_weight_bytes) = if let Some(mp) = explicit_mmproj
        {
            let meta = inspect_mmproj_gguf(mp).map_err(|e| map_gguf_err(mp, e))?;
            let file = GgufFile::open(mp).map_err(|e| map_gguf_err(mp, e))?;
            let vcfg =
                MistralLarge5VisionConfig::from_mmproj_metadata(&meta, &file, tc.hidden_size)
                    .map_err(map_cfg_err)?;
            let bytes = usize::try_from(file.tensor_bytes()).unwrap_or(usize::MAX);
            config.vision_config = Some(vcfg);
            (Some(mp.to_path_buf()), Some(meta), bytes)
        } else {
            match discover_compatible_mmproj(
                &anchor_path,
                PIXTRAL_MMPROJ_PROJECTOR_TYPE,
                tc.hidden_size,
            ) {
                Ok(MmprojDiscovery::Selected { path: mp, .. }) => {
                    match (inspect_mmproj_gguf(&mp), GgufFile::open(&mp)) {
                        (Ok(meta), Ok(file)) => {
                            match MistralLarge5VisionConfig::from_mmproj_metadata(
                                &meta,
                                &file,
                                tc.hidden_size,
                            ) {
                                Ok(vcfg) => {
                                    let bytes =
                                        usize::try_from(file.tensor_bytes()).unwrap_or(usize::MAX);
                                    config.vision_config = Some(vcfg);
                                    (Some(mp), Some(meta), bytes)
                                }
                                Err(_) => (None, None, 0),
                            }
                        }
                        _ => (None, None, 0),
                    }
                }
                _ => (None, None, 0),
            }
        };

        let tc = &config.text_config;
        let mut dense_ggml_formats: Vec<GgmlWeightFormat> = Vec::new();
        let mut moe_ggml_formats: Vec<GgmlMoeFormat> = Vec::new();
        let mut push_dense = |fmt: GgmlWeightFormat| {
            if !dense_ggml_formats.contains(&fmt) {
                dense_ggml_formats.push(fmt);
            }
        };
        let mut push_moe = |fmt: GgmlMoeFormat| {
            if !moe_ggml_formats.contains(&fmt) {
                moe_ggml_formats.push(fmt);
            }
        };

        let require_tensor = |name: &str| -> Result<&GgufShardTensor, MistralLarge5WeightsError> {
            shards
                .tensor(name)
                .ok_or_else(|| MistralLarge5WeightsError::MissingTensor(name.to_string()))
        };
        let check_f32_dims =
            |name: &str, expected: &[u64]| -> Result<&GgufShardTensor, MistralLarge5WeightsError> {
                let st = require_tensor(name)?;
                if st.info.ggml_type != GgmlType::F32 {
                    return Err(MistralLarge5WeightsError::UnsupportedDtype(format!(
                        "{name}: expected F32, got {:?}",
                        st.info.ggml_type
                    )));
                }
                if st.info.dims.as_slice() != expected {
                    return Err(MistralLarge5WeightsError::ShapeMismatch {
                        tensor: name.to_string(),
                        expected: format!("{expected:?}"),
                        actual: st.info.dims.iter().map(|&d| d as usize).collect(),
                    });
                }
                Ok(st)
            };
        let mut check_linear_2d = |name: &str,
                                   in_f: usize,
                                   out_f: usize,
                                   record_dense: bool|
         -> Result<&GgufShardTensor, MistralLarge5WeightsError> {
            let st = require_tensor(name)?;
            if st.info.dims != [in_f as u64, out_f as u64] {
                return Err(MistralLarge5WeightsError::ShapeMismatch {
                    tensor: name.to_string(),
                    expected: format!("[{in_f}, {out_f}]"),
                    actual: st.info.dims.iter().map(|&d| d as usize).collect(),
                });
            }
            match st.info.ggml_type {
                GgmlType::F32 | GgmlType::Bf16 => {}
                ty => {
                    let fmt = ggml_type_to_weight_format(ty).ok_or_else(|| {
                        MistralLarge5WeightsError::UnsupportedDtype(format!(
                            "{name}: unsupported 2D linear GgmlType {ty:?}"
                        ))
                    })?;
                    if record_dense {
                        push_dense(fmt);
                    }
                }
            }
            Ok(st)
        };

        // Top-level tensors (`4` tensors: `token_embd`, `hc_head_read`, `output_norm`, `output`).
        let emb_st = check_linear_2d("token_embd.weight", tc.hidden_size, tc.vocab_size, false)?;
        let embed_ggml_format = match emb_st.info.ggml_type {
            GgmlType::F32 | GgmlType::Bf16 => None,
            ty => Some(ggml_type_to_weight_format(ty).ok_or_else(|| {
                MistralLarge5WeightsError::UnsupportedDtype(format!(
                    "token_embd.weight: unsupported GgmlType {ty:?}"
                ))
            })?),
        };
        let _ = check_f32_dims("hc_head_read.weight", &[tc.num_residual_streams as u64])?;
        let _ = check_f32_dims("output_norm.weight", &[tc.hidden_size as u64])?;
        let out_st = if tc.tie_word_embeddings {
            emb_st
        } else {
            check_linear_2d("output.weight", tc.hidden_size, tc.vocab_size, true)?
        };

        let make_vocab_span = |st: &GgufShardTensor| MistralLarge5GgufVocabularySpan {
            tensor_name: st.info.name.clone(),
            shard_index: st.shard_index,
            shard_path: backbone_shard_paths[st.shard_index].clone(),
            ggml_type: st.info.ggml_type,
            data_offset: st.info.data_offset,
            byte_len: st.info.byte_len,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
        };
        let vocabulary_descriptor = MistralLarge5GgufVocabularyDescriptor {
            token_embd: make_vocab_span(emb_st),
            output: make_vocab_span(out_st),
            tie_word_embeddings: tc.tie_word_embeddings,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
        };

        // Per-layer header validation & lazy `ExpertDiskIndex` construction (`0 B` payload reads).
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
        let conv_ch = tc.gdp_conv_channels();
        let conv_k = tc.linear_conv_kernel_dim;
        let full_q_dim = tc.full_attn_q_dim();
        let full_kv_dim = tc.num_key_value_heads * tc.head_dim;

        let mut trunk_layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut moe_layers = Vec::new();
        let mut total_expert_bytes = 0usize;

        for l in 0..tc.num_hidden_layers {
            let p = format!("blk.{l}.");
            let _ = check_f32_dims(&format!("{p}attn_norm.weight"), &[h as u64])?;
            let _ = check_f32_dims(&format!("{p}hc_attn_read.weight"), &[s as u64])?;
            let _ = check_f32_dims(&format!("{p}hc_attn_write.weight"), &[s as u64])?;
            let _ = check_f32_dims(&format!("{p}hc_attn_mix.weight"), &[s as u64, s as u64])?;

            match tc.layer_types[l] {
                MistralLarge5LayerType::LinearAttention => {
                    let _ = check_linear_2d(&format!("{p}attn_q.weight"), h, q_dim_gdp, true)?;
                    let _ = check_linear_2d(&format!("{p}attn_k.weight"), h, k_dim_gdp, true)?;
                    let _ = check_linear_2d(&format!("{p}attn_v.weight"), h, v_dim_gdp, true)?;
                    let _ =
                        check_linear_2d(&format!("{p}attn_gate.weight"), h, gate_dim_gdp, true)?;
                    let _ =
                        check_linear_2d(&format!("{p}attn_output.weight"), gate_dim_gdp, h, true)?;
                    let _ = check_linear_2d(&format!("{p}ssm_alpha.weight"), h, g_heads, true)?;
                    let _ = check_linear_2d(&format!("{p}ssm_beta.weight"), h, beta_dim_gdp, true)?;
                    let _ = check_f32_dims(
                        &format!("{p}ssm_conv1d.weight"),
                        &[conv_k as u64, conv_ch as u64],
                    )?;
                    let _ = check_f32_dims(&format!("{p}ssm_a.weight"), &[g_heads as u64])?;
                    let _ = check_f32_dims(&format!("{p}ssm_dt.bias"), &[g_heads as u64])?;
                    let _ = check_f32_dims(&format!("{p}ssm_norm.weight"), &[gate_dim_gdp as u64])?;
                }
                MistralLarge5LayerType::FullAttention => {
                    let _ = check_linear_2d(&format!("{p}attn_q.weight"), h, full_q_dim, true)?;
                    let _ = check_linear_2d(&format!("{p}attn_k.weight"), h, full_kv_dim, true)?;
                    let _ = check_linear_2d(&format!("{p}attn_v.weight"), h, full_kv_dim, true)?;
                    let _ =
                        check_linear_2d(&format!("{p}attn_output.weight"), full_q_dim, h, true)?;
                    if shards
                        .tensor(&format!("{p}indexer.attn_q_b.weight"))
                        .is_some()
                    {
                        let _ = check_f32_dims(&format!("{p}indexer.q_norm.weight"), &[h as u64])?;
                        let _ = check_f32_dims(&format!("{p}indexer.q_norm.bias"), &[h as u64])?;
                        let _ = check_f32_dims(
                            &format!("{p}indexer.k_norm.weight"),
                            &[tc.index_head_dim as u64],
                        )?;
                        let _ = check_f32_dims(
                            &format!("{p}indexer.k_norm.bias"),
                            &[tc.index_head_dim as u64],
                        )?;
                        let _ = check_linear_2d(
                            &format!("{p}indexer.attn_q_b.weight"),
                            h,
                            tc.index_n_heads * tc.index_head_dim,
                            true,
                        )?;
                        let _ = check_linear_2d(
                            &format!("{p}indexer.attn_k.weight"),
                            h,
                            tc.index_head_dim,
                            true,
                        )?;
                        let _ = check_linear_2d(
                            &format!("{p}indexer.proj.weight"),
                            h,
                            tc.index_n_heads,
                            true,
                        )?;
                    }
                }
            }

            match tc.ffn_layer_types[l] {
                FfnLayerType::None => {
                    trunk_layers.push(None);
                }
                FfnLayerType::Dense => {
                    let _ = check_f32_dims(&format!("{p}ffn_norm.weight"), &[h as u64])?;
                    let _ = check_f32_dims(&format!("{p}hc_ffn_read.weight"), &[s as u64])?;
                    let _ = check_f32_dims(&format!("{p}hc_ffn_write.weight"), &[s as u64])?;
                    let _ =
                        check_f32_dims(&format!("{p}hc_ffn_mix.weight"), &[s as u64, s as u64])?;
                    let _ = check_linear_2d(
                        &format!("{p}ffn_up.weight"),
                        h,
                        tc.intermediate_size,
                        true,
                    )?;
                    let _ = check_linear_2d(
                        &format!("{p}ffn_down.weight"),
                        tc.intermediate_size,
                        h,
                        true,
                    )?;
                    trunk_layers.push(None);
                }
                FfnLayerType::Moe => {
                    let _ = check_f32_dims(&format!("{p}ffn_norm.weight"), &[h as u64])?;
                    let _ = check_f32_dims(&format!("{p}hc_ffn_read.weight"), &[s as u64])?;
                    let _ = check_f32_dims(&format!("{p}hc_ffn_write.weight"), &[s as u64])?;
                    let _ =
                        check_f32_dims(&format!("{p}hc_ffn_mix.weight"), &[s as u64, s as u64])?;
                    let _ = check_f32_dims(&format!("{p}hc_moe_read.weight"), &[s as u64])?;
                    let _ = check_f32_dims(&format!("{p}ffn_pre_exp_norm.weight"), &[h as u64])?;
                    let _ = check_linear_2d(
                        &format!("{p}ffn_gate_inp.weight"),
                        h,
                        tc.n_routed_experts,
                        true,
                    )?;
                    let _ = check_f32_dims(
                        &format!("{p}exp_probs_b.bias"),
                        &[tc.n_routed_experts as u64],
                    )?;
                    let _ = check_linear_2d(
                        &format!("{p}ffn_latent_down.weight"),
                        h,
                        tc.moe_latent_size,
                        true,
                    )?;
                    let _ = check_f32_dims(
                        &format!("{p}ffn_routed_norm.weight"),
                        &[tc.moe_latent_size as u64],
                    )?;
                    let _ = check_linear_2d(
                        &format!("{p}ffn_latent_up.weight"),
                        tc.moe_latent_size,
                        h,
                        true,
                    )?;
                    let shared_inter = tc.moe_intermediate_size * tc.n_shared_experts;
                    let _ =
                        check_linear_2d(&format!("{p}ffn_up_shexp.weight"), h, shared_inter, true)?;
                    let _ = check_linear_2d(
                        &format!("{p}ffn_down_shexp.weight"),
                        shared_inter,
                        h,
                        true,
                    )?;

                    let up_name = format!("{p}ffn_up_exps.weight");
                    let dn_name = format!("{p}ffn_down_exps.weight");
                    let up_st = require_tensor(&up_name)?;
                    let dn_st = require_tensor(&dn_name)?;
                    let expected_up = [
                        tc.moe_latent_size as u64,
                        tc.moe_intermediate_size as u64,
                        tc.n_routed_experts as u64,
                    ];
                    if up_st.info.dims != expected_up {
                        return Err(MistralLarge5WeightsError::ShapeMismatch {
                            tensor: up_name,
                            expected: format!("{expected_up:?}"),
                            actual: up_st.info.dims.iter().map(|&d| d as usize).collect(),
                        });
                    }
                    let expected_dn = [
                        tc.moe_intermediate_size as u64,
                        tc.moe_latent_size as u64,
                        tc.n_routed_experts as u64,
                    ];
                    if dn_st.info.dims != expected_dn {
                        return Err(MistralLarge5WeightsError::ShapeMismatch {
                            tensor: dn_name,
                            expected: format!("{expected_dn:?}"),
                            actual: dn_st.info.dims.iter().map(|&d| d as usize).collect(),
                        });
                    }
                    let up_format =
                        ggml_type_to_moe_format(up_st.info.ggml_type).ok_or_else(|| {
                            MistralLarge5WeightsError::UnsupportedQuantization(format!(
                                "{up_name}: unsupported routed MoE GgmlType {:?}",
                                up_st.info.ggml_type
                            ))
                        })?;
                    let down_format =
                        ggml_type_to_moe_format(dn_st.info.ggml_type).ok_or_else(|| {
                            MistralLarge5WeightsError::UnsupportedQuantization(format!(
                                "{dn_name}: unsupported routed MoE GgmlType {:?}",
                                dn_st.info.ggml_type
                            ))
                        })?;
                    push_moe(up_format);
                    push_moe(down_format);

                    let up_expert_bytes = (up_st.info.byte_len as usize) / tc.n_routed_experts;
                    let dn_expert_bytes = (dn_st.info.byte_len as usize) / tc.n_routed_experts;
                    let bank = ExpertBankSpans {
                        layer_label: format!("blk.{l}"),
                        num_experts: tc.n_routed_experts,
                        latent_size: tc.moe_latent_size,
                        moe_intermediate_size: tc.moe_intermediate_size,
                        format: ExpertBankFormat::Ggml {
                            up_format,
                            down_format,
                        },
                        w1: ExpertProjectionDiskSpan {
                            weight_name: up_name,
                            weight_shard: up_st.shard_index,
                            weight_base_offset: up_st.info.data_offset,
                            weight_expert_bytes: up_expert_bytes,
                            scales_name: None,
                            scales_shard: None,
                            scales_base_offset: 0,
                            scales_expert_bytes: 0,
                            biases_name: None,
                            biases_shard: None,
                            biases_base_offset: 0,
                            biases_expert_bytes: 0,
                        },
                        w2: ExpertProjectionDiskSpan {
                            weight_name: dn_name,
                            weight_shard: dn_st.shard_index,
                            weight_base_offset: dn_st.info.data_offset,
                            weight_expert_bytes: dn_expert_bytes,
                            scales_name: None,
                            scales_shard: None,
                            scales_base_offset: 0,
                            scales_expert_bytes: 0,
                            biases_name: None,
                            biases_shard: None,
                            biases_base_offset: 0,
                            biases_expert_bytes: 0,
                        },
                    };
                    total_expert_bytes = total_expert_bytes.saturating_add(bank.total_bank_bytes());
                    moe_layers.push((l, bank.clone()));
                    trunk_layers.push(Some(bank));
                }
            }
        }

        if mmproj_metadata.is_some() && !dense_ggml_formats.contains(&GgmlWeightFormat::Q8_0) {
            dense_ggml_formats.push(GgmlWeightFormat::Q8_0);
        }

        let total_backbone_bytes =
            usize::try_from(shards.backbone_tensor_bytes()).unwrap_or(usize::MAX);
        let non_expert_trunk_bytes = total_backbone_bytes.saturating_sub(total_expert_bytes);
        let expert_disk_index = ExpertDiskIndex {
            trunk_layers,
            moe_layers,
            mtp_layer: None,
        };
        let weight_identity = compute_gguf_weight_identity(
            &shards,
            &backbone_shard_paths,
            mmproj_path.as_deref(),
            mmproj_metadata.as_ref(),
        )?;

        Ok(Self {
            source_path,
            backbone_shard_paths,
            shards,
            config,
            expert_disk_index,
            mmproj_path,
            mmproj_metadata,
            dense_ggml_formats,
            embed_ggml_format,
            moe_ggml_formats,
            non_expert_trunk_bytes,
            total_expert_bytes,
            mmproj_weight_bytes,
            weight_identity,
            vocabulary_descriptor,
        })
    }

    pub const fn config(&self) -> &MistralLarge5Config {
        &self.config
    }

    pub const fn shards(&self) -> &GgufShardSet {
        &self.shards
    }

    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    pub fn mmproj_path(&self) -> Option<&Path> {
        self.mmproj_path.as_deref()
    }

    pub const fn mmproj_metadata(&self) -> Option<&MmprojHeaderMetadata> {
        self.mmproj_metadata.as_ref()
    }

    pub const fn vocabulary_descriptor(&self) -> &MistralLarge5GgufVocabularyDescriptor {
        &self.vocabulary_descriptor
    }

    pub fn tokenizer(&self) -> Result<MistralLarge5GgufTokenizer, GgufTokenizerError> {
        MistralLarge5GgufTokenizer::from_shard_set(&self.shards)
    }

    /// Read exact raw bytes of `shard_index` `[file_offset .. file_offset + byte_len]`.
    pub fn read_file_span(
        &self,
        shard_index: usize,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<Vec<u8>, MistralLarge5WeightsError> {
        let path = self.backbone_shard_paths.get(shard_index).ok_or_else(|| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "GGUF shard_index {shard_index} out of bounds ({})",
                self.backbone_shard_paths.len()
            ))
        })?;
        let mut file = File::open(path).map_err(|source| MistralLarge5WeightsError::Io {
            path: path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(file_offset)).map_err(|source| {
            MistralLarge5WeightsError::Io {
                path: path.clone(),
                source,
            }
        })?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)
            .map_err(|source| MistralLarge5WeightsError::Io {
                path: path.clone(),
                source,
            })?;
        Ok(buf)
    }

    /// Read raw payload bytes of a named tensor.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, MistralLarge5WeightsError> {
        let st = self
            .shards
            .tensor(name)
            .ok_or_else(|| MistralLarge5WeightsError::MissingTensor(name.to_string()))?;
        let byte_len = usize::try_from(st.info.byte_len).map_err(|_| {
            MistralLarge5WeightsError::InvalidSafetensors(format!(
                "tensor '{name}' byte_len exceeds usize"
            ))
        })?;
        self.read_file_span(st.shard_index, st.info.data_offset, byte_len)
    }

    /// Read an `F32`, `BF16`, or `F16` tensor into host `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, MistralLarge5WeightsError> {
        let st = self
            .shards
            .tensor(name)
            .ok_or_else(|| MistralLarge5WeightsError::MissingTensor(name.to_string()))?;
        let raw = self.read_tensor_bytes(name)?;
        match st.info.ggml_type {
            GgmlType::F32 => decode_bytes_to_f32(Dtype::F32, &raw),
            GgmlType::Bf16 => decode_bytes_to_f32(Dtype::Bf16, &raw),
            GgmlType::F16 => decode_bytes_to_f32(Dtype::F16, &raw),
            other => Err(MistralLarge5WeightsError::UnsupportedDtype(format!(
                "{name}: expected F32/BF16/F16, got {other:?}"
            ))),
        }
    }

    /// Read and CPU-dequantize a 2D GGML matrix `[out_features, in_features]` (`dims = [in_features, out_features]`).
    pub fn read_tensor_dequant_f32(
        &self,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Vec<f32>, MistralLarge5WeightsError> {
        let st = self
            .shards
            .tensor(name)
            .ok_or_else(|| MistralLarge5WeightsError::MissingTensor(name.to_string()))?;
        if st.info.dims != [in_features as u64, out_features as u64] {
            return Err(MistralLarge5WeightsError::ShapeMismatch {
                tensor: name.to_string(),
                expected: format!("[{in_features}, {out_features}]"),
                actual: st.info.dims.iter().map(|&d| d as usize).collect(),
            });
        }
        let raw = self.read_tensor_bytes(name)?;
        dequantize_ggml_matrix_to_f32(st.info.ggml_type, &raw, out_features, in_features, name)
    }

    /// Read and CPU-dequantize one routed MoE expert matrix (`is_w1 = true` => `up`, `false` => `down`).
    pub fn read_expert_dequant_f32(
        &self,
        bank: &ExpertBankSpans,
        is_w1: bool,
        expert_id: usize,
    ) -> Result<Vec<f32>, MistralLarge5WeightsError> {
        let ExpertBankFormat::Ggml {
            up_format,
            down_format,
        } = bank.format
        else {
            return Err(MistralLarge5WeightsError::UnsupportedQuantization(format!(
                "expected ExpertBankFormat::Ggml, got {:?}",
                bank.format
            )));
        };
        let (proj, fmt, out_f, in_f) = if is_w1 {
            (
                &bank.w1,
                up_format,
                bank.moe_intermediate_size,
                bank.latent_size,
            )
        } else {
            (
                &bank.w2,
                down_format,
                bank.latent_size,
                bank.moe_intermediate_size,
            )
        };
        let (shard_idx, file_off, byte_len) = proj.weight_span(expert_id);
        let raw = self.read_file_span(shard_idx, file_off, byte_len)?;
        dequantize_ggml_moe_expert_to_f32(fmt, &raw, out_f, in_f, &proj.weight_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MistralLarge5TextConfig;
    use std::io::Write;

    fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            header_map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            payload.extend_from_slice(data);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&JsonValue::Object(header_map)).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut file = File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
    }

    fn pack_affine_u32_g64(quants: &[u32], bits: usize, out_f: usize, in_f: usize) -> Vec<u8> {
        let words_per_row = (in_f * bits) / 32;
        let mut out = vec![0u8; out_f * words_per_row * 4];
        for r in 0..out_f {
            let row_bytes = &mut out[r * words_per_row * 4..(r + 1) * words_per_row * 4];
            for c in 0..in_f {
                let q = u64::from(quants[r * in_f + c]) & ((1u64 << bits) - 1);
                let bit_pos = c * bits;
                let byte_idx = bit_pos / 8;
                let bit_shift = bit_pos % 8;
                let shifted = q << bit_shift;
                for k in 0..3 {
                    if let Some(slot) = row_bytes.get_mut(byte_idx + k) {
                        *slot |= ((shifted >> (k * 8)) & 0xFF) as u8;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn q3_g64_quant_bits_geometry_and_dequant_roundtrip() {
        assert_eq!(QuantBits::Q3.bits(), 3);
        assert_eq!(QuantBits::Q3.packed_bytes_per_group(), 24);
        assert_eq!(QuantBits::Q3.packed_words_per_row(768), 72);
        assert_eq!(QuantBits::Q3.packed_words_per_row(4096), 384);
        assert_eq!(QuantBits::detect(768, 72), Some(QuantBits::Q3));
        assert_eq!(QuantBits::detect(4096, 384), Some(QuantBits::Q3));
        assert_eq!(QuantBits::detect(768, 73), None);
        assert_eq!(QuantBits::Q3.try_weight_format(), None);
        assert_eq!(QuantBits::Q3.try_embed_format(), None);

        // Verify exact oQ3e-mtp per-expert bytes (`w1 + w2 == 2,752,512` = 2.625 MiB).
        let tc = MistralLarge5TextConfig {
            vocab_size: 262_144,
            hidden_size: 3072,
            num_hidden_layers: 1,
            layer_types: vec![MistralLarge5LayerType::FullAttention],
            ffn_layer_types: vec![FfnLayerType::Moe],
            num_residual_streams: 3,
            wide_residual_max_forget: 0.1,
            linear_num_key_heads: 24,
            linear_num_value_heads: 24,
            linear_key_head_dim: 128,
            linear_value_head_dim: 64,
            linear_num_householder: 3,
            linear_conv_kernel_dim: 4,
            num_attention_heads: 16,
            num_key_value_heads: 1,
            head_dim: 256,
            v_head_dim: 256,
            index_topk: 2048,
            index_n_heads: 4,
            index_head_dim: 128,
            indexer_norm_eps: 1e-6,
            n_routed_experts: 512,
            num_experts_per_tok: 10,
            n_shared_experts: 1,
            moe_latent_size: 768,
            moe_intermediate_size: 4096,
            intermediate_size: 12_288,
            routed_scaling_factor: 3.16,
            activation_tanh_clamp_scale: 16.0,
            scoring_func: "sigmoid".to_string(),
            router_bias_space: "score".to_string(),
            norm_topk_prob: true,
            use_load_balancing_bias: true,
            shortcut_moe_pos1: true,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 1_048_576,
            tie_word_embeddings: false,
            unemb_logits_in_fp32: true,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 11,
            mtp_config: None,
        };
        assert_eq!(tc.q3_g64_bytes_per_expert(), 2_752_512);
        assert_eq!(28 * 512 * tc.q3_g64_bytes_per_expert(), 39_460_012_032);

        // Exact Q3G64 packing & dequantization roundtrip.
        let out_f = 4usize;
        let in_f = 128usize;
        let groups = in_f / QUANT_GROUP_64;
        let mut quants = vec![0u32; out_f * in_f];
        for (idx, q) in quants.iter_mut().enumerate() {
            *q = (idx % 8) as u32;
        }
        let packed = pack_affine_u32_g64(&quants, 3, out_f, in_f);
        let scales = vec![0.25f32; out_f * groups];
        let biases = vec![-1.0f32; out_f * groups];
        let deq =
            dequantize_affine_g64_to_f32(QuantBits::Q3, &packed, &scales, &biases, out_f, in_f)
                .expect("dequantize Q3G64");
        for (idx, &val) in deq.iter().enumerate() {
            let expected = (quants[idx] as f32) * 0.25 - 1.0;
            assert!(
                (val - expected).abs() < 1e-6,
                "idx={idx}: got {val}, expected {expected}"
            );
        }
    }

    #[test]
    fn synthetic_q3_g64_safetensors_parses_index_and_formats() {
        let dir = std::env::temp_dir().join(format!("genie-ml5-q3-synth-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let vocab = 64usize;
        let hidden = 64usize;
        let n_experts = 4usize;
        let latent = 64usize;
        let moe_inter = 64usize;
        let qkv_dim = 6 * 64usize; // 4 heads + 2*1 kv_heads, hd=64
        let q_dim = 4 * 64usize;

        let cfg_json = serde_json::json!({
            "architectures": ["MistralLarge5ForCausalLM"],
            "model_type": "mistral_large5",
            "text_config": {
                "model_type": "mistral_large5",
                "vocab_size": vocab,
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "ffn_layer_types": ["moe"],
                "num_residual_streams": 3,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "v_head_dim": 64,
                "index_topk": 16,
                "index_n_heads": 2,
                "index_head_dim": 64,
                "n_routed_experts": n_experts,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "moe_latent_size": latent,
                "moe_intermediate_size": moe_inter,
                "intermediate_size": moe_inter,
                "tie_word_embeddings": false
            },
            "quantization": {
                "bits": 3,
                "group_size": 64,
                "mode": "affine",
                "model.embed_tokens": { "bits": 8, "group_size": 64, "mode": "affine" },
                "lm_head": { "bits": 8, "group_size": 64, "mode": "affine" }
            }
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json).unwrap(),
        )
        .unwrap();

        let q8_row = |out_f: usize, in_f: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let words = QuantBits::Q8.packed_words_per_row(in_f);
            let groups = in_f / QUANT_GROUP_64;
            (
                vec![0u8; out_f * words * 4],
                vec![0u8; out_f * groups * 2],
                vec![0u8; out_f * groups * 2],
            )
        };
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_q8 = |stem: &str, out_f: usize, in_f: usize| {
            let words = QuantBits::Q8.packed_words_per_row(in_f);
            let groups = in_f / QUANT_GROUP_64;
            let (w, s, b) = q8_row(out_f, in_f);
            tensors.push((format!("{stem}.weight"), "U32", vec![out_f, words], w));
            tensors.push((format!("{stem}.scales"), "BF16", vec![out_f, groups], s));
            tensors.push((format!("{stem}.biases"), "BF16", vec![out_f, groups], b));
        };

        push_q8("model.embed_tokens", vocab, hidden);
        push_q8("lm_head", vocab, hidden);
        push_q8("model.layers.0.self_attn.qkv_proj", qkv_dim, hidden);
        push_q8("model.layers.0.self_attn.o_proj", hidden, q_dim);
        push_q8("model.layers.0.mlp.gate", n_experts, hidden);
        push_q8("model.layers.0.mlp.routed_expert_down_proj", latent, hidden);
        push_q8("model.layers.0.mlp.routed_expert_up_proj", hidden, latent);
        push_q8("model.layers.0.mlp.shared_experts.w1", moe_inter, hidden);
        push_q8("model.layers.0.mlp.shared_experts.w2", hidden, moe_inter);

        // Q3G64 routed expert bank with native BF16 scales and biases.
        let q3_w1_words = QuantBits::Q3.packed_words_per_row(latent);
        let q3_w1_groups = latent / QUANT_GROUP_64;
        tensors.push((
            "model.layers.0.mlp.switch_mlp.w1.weight".to_string(),
            "U32",
            vec![n_experts, moe_inter, q3_w1_words],
            vec![0u8; n_experts * moe_inter * q3_w1_words * 4],
        ));
        tensors.push((
            "model.layers.0.mlp.switch_mlp.w1.scales".to_string(),
            "BF16",
            vec![n_experts, moe_inter, q3_w1_groups],
            vec![0u8; n_experts * moe_inter * q3_w1_groups * 2],
        ));
        tensors.push((
            "model.layers.0.mlp.switch_mlp.w1.biases".to_string(),
            "BF16",
            vec![n_experts, moe_inter, q3_w1_groups],
            vec![0u8; n_experts * moe_inter * q3_w1_groups * 2],
        ));
        let q3_w2_words = QuantBits::Q3.packed_words_per_row(moe_inter);
        let q3_w2_groups = moe_inter / QUANT_GROUP_64;
        tensors.push((
            "model.layers.0.mlp.switch_mlp.w2.weight".to_string(),
            "U32",
            vec![n_experts, latent, q3_w2_words],
            vec![0u8; n_experts * latent * q3_w2_words * 4],
        ));
        tensors.push((
            "model.layers.0.mlp.switch_mlp.w2.scales".to_string(),
            "BF16",
            vec![n_experts, latent, q3_w2_groups],
            vec![0u8; n_experts * latent * q3_w2_groups * 2],
        ));
        tensors.push((
            "model.layers.0.mlp.switch_mlp.w2.biases".to_string(),
            "BF16",
            vec![n_experts, latent, q3_w2_groups],
            vec![0u8; n_experts * latent * q3_w2_groups * 2],
        ));

        // Negative-control Q3G64 2D dense linear stem (must fail detect_linear_format).
        tensors.push((
            "model.bad_dense_q3.weight".to_string(),
            "U32",
            vec![hidden, q3_w1_words],
            vec![0u8; hidden * q3_w1_words * 4],
        ));
        tensors.push((
            "model.bad_dense_q3.scales".to_string(),
            "BF16",
            vec![hidden, q3_w1_groups],
            vec![0u8; hidden * q3_w1_groups * 2],
        ));
        tensors.push((
            "model.bad_dense_q3.biases".to_string(),
            "BF16",
            vec![hidden, q3_w1_groups],
            vec![0u8; hidden * q3_w1_groups * 2],
        ));

        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, v)| (n.as_str(), *d, s.as_slice(), v.clone()))
            .collect();
        write_safetensors_file(&dir.join("model.safetensors"), &refs);

        let cfg = MistralLarge5Config::from_dir(&dir).expect("open config");
        let weights = MistralLarge5Weights::open_dir(&dir).expect("open weights");
        let index = weights
            .build_expert_disk_index(&cfg)
            .expect("build expert index");
        assert_eq!(weights.cold_expert_bytes_read(), 0);
        assert_eq!(index.moe_layers.len(), 1);
        let bank = &index.moe_layers[0].1;
        assert_eq!(
            bank.format,
            ExpertBankFormat::Affine {
                bits: QuantBits::Q3,
                scale_dtype: Dtype::Bf16
            }
        );
        assert_eq!(
            bank.bytes_per_expert(),
            cfg.text_config.q3_g64_bytes_per_expert()
        );

        let (fmts, embed_fmt) = weights
            .collect_weight_formats(&cfg, false, false)
            .expect("collect formats");
        assert_eq!(embed_fmt, EmbedWeightFormat::Q8G64);
        assert_eq!(fmts, vec![WeightFormat::Q8G64]);

        // Negative control: 2D dense Q3G64 must fail cleanly with UnsupportedQuantization.
        let err = weights
            .detect_linear_format("model.bad_dense_q3", hidden, latent)
            .unwrap_err();
        assert!(
            matches!(err, MistralLarge5WeightsError::UnsupportedQuantization(_)),
            "unexpected error: {err:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shard_unaligned_data_base_summarizes_into_single_warning() {
        let dir =
            std::env::temp_dir().join(format!("genie-ml5-multi-unaligned-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let hidden = 64usize;
        let vocab = 16usize;
        // Include a small odd-length tensor name so both shards have unaligned `data_base` (% 16 != 0).
        let shard0_tensors = [(
            "model.embed_tokens.weight",
            "BF16",
            vec![vocab, hidden],
            vec![0u8; vocab * hidden * 2],
        )];
        let shard1_tensors = [(
            "lm_head.weight",
            "BF16",
            vec![vocab, hidden],
            vec![0u8; vocab * hidden * 2],
        )];
        let refs0: Vec<(&str, &str, &[usize], Vec<u8>)> = shard0_tensors
            .iter()
            .map(|(n, d, s, v)| (*n, *d, s.as_slice(), v.clone()))
            .collect();
        let refs1: Vec<(&str, &str, &[usize], Vec<u8>)> = shard1_tensors
            .iter()
            .map(|(n, d, s, v)| (*n, *d, s.as_slice(), v.clone()))
            .collect();
        write_safetensors_file(&dir.join("model-00001-of-00002.safetensors"), &refs0);
        write_safetensors_file(&dir.join("model-00002-of-00002.safetensors"), &refs1);
        let index = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
            }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let weights = MistralLarge5Weights::open_dir(&dir).expect("open multi-shard");
        let unaligned_count = weights.shards.iter().filter(|s| !s.is_aligned_16).count();
        assert!(
            weights.alignment_warnings().len() <= 1,
            "expected at most 1 summarized alignment warning, got {:?}",
            weights.alignment_warnings()
        );
        if unaligned_count > 1 {
            assert_eq!(weights.alignment_warnings().len(), 1);
            assert!(weights.alignment_warnings()[0].contains("2/2 shards"));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp snapshot"]
    fn oq3e_mtp_local_snapshot_headers_parse_cleanly() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let snapshot = PathBuf::from(home).join(
            ".cache/huggingface/hub/models--mlx-community--NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp/snapshots/f5391b326877e7b399250bf833d3970eb7352d98",
        );
        if !snapshot.is_dir() {
            return;
        }
        let cfg = MistralLarge5Config::from_dir(&snapshot).expect("parse oQ3e-mtp config");
        let weights = MistralLarge5Weights::open_dir(&snapshot).expect("open oQ3e-mtp weights");
        let index = weights
            .build_expert_disk_index(&cfg)
            .expect("build oQ3e-mtp expert disk index");
        assert_eq!(weights.cold_expert_bytes_read(), 0);
        assert_eq!(index.moe_layers.len(), 28);
        for (_, bank) in &index.moe_layers {
            assert_eq!(
                bank.format,
                ExpertBankFormat::Affine {
                    bits: QuantBits::Q3,
                    scale_dtype: Dtype::Bf16
                }
            );
            assert_eq!(bank.bytes_per_expert(), 2_752_512);
        }
        assert_eq!(index.total_trunk_expert_bytes(), 39_460_012_032);
        assert_eq!(
            index.mtp_layer.as_ref().map(|b| b.format),
            Some(ExpertBankFormat::Mxfp4)
        );
        let (fmts, embed_fmt) = weights
            .collect_weight_formats(&cfg, true, true)
            .expect("collect oQ3e-mtp formats");
        assert_eq!(embed_fmt, EmbedWeightFormat::Q8G64);
        assert!(fmts.contains(&WeightFormat::Q8G64));
    }
}
