//! Safetensors weight-map parser, affine (`Q4`/`Q5`/`Q6`/`Q8`, `group_size = 64`)
//! & unquantized `BF16` loader, architectural validator, and deterministic
//! `weight_identity` digest for `Inkling2Loop`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blocks::shortconv::transpose_global_static_weights;
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};

use crate::config::{Inkling2Config, Inkling2VisionConfig};

/// Prefix of alignment-padding entries emitted by `tools/convert`.
pub const PAD_PREFIX: &str = "__genie_align_";

/// Supported affine quantization mode name.
pub const QUANT_MODE: &str = "affine";

/// Supported affine quantization group size.
pub const QUANT_GROUP: usize = 64;

/// Version tag framing `Inkling2Weights::weight_identity`.
const WEIGHT_IDENTITY_VERSION: &str = "genie.weight-identity/1";

/// Streaming chunk size (`1 MiB`) used when hashing shards on disk.
const DIGEST_CHUNK_BYTES: usize = 1 << 20;

/// Supported safetensors element dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// 32-bit unsigned integer (packed affine quantized words).
    U32,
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
            Self::U32 | Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }

    /// Parse a safetensors header dtype token.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "U32" => Some(Self::U32),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    /// Checked product of tensor dimensions.
    pub fn checked_elements(shape: &[usize]) -> Option<usize> {
        shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}

/// Supported affine group-64 bit widths (`Q4`, `Q5`, `Q6`, `Q8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    /// 4-bit affine (`8` weights per `u32`, `8` words per 64-group).
    Q4,
    /// 5-bit affine (`8` weights per `5` bytes, `10` words per 64-group).
    Q5,
    /// 6-bit affine (`4` weights per `3` bytes, `12` words per 64-group).
    Q6,
    /// 8-bit affine (`4` weights per `u32`, `16` words per 64-group).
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

    /// Packed `u32` words per row for `in_features` (`in_features % 64 == 0`).
    pub const fn packed_words(self, in_features: usize) -> usize {
        (in_features * (self.bits() as usize)) / 32
    }
}

fn default_quant_mode() -> String {
    QUANT_MODE.to_string()
}

/// Per-module quantization override entry.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ModuleQuantization {
    #[serde(default = "default_quant_mode")]
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
}

fn deserialize_overrides<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, Option<ModuleQuantization>>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: BTreeMap<String, serde_json::Value> = BTreeMap::deserialize(deserializer)?;
    let mut out = BTreeMap::new();
    for (module, value) in raw {
        match value {
            serde_json::Value::Bool(false) => {
                out.insert(module, None);
            }
            serde_json::Value::Bool(true) => {
                return Err(serde::de::Error::custom(format!(
                    "override '{module}' boolean must be false"
                )));
            }
            serde_json::Value::Object(obj) => {
                let mode = match obj.get("mode") {
                    None | Some(serde_json::Value::Null) => QUANT_MODE.to_string(),
                    Some(v) => v
                        .as_str()
                        .ok_or_else(|| {
                            serde::de::Error::custom(format!(
                                "override '{module}' mode must be a string"
                            ))
                        })?
                        .to_string(),
                };
                let bits = obj
                    .get("bits")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        serde::de::Error::custom(format!(
                            "override '{module}' is missing integer 'bits'"
                        ))
                    })? as u32;
                let group_size = obj
                    .get("group_size")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        serde::de::Error::custom(format!(
                            "override '{module}' is missing integer 'group_size'"
                        ))
                    })? as usize;
                out.insert(
                    module,
                    Some(ModuleQuantization {
                        mode,
                        bits,
                        group_size,
                    }),
                );
            }
            other => {
                return Err(serde::de::Error::custom(format!(
                    "override '{module}' must be false or an object, got {other}"
                )));
            }
        }
    }
    Ok(out)
}

/// Affine quantization specification (`index.json` or MLX `config.json`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Quantization {
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
    #[serde(default, deserialize_with = "deserialize_overrides")]
    pub overrides: BTreeMap<String, Option<ModuleQuantization>>,
}

/// Declared checkpoint precision regime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointPrecision {
    /// Affine group-64 quantized (`Q4`/`Q5`/`Q6`/`Q8`, with optional per-module `BF16` overrides).
    Affine(Quantization),
    /// Unquantized dense `BF16` checkpoint.
    Bf16,
}

#[derive(Debug, Clone, Deserialize)]
struct GenieIndexMetadata {
    #[serde(default)]
    #[allow(dead_code)]
    total_size: u64,
    quantization: Quantization,
}

#[derive(Debug, Clone, Deserialize)]
struct GenieIndex {
    metadata: GenieIndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
struct HfSafetensorsIndex {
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
    /// Tensor key in the shard header.
    pub name: String,
    /// Index into `Inkling2Weights::shard_paths`.
    pub shard_index: usize,
    /// Validated element dtype.
    pub dtype: Dtype,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset from the start of the shard file.
    pub file_offset: u64,
    /// Byte length of the raw tensor payload.
    pub byte_len: usize,
}

impl TensorMeta {
    /// Total number of scalar elements in `self.shape`.
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Resolved 2D affine group-64 module (`[out, in]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantized2d {
    pub bits: QuantBits,
    pub packed: TensorMeta,
    pub scales: TensorMeta,
    pub biases: TensorMeta,
    pub shape: (usize, usize),
}

/// Resolved 2D linear or embedding weight (`Q4`/`Q5`/`Q6`/`Q8` or unquantized float).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Linear2d {
    Quantized(Quantized2d),
    Dense {
        weight: TensorMeta,
        shape: (usize, usize),
    },
}

impl Linear2d {
    /// Logical `(out_features, in_features)` shape.
    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Quantized(q) => q.shape,
            Self::Dense { shape, .. } => *shape,
        }
    }
}

/// Resolved 3D stacked MoE expert affine group-64 module (`[num_experts, out, in]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantized3d {
    pub bits: QuantBits,
    pub packed: TensorMeta,
    pub scales: TensorMeta,
    pub biases: TensorMeta,
    pub shape: (usize, usize, usize),
}

/// Resolved 3D stacked MoE expert weight (`w13` or `w2`), supporting both fused
/// `[num_experts, out, in]` storage and `mlx-vlm` split `gate_proj`/`up_proj`
/// (`[num_experts, out/2, in]` each, interleaved into even=gate / odd=up rows).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertLinear3d {
    Quantized(Quantized3d),
    Dense {
        weight: TensorMeta,
        shape: (usize, usize, usize),
    },
    SplitInterleaved {
        gate: Box<ExpertLinear3d>,
        up: Box<ExpertLinear3d>,
    },
}

impl ExpertLinear3d {
    /// Logical `(num_experts, out_features, in_features)` shape.
    pub fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::Quantized(q) => q.shape,
            Self::Dense { shape, .. } => *shape,
            Self::SplitInterleaved { gate, .. } => {
                let (e, half_out, in_f) = gate.shape();
                (e, half_out * 2, in_f)
            }
        }
    }
}

/// Contiguous byte range inside a single safetensors shard on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskByteSpan {
    /// Index into `Inkling2Weights::shard_paths()`.
    pub shard_index: usize,
    /// Absolute byte offset from the start of the shard file (may be unaligned).
    pub file_offset: u64,
    /// Exact byte length of the slice.
    pub byte_len: usize,
}

/// On-disk byte spans for a single routed expert's projection matrix (`w13` or `w2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertWeightSpans {
    /// Affine group-64 quantized expert (`packed` U32 + `scales` BF16 + `biases` BF16).
    Affine {
        bits: u32,
        packed: DiskByteSpan,
        scales: DiskByteSpan,
        biases: DiskByteSpan,
    },
    /// Unquantized `BF16` dense expert matrix.
    Bf16 { weight: DiskByteSpan },
    /// Unquantized `F32` dense expert matrix.
    F32 { weight: DiskByteSpan },
}

impl ExpertWeightSpans {
    /// Total on-disk byte length across all component spans for one expert.
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.byte_len + scales.byte_len + biases.byte_len,
            Self::Bf16 { weight } | Self::F32 { weight } => weight.byte_len,
        }
    }
}

/// On-disk byte spans for one routed expert's `w13` (`gate` + `up`) projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertW13Spans {
    /// Contiguous `[2 * inter, hidden]` already interleaved on disk.
    Fused(ExpertWeightSpans),
    /// Separate `gate_proj` and `up_proj` tensors (`[inter, hidden]` each), potentially in different shards.
    Split {
        gate: ExpertWeightSpans,
        up: ExpertWeightSpans,
        half_rows: usize,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    },
}

impl ExpertW13Spans {
    /// Exact bytes occupied in a GPU `pool.w13` slot for one expert.
    pub const fn slot_byte_len(&self) -> usize {
        match self {
            Self::Fused(spans) => spans.byte_len(),
            Self::Split { gate, up, .. } => gate.byte_len() + up.byte_len(),
        }
    }

    /// Exact bytes needed in the shared split-interleave staging buffer for one expert (`0` for `Fused`).
    pub const fn staging_byte_len(&self) -> usize {
        match self {
            Self::Fused(_) => 0,
            Self::Split { gate, up, .. } => gate.byte_len() + up.byte_len(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorExpertLayout {
    meta: TensorMeta,
    expert_stride: usize,
}

impl TensorExpertLayout {
    fn new(
        meta: TensorMeta,
        num_experts: usize,
        expert_stride: usize,
        shard_info: &[(PathBuf, u64)],
    ) -> Result<Self, WeightsError> {
        let path = shard_info
            .get(meta.shard_index)
            .map(|(p, _)| p.clone())
            .unwrap_or_default();
        let expected_total =
            num_experts
                .checked_mul(expert_stride)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path.clone(),
                    key: meta.name.clone(),
                })?;
        if meta.byte_len != expected_total {
            return Err(WeightsError::CorruptSpan {
                path,
                key: meta.name,
            });
        }
        validate_tensor_shard_bounds(&meta, shard_info)?;
        Ok(Self {
            meta,
            expert_stride,
        })
    }

    fn span_for(
        &self,
        expert_id: usize,
        num_experts: usize,
        shard_info: &[(PathBuf, u64)],
    ) -> Result<DiskByteSpan, WeightsError> {
        let (path, shard_len) =
            shard_info
                .get(self.meta.shard_index)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: PathBuf::new(),
                    key: self.meta.name.clone(),
                })?;
        let expected_total = num_experts.checked_mul(self.expert_stride).ok_or_else(|| {
            WeightsError::CorruptSpan {
                path: path.clone(),
                key: self.meta.name.clone(),
            }
        })?;
        if self.meta.byte_len != expected_total {
            return Err(WeightsError::CorruptSpan {
                path: path.clone(),
                key: self.meta.name.clone(),
            });
        }
        let rel_offset =
            expert_id
                .checked_mul(self.expert_stride)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path.clone(),
                    key: self.meta.name.clone(),
                })?;
        let rel_u64 = u64::try_from(rel_offset).map_err(|_| WeightsError::CorruptSpan {
            path: path.clone(),
            key: self.meta.name.clone(),
        })?;
        let file_offset = self.meta.file_offset.checked_add(rel_u64).ok_or_else(|| {
            WeightsError::CorruptSpan {
                path: path.clone(),
                key: self.meta.name.clone(),
            }
        })?;
        let stride_u64 =
            u64::try_from(self.expert_stride).map_err(|_| WeightsError::CorruptSpan {
                path: path.clone(),
                key: self.meta.name.clone(),
            })?;
        let file_end =
            file_offset
                .checked_add(stride_u64)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path.clone(),
                    key: self.meta.name.clone(),
                })?;
        if file_end > *shard_len {
            return Err(WeightsError::CorruptSpan {
                path: path.clone(),
                key: self.meta.name.clone(),
            });
        }
        Ok(DiskByteSpan {
            shard_index: self.meta.shard_index,
            file_offset,
            byte_len: self.expert_stride,
        })
    }
}

fn validate_tensor_shard_bounds(
    meta: &TensorMeta,
    shard_info: &[(PathBuf, u64)],
) -> Result<(), WeightsError> {
    let (path, shard_len) =
        shard_info
            .get(meta.shard_index)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: PathBuf::new(),
                key: meta.name.clone(),
            })?;
    let byte_len_u64 = u64::try_from(meta.byte_len).map_err(|_| WeightsError::CorruptSpan {
        path: path.clone(),
        key: meta.name.clone(),
    })?;
    let end =
        meta.file_offset
            .checked_add(byte_len_u64)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.clone(),
                key: meta.name.clone(),
            })?;
    if end > *shard_len {
        return Err(WeightsError::CorruptSpan {
            path: path.clone(),
            key: meta.name.clone(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExpertMatrixDiskLayout {
    Affine {
        bits: u32,
        packed: TensorExpertLayout,
        scales: TensorExpertLayout,
        biases: TensorExpertLayout,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    },
    Bf16 {
        weight: TensorExpertLayout,
        row_bytes: usize,
    },
    F32 {
        weight: TensorExpertLayout,
        row_bytes: usize,
    },
}

impl ExpertMatrixDiskLayout {
    fn from_quantized(
        q: &Quantized3d,
        shard_info: &[(PathBuf, u64)],
    ) -> Result<Self, WeightsError> {
        let (num_experts, out_f, in_f) = q.shape;
        if num_experts == 0 {
            return Err(WeightsError::ShapeDisagreement {
                key: q.packed.name.clone(),
                reason: "num_experts must be non-zero".to_string(),
            });
        }
        if !in_f.is_multiple_of(QUANT_GROUP) {
            return Err(WeightsError::ShapeDisagreement {
                key: q.packed.name.clone(),
                reason: format!("expert in_features={in_f} is not divisible by {QUANT_GROUP}"),
            });
        }
        let path_for = |meta: &TensorMeta| {
            shard_info
                .get(meta.shard_index)
                .map(|(p, _)| p.clone())
                .unwrap_or_default()
        };
        let packed_row_bytes =
            q.bits
                .packed_words(in_f)
                .checked_mul(4)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path_for(&q.packed),
                    key: q.packed.name.clone(),
                })?;
        let packed_stride =
            out_f
                .checked_mul(packed_row_bytes)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path_for(&q.packed),
                    key: q.packed.name.clone(),
                })?;
        let sb_row_bytes =
            (in_f / QUANT_GROUP)
                .checked_mul(2)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path_for(&q.scales),
                    key: q.scales.name.clone(),
                })?;
        let sb_stride =
            out_f
                .checked_mul(sb_row_bytes)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: path_for(&q.scales),
                    key: q.scales.name.clone(),
                })?;
        Ok(Self::Affine {
            bits: q.bits.bits(),
            packed: TensorExpertLayout::new(
                q.packed.clone(),
                num_experts,
                packed_stride,
                shard_info,
            )?,
            scales: TensorExpertLayout::new(q.scales.clone(), num_experts, sb_stride, shard_info)?,
            biases: TensorExpertLayout::new(q.biases.clone(), num_experts, sb_stride, shard_info)?,
            packed_row_bytes,
            sb_row_bytes,
        })
    }

    fn from_dense(
        weight: &TensorMeta,
        shape: (usize, usize, usize),
        shard_info: &[(PathBuf, u64)],
    ) -> Result<Self, WeightsError> {
        let (num_experts, out_f, in_f) = shape;
        if num_experts == 0 {
            return Err(WeightsError::ShapeDisagreement {
                key: weight.name.clone(),
                reason: "num_experts must be non-zero".to_string(),
            });
        }
        let path = shard_info
            .get(weight.shard_index)
            .map(|(p, _)| p.clone())
            .unwrap_or_default();
        let elem_bytes = match weight.dtype {
            Dtype::Bf16 => 2usize,
            Dtype::F32 => 4usize,
            other => {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight.name.clone(),
                    reason: format!(
                        "streamed MoE experts require BF16, F32, or affine Q4/Q5/Q6/Q8; got {other:?}"
                    ),
                });
            }
        };
        let row_bytes = in_f
            .checked_mul(elem_bytes)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.clone(),
                key: weight.name.clone(),
            })?;
        let stride = out_f
            .checked_mul(row_bytes)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path,
                key: weight.name.clone(),
            })?;
        let layout = TensorExpertLayout::new(weight.clone(), num_experts, stride, shard_info)?;
        match weight.dtype {
            Dtype::Bf16 => Ok(Self::Bf16 {
                weight: layout,
                row_bytes,
            }),
            Dtype::F32 => Ok(Self::F32 {
                weight: layout,
                row_bytes,
            }),
            _ => unreachable!(),
        }
    }

    fn primary_key(&self) -> &str {
        match self {
            Self::Affine { packed, .. } => &packed.meta.name,
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => &weight.meta.name,
        }
    }

    const fn bytes_per_expert(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.expert_stride + scales.expert_stride + biases.expert_stride,
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.expert_stride,
        }
    }

    const fn row_bytes(&self) -> (usize, usize) {
        match self {
            Self::Affine {
                packed_row_bytes,
                sb_row_bytes,
                ..
            } => (*packed_row_bytes, *sb_row_bytes),
            Self::Bf16 { row_bytes, .. } | Self::F32 { row_bytes, .. } => (*row_bytes, 0),
        }
    }

    fn spans_for(
        &self,
        expert_id: usize,
        num_experts: usize,
        shard_info: &[(PathBuf, u64)],
    ) -> Result<ExpertWeightSpans, WeightsError> {
        match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
                ..
            } => Ok(ExpertWeightSpans::Affine {
                bits: *bits,
                packed: packed.span_for(expert_id, num_experts, shard_info)?,
                scales: scales.span_for(expert_id, num_experts, shard_info)?,
                biases: biases.span_for(expert_id, num_experts, shard_info)?,
            }),
            Self::Bf16 { weight, .. } => Ok(ExpertWeightSpans::Bf16 {
                weight: weight.span_for(expert_id, num_experts, shard_info)?,
            }),
            Self::F32 { weight, .. } => Ok(ExpertWeightSpans::F32 {
                weight: weight.span_for(expert_id, num_experts, shard_info)?,
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExpertW13DiskLayout {
    Fused(Box<ExpertMatrixDiskLayout>),
    Split {
        gate: Box<ExpertMatrixDiskLayout>,
        up: Box<ExpertMatrixDiskLayout>,
        half_rows: usize,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    },
}

impl ExpertW13DiskLayout {
    fn from_resolved(
        experts: &ExpertLinear3d,
        shard_info: &[(PathBuf, u64)],
    ) -> Result<Self, WeightsError> {
        match experts {
            ExpertLinear3d::Quantized(q) => Ok(Self::Fused(Box::new(
                ExpertMatrixDiskLayout::from_quantized(q, shard_info)?,
            ))),
            ExpertLinear3d::Dense { weight, shape } => Ok(Self::Fused(Box::new(
                ExpertMatrixDiskLayout::from_dense(weight, *shape, shard_info)?,
            ))),
            ExpertLinear3d::SplitInterleaved { gate, up } => {
                if gate.shape() != up.shape() {
                    return Err(WeightsError::ShapeDisagreement {
                        key: "<split_experts>".to_string(),
                        reason: format!(
                            "split gate_proj shape {:?} disagrees with up_proj shape {:?}",
                            gate.shape(),
                            up.shape()
                        ),
                    });
                }
                let (_, half_rows, _) = gate.shape();
                let gate_layout = match gate.as_ref() {
                    ExpertLinear3d::Quantized(q) => {
                        ExpertMatrixDiskLayout::from_quantized(q, shard_info)?
                    }
                    ExpertLinear3d::Dense { weight, shape } => {
                        ExpertMatrixDiskLayout::from_dense(weight, *shape, shard_info)?
                    }
                    ExpertLinear3d::SplitInterleaved { .. } => {
                        return Err(WeightsError::ShapeDisagreement {
                            key: "<split_experts>".to_string(),
                            reason: "nested SplitInterleaved is not supported".to_string(),
                        });
                    }
                };
                let up_layout = match up.as_ref() {
                    ExpertLinear3d::Quantized(q) => {
                        ExpertMatrixDiskLayout::from_quantized(q, shard_info)?
                    }
                    ExpertLinear3d::Dense { weight, shape } => {
                        ExpertMatrixDiskLayout::from_dense(weight, *shape, shard_info)?
                    }
                    ExpertLinear3d::SplitInterleaved { .. } => {
                        return Err(WeightsError::ShapeDisagreement {
                            key: "<split_experts>".to_string(),
                            reason: "nested SplitInterleaved is not supported".to_string(),
                        });
                    }
                };
                match (&gate_layout, &up_layout) {
                    (
                        ExpertMatrixDiskLayout::Affine { bits: bg, .. },
                        ExpertMatrixDiskLayout::Affine { bits: bu, .. },
                    ) if bg == bu => {}
                    (ExpertMatrixDiskLayout::Bf16 { .. }, ExpertMatrixDiskLayout::Bf16 { .. })
                    | (ExpertMatrixDiskLayout::F32 { .. }, ExpertMatrixDiskLayout::F32 { .. }) => {}
                    _ => {
                        return Err(WeightsError::ShapeDisagreement {
                            key: gate_layout.primary_key().to_string(),
                            reason:
                                "split gate_proj and up_proj must use identical precision and dtype"
                                    .to_string(),
                        });
                    }
                }
                let (packed_row_bytes, sb_row_bytes) = gate_layout.row_bytes();
                Ok(Self::Split {
                    gate: Box::new(gate_layout),
                    up: Box::new(up_layout),
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                })
            }
        }
    }

    fn primary_key(&self) -> &str {
        match self {
            Self::Fused(m) => m.primary_key(),
            Self::Split { gate, .. } => gate.primary_key(),
        }
    }

    fn slot_bytes_per_expert(&self) -> usize {
        match self {
            Self::Fused(m) => m.bytes_per_expert(),
            Self::Split { gate, up, .. } => gate.bytes_per_expert() + up.bytes_per_expert(),
        }
    }

    fn staging_bytes_per_expert(&self) -> usize {
        match self {
            Self::Fused(_) => 0,
            Self::Split { gate, up, .. } => gate.bytes_per_expert() + up.bytes_per_expert(),
        }
    }

    fn spans_for(
        &self,
        expert_id: usize,
        num_experts: usize,
        shard_info: &[(PathBuf, u64)],
    ) -> Result<ExpertW13Spans, WeightsError> {
        match self {
            Self::Fused(m) => Ok(ExpertW13Spans::Fused(m.spans_for(
                expert_id,
                num_experts,
                shard_info,
            )?)),
            Self::Split {
                gate,
                up,
                half_rows,
                packed_row_bytes,
                sb_row_bytes,
            } => Ok(ExpertW13Spans::Split {
                gate: gate.spans_for(expert_id, num_experts, shard_info)?,
                up: up.spans_for(expert_id, num_experts, shard_info)?,
                half_rows: *half_rows,
                packed_row_bytes: *packed_row_bytes,
                sb_row_bytes: *sb_row_bytes,
            }),
        }
    }
}

/// Validated per-layer on-disk byte-span index for routed MoE experts (`w13` and `w2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerExpertDiskIndex {
    pub num_experts: usize,
    pub w13_shape: (usize, usize),
    pub w2_shape: (usize, usize),
    pub w13_is_split: bool,
    pub bytes_per_expert: usize,
    w13_layout: ExpertW13DiskLayout,
    w2_layout: ExpertMatrixDiskLayout,
    shard_info: Arc<[(PathBuf, u64)]>,
}

impl LayerExpertDiskIndex {
    fn from_resolved(
        w13: &ExpertLinear3d,
        w2: &ExpertLinear3d,
        shard_info: Arc<[(PathBuf, u64)]>,
    ) -> Result<Self, WeightsError> {
        let (e13, w13_out, w13_in) = w13.shape();
        let (e2, w2_out, w2_in) = w2.shape();
        if e13 != e2 || w13_in != w2_out || w13_out != w2_in * 2 {
            return Err(WeightsError::ShapeDisagreement {
                key: format!("experts ({e13}, {w13_out}, {w13_in}) vs ({e2}, {w2_out}, {w2_in})"),
                reason: "w13 and w2 expert shapes disagree".to_string(),
            });
        }
        let w13_layout = ExpertW13DiskLayout::from_resolved(w13, &shard_info)?;
        let w2_layout = match w2 {
            ExpertLinear3d::Quantized(q) => ExpertMatrixDiskLayout::from_quantized(q, &shard_info)?,
            ExpertLinear3d::Dense { weight, shape } => {
                ExpertMatrixDiskLayout::from_dense(weight, *shape, &shard_info)?
            }
            ExpertLinear3d::SplitInterleaved { .. } => {
                return Err(WeightsError::ShapeDisagreement {
                    key: "<w2>".to_string(),
                    reason: "w2 cannot be SplitInterleaved".to_string(),
                });
            }
        };
        let w13_is_split = matches!(w13_layout, ExpertW13DiskLayout::Split { .. });
        let bytes_per_expert = w13_layout
            .slot_bytes_per_expert()
            .checked_add(w2_layout.bytes_per_expert())
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: shard_info
                    .first()
                    .map(|(p, _)| p.clone())
                    .unwrap_or_default(),
                key: w13_layout.primary_key().to_string(),
            })?;
        Ok(Self {
            num_experts: e13,
            w13_shape: (w13_out, w13_in),
            w2_shape: (w2_out, w2_in),
            w13_is_split,
            bytes_per_expert,
            w13_layout,
            w2_layout,
            shard_info,
        })
    }

    /// Resolve validated on-disk byte spans for `w13` of `expert_id`.
    pub fn expert_w13(&self, expert_id: usize) -> Result<ExpertW13Spans, WeightsError> {
        if expert_id >= self.num_experts {
            return Err(WeightsError::IndexOutOfBounds {
                key: self.w13_layout.primary_key().to_string(),
                index: expert_id,
                limit: self.num_experts,
            });
        }
        self.w13_layout
            .spans_for(expert_id, self.num_experts, &self.shard_info)
    }

    /// Resolve validated on-disk byte spans for `w2` of `expert_id`.
    pub fn expert_w2(&self, expert_id: usize) -> Result<ExpertWeightSpans, WeightsError> {
        if expert_id >= self.num_experts {
            return Err(WeightsError::IndexOutOfBounds {
                key: self.w2_layout.primary_key().to_string(),
                index: expert_id,
                limit: self.num_experts,
            });
        }
        self.w2_layout
            .spans_for(expert_id, self.num_experts, &self.shard_info)
    }

    fn split_staging_bytes_per_expert(&self) -> usize {
        self.w13_layout.staging_bytes_per_expert()
    }
}

/// Errors encountered while opening, validating, or reading `Inkling2Loop` weights.
#[derive(Debug)]
pub enum WeightsError {
    /// Index or `config.json` could not be read or parsed.
    Index { path: PathBuf, reason: String },
    /// Shard file I/O failure.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// Malformed safetensors shard header.
    Header { path: PathBuf, reason: String },
    /// Unsupported safetensors element dtype.
    UnknownDtype {
        path: PathBuf,
        key: String,
        dtype: String,
    },
    /// Shard header offsets disagree with shape or file size.
    CorruptSpan { path: PathBuf, key: String },
    /// Checkpoint declares an unsupported quantization mode, bit width, or group size.
    UnsupportedQuantization(String),
    /// Required tensor is absent from the checkpoint.
    MissingTensor(String),
    /// Affine quantized module is missing `.weight`, `.scales`, or `.biases`.
    IncompleteModule { base: String, missing: String },
    /// Tensor or quantized module shape/dtype disagreed with architectural expectations.
    ShapeDisagreement { key: String, reason: String },
    /// Requested row or expert index is out of bounds.
    IndexOutOfBounds {
        key: String,
        index: usize,
        limit: usize,
    },
}

impl fmt::Display for WeightsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Index { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Header { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::UnknownDtype { path, key, dtype } => {
                write!(
                    formatter,
                    "{}: tensor '{key}' uses unsupported dtype '{dtype}'",
                    path.display()
                )
            }
            Self::CorruptSpan { path, key } => write!(
                formatter,
                "{}: tensor '{key}' byte span disagrees with shape or file size",
                path.display()
            ),
            Self::UnsupportedQuantization(reason) => {
                write!(formatter, "unsupported quantization: {reason}")
            }
            Self::MissingTensor(key) => {
                write!(formatter, "checkpoint is missing required tensor '{key}'")
            }
            Self::IncompleteModule { base, missing } => {
                write!(
                    formatter,
                    "quantized module '{base}' is missing '{missing}'"
                )
            }
            Self::ShapeDisagreement { key, reason } => {
                write!(formatter, "tensor '{key}' shape/dtype mismatch: {reason}")
            }
            Self::IndexOutOfBounds { key, index, limit } => {
                write!(
                    formatter,
                    "index {index} out of bounds 0..{limit} on tensor '{key}'"
                )
            }
        }
    }
}

impl std::error::Error for WeightsError {}

fn check_quantization_spec(
    context: &str,
    mode: &str,
    bits: u32,
    group_size: usize,
) -> Result<(), WeightsError> {
    if mode != QUANT_MODE || QuantBits::from_u32(bits).is_none() || group_size != QUANT_GROUP {
        return Err(WeightsError::UnsupportedQuantization(format!(
            "{context}: mode '{mode}', {bits} bits, group_size {group_size} (expected affine 4/5/6/8-bit group 64)"
        )));
    }
    Ok(())
}

fn validate_quantization(q: &Quantization) -> Result<(), WeightsError> {
    check_quantization_spec("base", &q.mode, q.bits, q.group_size)?;
    for (module, spec) in &q.overrides {
        if let Some(mq) = spec {
            check_quantization_spec(module, &mq.mode, mq.bits, mq.group_size)?;
        }
    }
    Ok(())
}

/// Inspect `config.json` in `directory` for optional MLX quantization metadata.
/// If `config.json` is absent or carries no quantization block, defaults to [`CheckpointPrecision::Bf16`].
fn read_directory_precision(directory: &Path) -> Result<CheckpointPrecision, WeightsError> {
    let config_path = directory.join("config.json");
    if !config_path.is_file() {
        return Ok(CheckpointPrecision::Bf16);
    }
    let bytes = std::fs::read(&config_path).map_err(|error| WeightsError::Index {
        path: config_path.clone(),
        reason: format!("cannot read config.json: {error}"),
    })?;
    let doc: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|error| WeightsError::Index {
            path: config_path.clone(),
            reason: format!("config.json is not valid JSON: {error}"),
        })?;

    let Some(quant_val) = doc
        .get("quantization")
        .or_else(|| doc.get("quantization_config"))
    else {
        return Ok(CheckpointPrecision::Bf16);
    };
    if quant_val.is_null() {
        return Ok(CheckpointPrecision::Bf16);
    }
    let quant_obj = quant_val.as_object().ok_or_else(|| {
        WeightsError::UnsupportedQuantization(
            "quantization block in config.json must be a JSON object".to_string(),
        )
    })?;

    // Explicitly refuse non-affine schemes such as ModelOpt NVFP4 (`quant_method: "modelopt"`).
    if let Some(method) = quant_obj.get("quant_method").and_then(|v| v.as_str()) {
        if method != QUANT_MODE {
            let algo = quant_obj
                .get("quant_algo")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            return Err(WeightsError::UnsupportedQuantization(format!(
                "quant_method '{method}' (algo '{algo}'); expected MLX/Genie affine group-64 or unquantized BF16"
            )));
        }
    }

    let mode = match quant_obj.get("mode") {
        None | Some(serde_json::Value::Null) => QUANT_MODE.to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| {
                WeightsError::UnsupportedQuantization("quantization.mode must be a string".into())
            })?
            .to_string(),
    };
    let bits = quant_obj
        .get("bits")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            WeightsError::UnsupportedQuantization(
                "quantization.bits is missing or not an integer".into(),
            )
        })? as u32;
    let group_size = quant_obj
        .get("group_size")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            WeightsError::UnsupportedQuantization(
                "quantization.group_size is missing or not an integer".into(),
            )
        })? as usize;

    check_quantization_spec("config.json", &mode, bits, group_size)?;

    let mut overrides = BTreeMap::new();
    for (field, value) in quant_obj {
        if matches!(
            field.as_str(),
            "mode" | "bits" | "group_size" | "quant_method"
        ) {
            continue;
        }
        match value {
            serde_json::Value::Bool(false) => {
                overrides.insert(field.clone(), None);
            }
            serde_json::Value::Bool(true) => {
                return Err(WeightsError::UnsupportedQuantization(format!(
                    "module override '{field}' boolean must be false"
                )));
            }
            serde_json::Value::Object(ov) => {
                let ov_mode = match ov.get("mode") {
                    None | Some(serde_json::Value::Null) => mode.as_str(),
                    Some(v) => v.as_str().ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "module override '{field}' mode must be a string"
                        ))
                    })?,
                };
                let ov_bits = match ov.get("bits") {
                    None => bits,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "module override '{field}' bits must be an integer"
                        ))
                    })? as u32,
                };
                let ov_group = match ov.get("group_size") {
                    None => group_size,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "module override '{field}' group_size must be an integer"
                        ))
                    })? as usize,
                };
                check_quantization_spec(field, ov_mode, ov_bits, ov_group)?;
                overrides.insert(
                    field.clone(),
                    Some(ModuleQuantization {
                        mode: ov_mode.to_string(),
                        bits: ov_bits,
                        group_size: ov_group,
                    }),
                );
            }
            other => {
                return Err(WeightsError::UnsupportedQuantization(format!(
                    "module override '{field}' must be false or an object, got {other}"
                )));
            }
        }
    }

    Ok(CheckpointPrecision::Affine(Quantization {
        mode,
        bits,
        group_size,
        overrides,
    }))
}

fn parse_shard_header(
    path: &Path,
    shard_index: usize,
) -> Result<BTreeMap<String, TensorMeta>, WeightsError> {
    let mut file = File::open(path).map_err(|source| WeightsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(WeightsError::Header {
            path: path.to_path_buf(),
            reason: "file is shorter than 8-byte safetensors header length".to_string(),
        });
    }

    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)
        .map_err(|source| WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_bytes);
    let data_start = 8u64
        .checked_add(header_len)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| WeightsError::Header {
            path: path.to_path_buf(),
            reason: "declared header length exceeds file size".to_string(),
        })?;
    let header_usize = usize::try_from(header_len).map_err(|_| WeightsError::Header {
        path: path.to_path_buf(),
        reason: "header length overflows usize".to_string(),
    })?;

    let mut header_buf = vec![0u8; header_usize];
    file.read_exact(&mut header_buf)
        .map_err(|source| WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_buf)
        .map_err(|err| WeightsError::Header {
            path: path.to_path_buf(),
            reason: format!("header is not a valid JSON object: {err}"),
        })?;

    let mut tensors = BTreeMap::new();
    for (key, value) in raw_map {
        if key == "__metadata__" || key.starts_with(PAD_PREFIX) {
            continue;
        }
        let entry: RawHeaderEntry =
            serde_json::from_value(value).map_err(|err| WeightsError::Header {
                path: path.to_path_buf(),
                reason: format!("malformed header entry '{key}': {err}"),
            })?;
        let dtype = Dtype::parse(&entry.dtype).ok_or_else(|| WeightsError::UnknownDtype {
            path: path.to_path_buf(),
            key: key.clone(),
            dtype: entry.dtype.clone(),
        })?;
        if entry.data_offsets[1] < entry.data_offsets[0] {
            return Err(WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key,
            });
        }
        let span_u64 = entry.data_offsets[1] - entry.data_offsets[0];
        let span_usize = usize::try_from(span_u64).map_err(|_| WeightsError::CorruptSpan {
            path: path.to_path_buf(),
            key: key.clone(),
        })?;
        let expected_bytes = Dtype::checked_elements(&entry.shape)
            .and_then(|el| el.checked_mul(dtype.width()))
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key: key.clone(),
            })?;
        if expected_bytes != span_usize {
            return Err(WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key,
            });
        }
        let file_offset = data_start
            .checked_add(entry.data_offsets[0])
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key: key.clone(),
            })?;
        let file_end = data_start
            .checked_add(entry.data_offsets[1])
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key: key.clone(),
            })?;
        if file_end > file_len {
            return Err(WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key,
            });
        }

        tensors.insert(
            key.clone(),
            TensorMeta {
                name: key,
                shard_index,
                dtype,
                shape: entry.shape,
                file_offset,
                byte_len: span_usize,
            },
        );
    }
    Ok(tensors)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn decode_float_bytes(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, &'static str> {
    match dtype {
        Dtype::Bf16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(*chunk)));
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        Dtype::U32 | Dtype::U8 => Err("expected floating-point tensor (BF16, F16, or F32)"),
    }
}

/// Unpack and dequantize `rows * in_features` affine group-64 weights matching
/// `mlx.core.dequantize` (`value = q * scale + bias`).
pub fn dequantize_affine_block(
    bits: QuantBits,
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    rows: usize,
    in_features: usize,
) -> Result<Vec<f32>, WeightsError> {
    if !in_features.is_multiple_of(QUANT_GROUP) {
        return Err(WeightsError::UnsupportedQuantization(format!(
            "in_features ({in_features}) is not divisible by group {QUANT_GROUP}"
        )));
    }
    let groups_per_row = in_features / QUANT_GROUP;
    let row_packed_bytes = bits.packed_words(in_features) * 4;
    let row_sb_bytes = groups_per_row * 2;

    if packed_bytes.len() != rows * row_packed_bytes
        || scales_bytes.len() != rows * row_sb_bytes
        || biases_bytes.len() != rows * row_sb_bytes
    {
        return Err(WeightsError::ShapeDisagreement {
            key: "<affine>".to_string(),
            reason: "packed/scales/biases byte buffer lengths disagree with shape".to_string(),
        });
    }

    let mut out = vec![0.0f32; rows * in_features];
    let mut row_codes = vec![0u8; in_features];

    for r in 0..rows {
        let p_row = &packed_bytes[r * row_packed_bytes..(r + 1) * row_packed_bytes];
        let s_row = &scales_bytes[r * row_sb_bytes..(r + 1) * row_sb_bytes];
        let b_row = &biases_bytes[r * row_sb_bytes..(r + 1) * row_sb_bytes];

        match bits {
            QuantBits::Q4 => {
                for (i, &byte) in p_row.iter().enumerate() {
                    row_codes[2 * i] = byte & 0x0f;
                    row_codes[2 * i + 1] = (byte >> 4) & 0x0f;
                }
            }
            QuantBits::Q5 => {
                for (grp_idx, &[b0, b1, b2, b3, b4]) in p_row.as_chunks::<5>().0.iter().enumerate()
                {
                    let base = grp_idx * 8;
                    row_codes[base] = b0 & 0x1f;
                    row_codes[base + 1] = ((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3);
                    row_codes[base + 2] = (b1 >> 2) & 0x1f;
                    row_codes[base + 3] = ((b1 >> 7) & 0x01) | ((b2 & 0x0f) << 1);
                    row_codes[base + 4] = ((b2 >> 4) & 0x0f) | ((b3 & 0x01) << 4);
                    row_codes[base + 5] = (b3 >> 1) & 0x1f;
                    row_codes[base + 6] = ((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2);
                    row_codes[base + 7] = (b4 >> 3) & 0x1f;
                }
            }
            QuantBits::Q6 => {
                for (grp_idx, &[b0, b1, b2]) in p_row.as_chunks::<3>().0.iter().enumerate() {
                    let base = grp_idx * 4;
                    row_codes[base] = b0 & 0x3f;
                    row_codes[base + 1] = ((b0 >> 6) & 0x03) | ((b1 & 0x0f) << 2);
                    row_codes[base + 2] = ((b1 >> 4) & 0x0f) | ((b2 & 0x03) << 4);
                    row_codes[base + 3] = (b2 >> 2) & 0x3f;
                }
            }
            QuantBits::Q8 => {
                row_codes.copy_from_slice(p_row);
            }
        }

        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for g in 0..groups_per_row {
            let scale = bf16_to_f32(u16::from_le_bytes([s_row[2 * g], s_row[2 * g + 1]]));
            let bias = bf16_to_f32(u16::from_le_bytes([b_row[2 * g], b_row[2 * g + 1]]));
            let g_codes = &row_codes[g * QUANT_GROUP..(g + 1) * QUANT_GROUP];
            let g_dst = &mut dst_row[g * QUANT_GROUP..(g + 1) * QUANT_GROUP];
            for (dst, &q) in g_dst.iter_mut().zip(g_codes.iter()) {
                *dst = f32::from(q) * scale + bias;
            }
        }
    }
    Ok(out)
}

fn update_framed(hasher: &mut Sha256, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(len.to_be_bytes());
    hasher.update(bytes);
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Validated safetensors directory handle for `Inkling2Loop` checkpoints.
#[derive(Debug, Clone)]
pub struct Inkling2Weights {
    directory: PathBuf,
    precision: CheckpointPrecision,
    shard_paths: Vec<PathBuf>,
    tensors: BTreeMap<String, TensorMeta>,
}

impl Inkling2Weights {
    /// Open and validate a checkpoint directory supporting:
    /// 1. Genie converted directories (`index.json`)
    /// 2. Sharded MLX / HF directories (`model.safetensors.index.json`)
    /// 3. Single-file MLX / HF directories (`model.safetensors` or `model-00001-of-00001.safetensors`)
    pub fn open(directory: &Path) -> Result<Self, WeightsError> {
        let genie_idx = directory.join("index.json");
        let hf_idx = directory.join("model.safetensors.index.json");
        let single_a = directory.join("model.safetensors");
        let single_b = directory.join("model-00001-of-00001.safetensors");

        let (precision, shard_names, declared_map) = if genie_idx.is_file() {
            let bytes = std::fs::read(&genie_idx).map_err(|err| WeightsError::Index {
                path: genie_idx.clone(),
                reason: format!("cannot read index.json: {err}"),
            })?;
            let parsed: GenieIndex =
                serde_json::from_slice(&bytes).map_err(|err| WeightsError::Index {
                    path: genie_idx.clone(),
                    reason: format!("invalid index.json: {err}"),
                })?;
            validate_quantization(&parsed.metadata.quantization)?;
            let mut names: Vec<String> = parsed.weight_map.values().cloned().collect();
            names.sort();
            names.dedup();
            (
                CheckpointPrecision::Affine(parsed.metadata.quantization),
                names,
                Some(parsed.weight_map),
            )
        } else if hf_idx.is_file() {
            let bytes = std::fs::read(&hf_idx).map_err(|err| WeightsError::Index {
                path: hf_idx.clone(),
                reason: format!("cannot read model.safetensors.index.json: {err}"),
            })?;
            let parsed: HfSafetensorsIndex =
                serde_json::from_slice(&bytes).map_err(|err| WeightsError::Index {
                    path: hf_idx.clone(),
                    reason: format!("invalid model.safetensors.index.json: {err}"),
                })?;
            let precision = read_directory_precision(directory)?;
            let mut names: Vec<String> = parsed.weight_map.values().cloned().collect();
            names.sort();
            names.dedup();
            (precision, names, Some(parsed.weight_map))
        } else if single_a.is_file() {
            let precision = read_directory_precision(directory)?;
            (precision, vec!["model.safetensors".to_string()], None)
        } else if single_b.is_file() {
            let precision = read_directory_precision(directory)?;
            (
                precision,
                vec!["model-00001-of-00001.safetensors".to_string()],
                None,
            )
        } else {
            return Err(WeightsError::Index {
                path: genie_idx,
                reason:
                    "neither index.json, model.safetensors.index.json, nor model.safetensors exists"
                        .to_string(),
            });
        };

        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut all_shard_tensors = Vec::with_capacity(shard_names.len());
        for (idx, shard_name) in shard_names.iter().enumerate() {
            let shard_path = directory.join(shard_name);
            let parsed = parse_shard_header(&shard_path, idx)?;
            shard_paths.push(shard_path);
            all_shard_tensors.push(parsed);
        }

        let mut tensors = BTreeMap::new();
        if let Some(weight_map) = declared_map {
            for (tensor_key, owner_name) in weight_map {
                if tensor_key.starts_with(PAD_PREFIX) {
                    continue;
                }
                let shard_idx = shard_names
                    .binary_search(&owner_name)
                    .map_err(|_| WeightsError::MissingTensor(tensor_key.clone()))?;
                let meta = all_shard_tensors[shard_idx]
                    .get(&tensor_key)
                    .cloned()
                    .ok_or(WeightsError::MissingTensor(tensor_key.clone()))?;
                tensors.insert(tensor_key, meta);
            }
        } else if let Some(single_map) = all_shard_tensors.into_iter().next() {
            tensors = single_map;
        }

        Ok(Self {
            directory: directory.to_path_buf(),
            precision,
            shard_paths,
            tensors,
        })
    }

    /// Directory this checkpoint was opened from.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Declared precision regime (`Affine` or `Bf16`).
    pub fn precision(&self) -> &CheckpointPrecision {
        &self.precision
    }

    /// Ordered shard paths resolved at `open`.
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Map each shard copy-on-write for zero-copy Metal GPU buffer views.
    ///
    /// Shards that fail to map (for example zero-length files) return `None`
    /// so callers fall back transparently to [`Self::read_slice`].
    pub(crate) fn map_shards(&self) -> Vec<Option<crate::mmap::MappedShard>> {
        self.shard_paths
            .iter()
            .map(|path| crate::mmap::MappedShard::open(path).ok())
            .collect()
    }

    /// Number of indexed tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// True if no tensors are indexed.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Look up tensor metadata by exact key.
    pub fn tensor(&self, key: &str) -> Option<&TensorMeta> {
        self.tensors.get(key)
    }

    /// Look up the first tensor matching any candidate key in `candidates`.
    pub fn tensor_any(&self, candidates: &[&str]) -> Option<&TensorMeta> {
        candidates.iter().find_map(|&k| self.tensors.get(k))
    }

    /// Compute a deterministic, length-framed SHA-256 identity over the
    /// checkpoint's quantization specification and ordered shard bytes.
    pub fn weight_identity(&self) -> Result<String, WeightsError> {
        let mut hasher = Sha256::new();
        update_framed(&mut hasher, WEIGHT_IDENTITY_VERSION.as_bytes());

        match &self.precision {
            CheckpointPrecision::Bf16 => {
                update_framed(&mut hasher, b"bf16");
            }
            CheckpointPrecision::Affine(q) => {
                update_framed(&mut hasher, q.mode.as_bytes());
                update_framed(&mut hasher, &q.bits.to_be_bytes());
                update_framed(&mut hasher, &(q.group_size as u64).to_be_bytes());
                update_framed(&mut hasher, &(q.overrides.len() as u64).to_be_bytes());
                for (module, spec) in &q.overrides {
                    update_framed(&mut hasher, module.as_bytes());
                    match spec {
                        None => update_framed(&mut hasher, &[0u8]),
                        Some(mq) => {
                            update_framed(&mut hasher, &[1u8]);
                            update_framed(&mut hasher, mq.mode.as_bytes());
                            update_framed(&mut hasher, &mq.bits.to_be_bytes());
                            update_framed(&mut hasher, &(mq.group_size as u64).to_be_bytes());
                        }
                    }
                }
            }
        }

        let mut buf = vec![0u8; DIGEST_CHUNK_BYTES];
        for path in &self.shard_paths {
            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            update_framed(&mut hasher, file_name.as_bytes());

            let mut file = File::open(path).map_err(|source| WeightsError::Io {
                path: path.clone(),
                source,
            })?;
            loop {
                let n = file.read(&mut buf).map_err(|source| WeightsError::Io {
                    path: path.clone(),
                    source,
                })?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }

        let digest: [u8; 32] = hasher.finalize().into();
        Ok(hex_encode(&digest))
    }

    /// Read a raw byte sub-slice `[rel_offset .. rel_offset + len]` from `meta`.
    pub fn read_slice(
        &self,
        meta: &TensorMeta,
        rel_offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, WeightsError> {
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: self.shard_paths[meta.shard_index].clone(),
                key: meta.name.clone(),
            })?;
        if end > meta.byte_len {
            return Err(WeightsError::CorruptSpan {
                path: self.shard_paths[meta.shard_index].clone(),
                key: meta.name.clone(),
            });
        }
        let path = &self.shard_paths[meta.shard_index];
        let mut file = File::open(path).map_err(|source| WeightsError::Io {
            path: path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(meta.file_offset + rel_offset as u64))
            .map_err(|source| WeightsError::Io {
                path: path.clone(),
                source,
            })?;
        let mut out = vec![0u8; len];
        file.read_exact(&mut out)
            .map_err(|source| WeightsError::Io {
                path: path.clone(),
                source,
            })?;
        Ok(out)
    }

    /// Read a floating-point tensor (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
    pub fn read_f32(&self, meta: &TensorMeta) -> Result<Vec<f32>, WeightsError> {
        let bytes = self.read_slice(meta, 0, meta.byte_len)?;
        decode_float_bytes(meta.dtype, &bytes).map_err(|reason| WeightsError::ShapeDisagreement {
            key: meta.name.clone(),
            reason: reason.to_string(),
        })
    }

    /// Dequantize or decode an entire [`Linear2d`] matrix (`[out, in]`) into `Vec<f32>`.
    pub fn read_linear_2d_f32(&self, linear: &Linear2d) -> Result<Vec<f32>, WeightsError> {
        match linear {
            Linear2d::Dense { weight, .. } => self.read_f32(weight),
            Linear2d::Quantized(q) => {
                let p = self.read_slice(&q.packed, 0, q.packed.byte_len)?;
                let s = self.read_slice(&q.scales, 0, q.scales.byte_len)?;
                let b = self.read_slice(&q.biases, 0, q.biases.byte_len)?;
                dequantize_affine_block(q.bits, &p, &s, &b, q.shape.0, q.shape.1)
            }
        }
    }

    /// Decode a single output row `row_index` (`[in_features]`) from `linear`
    /// without reading the rest of the matrix (used for fast token embeddings).
    pub fn read_linear_2d_row_f32(
        &self,
        linear: &Linear2d,
        row_index: usize,
    ) -> Result<Vec<f32>, WeightsError> {
        let (rows, cols) = linear.shape();
        if row_index >= rows {
            let key = match linear {
                Linear2d::Dense { weight, .. } => weight.name.clone(),
                Linear2d::Quantized(q) => q.packed.name.clone(),
            };
            return Err(WeightsError::IndexOutOfBounds {
                key,
                index: row_index,
                limit: rows,
            });
        }
        match linear {
            Linear2d::Dense { weight, .. } => {
                let row_bytes = cols * weight.dtype.width();
                let raw = self.read_slice(weight, row_index * row_bytes, row_bytes)?;
                decode_float_bytes(weight.dtype, &raw).map_err(|reason| {
                    WeightsError::ShapeDisagreement {
                        key: weight.name.clone(),
                        reason: reason.to_string(),
                    }
                })
            }
            Linear2d::Quantized(q) => {
                let p_stride = q.bits.packed_words(cols) * 4;
                let sb_stride = (cols / QUANT_GROUP) * 2;
                let p = self.read_slice(&q.packed, row_index * p_stride, p_stride)?;
                let s = self.read_slice(&q.scales, row_index * sb_stride, sb_stride)?;
                let b = self.read_slice(&q.biases, row_index * sb_stride, sb_stride)?;
                dequantize_affine_block(q.bits, &p, &s, &b, 1, cols)
            }
        }
    }

    /// Decode one routed expert `expert_id` (`[out_features, in_features]`) from
    /// a 3D stacked [`ExpertLinear3d`] tensor on demand.
    pub fn read_expert_f32(
        &self,
        experts: &ExpertLinear3d,
        expert_id: usize,
    ) -> Result<Vec<f32>, WeightsError> {
        let (num_experts, out_f, in_f) = experts.shape();
        if expert_id >= num_experts {
            let key = match experts {
                ExpertLinear3d::Dense { weight, .. } => weight.name.clone(),
                ExpertLinear3d::Quantized(q) => q.packed.name.clone(),
                ExpertLinear3d::SplitInterleaved { gate, .. } => match gate.as_ref() {
                    ExpertLinear3d::Dense { weight, .. } => weight.name.clone(),
                    ExpertLinear3d::Quantized(q) => q.packed.name.clone(),
                    ExpertLinear3d::SplitInterleaved { .. } => "<split_experts>".to_string(),
                },
            };
            return Err(WeightsError::IndexOutOfBounds {
                key,
                index: expert_id,
                limit: num_experts,
            });
        }
        match experts {
            ExpertLinear3d::Dense { weight, .. } => {
                let exp_bytes = out_f * in_f * weight.dtype.width();
                let raw = self.read_slice(weight, expert_id * exp_bytes, exp_bytes)?;
                decode_float_bytes(weight.dtype, &raw).map_err(|reason| {
                    WeightsError::ShapeDisagreement {
                        key: weight.name.clone(),
                        reason: reason.to_string(),
                    }
                })
            }
            ExpertLinear3d::Quantized(q) => {
                let p_stride = out_f * q.bits.packed_words(in_f) * 4;
                let sb_stride = out_f * (in_f / QUANT_GROUP) * 2;
                let p = self.read_slice(&q.packed, expert_id * p_stride, p_stride)?;
                let s = self.read_slice(&q.scales, expert_id * sb_stride, sb_stride)?;
                let b = self.read_slice(&q.biases, expert_id * sb_stride, sb_stride)?;
                dequantize_affine_block(q.bits, &p, &s, &b, out_f, in_f)
            }
            ExpertLinear3d::SplitInterleaved { gate, up } => {
                let half_out = out_f / 2;
                let g_vals = self.read_expert_f32(gate, expert_id)?;
                let u_vals = self.read_expert_f32(up, expert_id)?;
                let mut interleaved = Vec::with_capacity(out_f * in_f);
                for r in 0..half_out {
                    interleaved.extend_from_slice(&g_vals[r * in_f..(r + 1) * in_f]);
                    interleaved.extend_from_slice(&u_vals[r * in_f..(r + 1) * in_f]);
                }
                Ok(interleaved)
            }
        }
    }

    fn effective_bits_for(&self, module_base: &str) -> Result<Option<QuantBits>, WeightsError> {
        let CheckpointPrecision::Affine(q) = &self.precision else {
            return Ok(None);
        };
        let mut best: Option<(usize, Option<&ModuleQuantization>)> = None;
        for (raw_pat, spec) in &q.overrides {
            let pat = raw_pat
                .strip_suffix(".weight")
                .or_else(|| raw_pat.strip_suffix("_weight"))
                .unwrap_or(raw_pat);
            let matches = module_base == pat
                || (module_base.starts_with(pat)
                    && matches!(module_base.as_bytes().get(pat.len()), Some(&b'.' | &b'_')))
                || module_base.ends_with(&format!(".{pat}"));
            if matches && best.is_none_or(|(len, _)| pat.len() > len) {
                best = Some((pat.len(), spec.as_ref()));
            }
        }
        match best {
            Some((_, None)) => Ok(None),
            Some((_, Some(mq))) => QuantBits::from_u32(mq.bits).map(Some).ok_or_else(|| {
                WeightsError::UnsupportedQuantization(format!("override bits={}", mq.bits))
            }),
            None => QuantBits::from_u32(q.bits).map(Some).ok_or_else(|| {
                WeightsError::UnsupportedQuantization(format!("base bits={}", q.bits))
            }),
        }
    }

    /// Resolve a 2D linear or embedding module from candidate weight keys, checking
    /// logical shape `(expected_out, expected_in)`.
    pub fn resolve_linear_2d(
        &self,
        candidates: &[&str],
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Linear2d, WeightsError> {
        let weight_meta = self
            .tensor_any(candidates)
            .cloned()
            .ok_or_else(|| WeightsError::MissingTensor(candidates[0].to_string()))?;

        let base = weight_meta
            .name
            .strip_suffix(".weight")
            .or_else(|| weight_meta.name.strip_suffix("_weight"))
            .unwrap_or(&weight_meta.name);
        let scales_opt = self
            .tensor(&format!("{base}.scales"))
            .or_else(|| self.tensor(&format!("{base}_scales")))
            .cloned();
        let biases_opt = self
            .tensor(&format!("{base}.biases"))
            .or_else(|| self.tensor(&format!("{base}_biases")))
            .cloned();

        let is_float_dtype = matches!(weight_meta.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32);
        let override_bits = self.effective_bits_for(base)?;

        // Dense unquantized module when checkpoint is BF16, overridden `false`, or
        // stored directly as BF16/F16/F32 with no scales/biases (e.g. MLX router gates
        // and message-gate projections).
        if is_float_dtype && scales_opt.is_none() && biases_opt.is_none() {
            if weight_meta.shape != [expected_out, expected_in] {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight_meta.name,
                    reason: format!(
                        "expected [{expected_out}, {expected_in}], found {:?}",
                        weight_meta.shape
                    ),
                });
            }
            return Ok(Linear2d::Dense {
                weight: weight_meta,
                shape: (expected_out, expected_in),
            });
        }

        let bits = override_bits.ok_or_else(|| WeightsError::ShapeDisagreement {
            key: weight_meta.name.clone(),
            reason: format!(
                "module marked unquantized BF16, but dtype is {:?} with scales={}",
                weight_meta.dtype,
                scales_opt.is_some()
            ),
        })?;

        let scales = scales_opt.ok_or_else(|| WeightsError::IncompleteModule {
            base: base.to_string(),
            missing: "scales".to_string(),
        })?;
        let biases = biases_opt.ok_or_else(|| WeightsError::IncompleteModule {
            base: base.to_string(),
            missing: "biases".to_string(),
        })?;

        if weight_meta.dtype != Dtype::U32 {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "packed affine weight must be U32, got {:?}",
                    weight_meta.dtype
                ),
            });
        }
        if scales.dtype != Dtype::Bf16 || biases.dtype != Dtype::Bf16 {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "affine scales/biases must be BF16, got {:?}/{:?}",
                    scales.dtype, biases.dtype
                ),
            });
        }

        let &[out_f, packed_w, ref tail @ ..] = weight_meta.shape.as_slice() else {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!("expected rank-2 packed tensor, got {:?}", weight_meta.shape),
            });
        };
        if tail.iter().any(|&d| d != 1) {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!("unexpected trailing axes in {:?}", weight_meta.shape),
            });
        }
        if !expected_in.is_multiple_of(QUANT_GROUP) {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!("expected_in={expected_in} is not divisible by {QUANT_GROUP}"),
            });
        }
        let expected_packed_w = bits.packed_words(expected_in);
        if out_f != expected_out || packed_w != expected_packed_w {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "expected {}-bit packed [{expected_out}, {expected_packed_w}], got {:?}",
                    bits.bits(),
                    weight_meta.shape
                ),
            });
        }
        let want_sb = [expected_out, expected_in / QUANT_GROUP];
        if scales.shape != want_sb || biases.shape != want_sb {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "expected scales/biases {want_sb:?}, got {:?} and {:?}",
                    scales.shape, biases.shape
                ),
            });
        }

        Ok(Linear2d::Quantized(Quantized2d {
            bits,
            packed: weight_meta,
            scales,
            biases,
            shape: (expected_out, expected_in),
        }))
    }

    /// Resolve a 3D stacked MoE expert module (`[num_experts, out, in]`).
    pub fn resolve_experts_3d(
        &self,
        candidates: &[&str],
        num_experts: usize,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<ExpertLinear3d, WeightsError> {
        let weight_meta = self
            .tensor_any(candidates)
            .cloned()
            .ok_or_else(|| WeightsError::MissingTensor(candidates[0].to_string()))?;

        let base = weight_meta
            .name
            .strip_suffix(".weight")
            .or_else(|| weight_meta.name.strip_suffix("_weight"))
            .unwrap_or(&weight_meta.name);
        let scales_opt = self
            .tensor(&format!("{base}.scales"))
            .or_else(|| self.tensor(&format!("{base}_scales")))
            .or_else(|| self.tensor(&format!("{}_scale", weight_meta.name)))
            .cloned();
        let biases_opt = self
            .tensor(&format!("{base}.biases"))
            .or_else(|| self.tensor(&format!("{base}_biases")))
            .cloned();

        let is_float_dtype = matches!(weight_meta.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32);
        let override_bits = self.effective_bits_for(base)?;

        if is_float_dtype && scales_opt.is_none() && biases_opt.is_none() {
            if weight_meta.shape != [num_experts, expected_out, expected_in] {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight_meta.name,
                    reason: format!(
                        "expected [{num_experts}, {expected_out}, {expected_in}], found {:?}",
                        weight_meta.shape
                    ),
                });
            }
            return Ok(ExpertLinear3d::Dense {
                weight: weight_meta,
                shape: (num_experts, expected_out, expected_in),
            });
        }

        let bits = override_bits.ok_or_else(|| WeightsError::ShapeDisagreement {
            key: weight_meta.name.clone(),
            reason: format!(
                "3D expert module expected unquantized BF16, got {:?}",
                weight_meta.dtype
            ),
        })?;

        let scales = scales_opt.ok_or_else(|| WeightsError::IncompleteModule {
            base: base.to_string(),
            missing: "scales".to_string(),
        })?;
        let biases = biases_opt.ok_or_else(|| WeightsError::IncompleteModule {
            base: base.to_string(),
            missing: "biases".to_string(),
        })?;

        if weight_meta.dtype != Dtype::U32 {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "3D affine packed weight must be U32, got {:?}",
                    weight_meta.dtype
                ),
            });
        }
        if scales.dtype != Dtype::Bf16 || biases.dtype != Dtype::Bf16 {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "3D affine expert scales/biases must be BF16, got {:?}/{:?}",
                    scales.dtype, biases.dtype
                ),
            });
        }
        if !expected_in.is_multiple_of(QUANT_GROUP) {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "expert in_features={expected_in} is not divisible by {QUANT_GROUP}"
                ),
            });
        }

        let want_packed = [num_experts, expected_out, bits.packed_words(expected_in)];
        if weight_meta.shape != want_packed {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "expected {}-bit 3D packed {want_packed:?}, got {:?}",
                    bits.bits(),
                    weight_meta.shape
                ),
            });
        }
        let want_sb = [num_experts, expected_out, expected_in / QUANT_GROUP];
        if scales.shape != want_sb || biases.shape != want_sb {
            return Err(WeightsError::ShapeDisagreement {
                key: weight_meta.name,
                reason: format!(
                    "expected 3D scales/biases {want_sb:?}, got {:?} and {:?}",
                    scales.shape, biases.shape
                ),
            });
        }

        Ok(ExpertLinear3d::Quantized(Quantized3d {
            bits,
            packed: weight_meta,
            scales,
            biases,
            shape: (num_experts, expected_out, expected_in),
        }))
    }

    fn resolve_float_shape_any(
        &self,
        candidates: &[&str],
        accepted_shapes: &[&[usize]],
    ) -> Result<TensorMeta, WeightsError> {
        let meta = self
            .tensor_any(candidates)
            .cloned()
            .ok_or_else(|| WeightsError::MissingTensor(candidates[0].to_string()))?;
        if !matches!(meta.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
            return Err(WeightsError::ShapeDisagreement {
                key: meta.name,
                reason: format!("expected BF16/F16/F32 tensor, got {:?}", meta.dtype),
            });
        }
        if !accepted_shapes.contains(&meta.shape.as_slice()) {
            return Err(WeightsError::ShapeDisagreement {
                key: meta.name,
                reason: format!(
                    "expected one of {accepted_shapes:?}, found {:?}",
                    meta.shape
                ),
            });
        }
        Ok(meta)
    }

    /// Validate and map every architectural tensor required by `config` across
    /// HF/Genie (`model.llm.*`), legacy MLX (`model.language_model.*`), and
    /// `mlx-vlm` (`language_model.model.*` + split `mlp.switch_mlp.*`) layouts.
    pub fn map_architecture(
        &self,
        config: &Inkling2Config,
    ) -> Result<MappedInkling2Weights, WeightsError> {
        let t = &config.text;
        let d = t.hidden_size;
        let v_pad = t.vocab_size;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let k_sconv = t.sconv_kernel_size;
        let core_len = t.loop_config.core_end - t.loop_config.core_start;
        let rank = t.loop_config.gate_rank;

        let embed = self.resolve_linear_2d(
            &[
                "model.llm.embed.weight",
                "model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ],
            v_pad,
            d,
        )?;

        let embed_norm = self.resolve_float_shape_any(
            &[
                "model.llm.embed_norm.weight",
                "model.language_model.embed_norm.weight",
                "language_model.model.embed_norm.weight",
            ],
            &[&[d]],
        )?;

        let final_norm = self.resolve_float_shape_any(
            &[
                "model.llm.norm.weight",
                "model.language_model.norm.weight",
                "language_model.model.norm.weight",
            ],
            &[&[d]],
        )?;

        let lm_head = if t.tie_word_embeddings
            && self
                .tensor_any(&[
                    "model.llm.unembed.weight",
                    "lm_head.weight",
                    "language_model.lm_head.weight",
                ])
                .is_none()
        {
            embed.clone()
        } else {
            self.resolve_linear_2d(
                &[
                    "model.llm.unembed.weight",
                    "lm_head.weight",
                    "language_model.lm_head.weight",
                ],
                v_pad,
                d,
            )?
        };

        let output_query = self.resolve_float_shape_any(
            &[
                "model.llm.attn_res.output_query",
                "model.language_model.final_input.query",
                "language_model.model.final_input.query",
            ],
            &[&[d], &[1, d]],
        )?;

        let cross_pass_queries = if self
            .tensor_any(&[
                "model.language_model.message_input.query",
                "language_model.model.message_queries",
            ])
            .is_some()
        {
            let combined = self.resolve_float_shape_any(
                &[
                    "model.language_model.message_input.query",
                    "language_model.model.message_queries",
                ],
                &[&[core_len, 4, d]],
            )?;
            CrossPassQueries::MlxCombined(combined)
        } else {
            let q_mlp = self.resolve_float_shape_any(
                &["model.llm.middle_cycle_cross_pass_queries"],
                &[&[2 * core_len, d]],
            )?;
            let kv = self.resolve_float_shape_any(
                &["model.llm.middle_cycle_cross_pass_kv_queries"],
                &[&[2 * core_len, d]],
            )?;
            CrossPassQueries::HfSplit { q_mlp, kv }
        };

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let is_local = t.is_local_layer(l);
            let is_core = l >= t.loop_config.core_start && l < t.loop_config.core_end;

            let norm = if is_local {
                let single = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.attn_norm.weight"),
                        &format!("model.language_model.layers.{l}.input_layernorm.weight"),
                        &format!("language_model.model.layers.{l}.input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?;
                LayerInputNorm::Local(single)
            } else {
                let q = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.q_input_norm.weight"),
                        &format!("model.language_model.layers.{l}.q_input_layernorm.weight"),
                        &format!("language_model.model.layers.{l}.q_input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?;
                let k = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.k_input_norm.weight"),
                        &format!("model.language_model.layers.{l}.k_input_layernorm.weight"),
                        &format!("language_model.model.layers.{l}.k_input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?;
                let v = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.v_input_norm.weight"),
                        &format!("model.language_model.layers.{l}.v_input_layernorm.weight"),
                        &format!("language_model.model.layers.{l}.v_input_layernorm.weight"),
                    ],
                    &[&[d]],
                )?;
                LayerInputNorm::Global { q, k, v }
            };

            let attn_query = if l > 0 {
                let hf_key = format!("model.llm.attn_res.attn_queries.{}", l - 1);
                let mlx_key = format!("model.language_model.layers.{l}.attention_input.query");
                let vlm_key = format!("language_model.model.layers.{l}.attention_input.query");
                let q_meta = if is_local {
                    self.resolve_float_shape_any(&[&hf_key, &mlx_key, &vlm_key], &[&[d], &[1, d]])?
                } else {
                    self.resolve_float_shape_any(&[&hf_key, &mlx_key, &vlm_key], &[&[3, d]])?
                };
                Some(q_meta)
            } else {
                None
            };

            let mlp_query = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.attn_res.mlp_queries.{l}"),
                    &format!("model.language_model.layers.{l}.mlp_input.query"),
                    &format!("language_model.model.layers.{l}.mlp_input.query"),
                ],
                &[&[d], &[1, d]],
            )?;

            let wq = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.wq_du.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.q_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.q_proj.weight"),
                ],
                q_dim,
                d,
            )?;
            let wk = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.wk_dv.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.k_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.k_proj.weight"),
                ],
                kv_dim,
                d,
            )?;
            let wv = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.wv_dv.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.v_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.v_proj.weight"),
                ],
                kv_dim,
                d,
            )?;
            let wr = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.wr_du.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.r_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.r_proj.weight"),
                ],
                r_dim,
                d,
            )?;
            let wsink = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.attn_sink_proj.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.sink_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.sink_proj.weight"),
                ],
                t.num_attention_heads,
                d,
            )?;
            let wgate = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.gate_attn.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.gate_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.gate_proj.weight"),
                ],
                q_dim,
                d,
            )?;
            let wo = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.attn.wo_ud.weight"),
                    &format!("model.language_model.layers.{l}.self_attn.o_proj.weight"),
                    &format!("language_model.model.layers.{l}.self_attn.o_proj.weight"),
                ],
                d,
                q_dim,
            )?;

            let q_l2_clip = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.layers.{l}.attn.q_l2_clip.scale"),
                    &format!("model.language_model.layers.{l}.self_attn.q_l2_clip.scale"),
                    &format!("language_model.model.layers.{l}.self_attn.q_scale"),
                ],
                &[
                    &[t.num_attention_heads, t.head_dim],
                    &[q_dim],
                    &[t.head_dim],
                ],
            )?;
            let rel_l2_clip = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.layers.{l}.attn.rel_l2_clip.scale"),
                    &format!("model.language_model.layers.{l}.self_attn.rel_l2_clip.scale"),
                    &format!("language_model.model.layers.{l}.self_attn.rel_scale"),
                ],
                &[&[t.num_attention_heads, t.d_rel], &[r_dim], &[t.d_rel]],
            )?;
            let rel_logits_proj = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.layers.{l}.attn.rel_logits_proj.proj"),
                    &format!("model.language_model.layers.{l}.self_attn.rel_logits_proj.proj"),
                    &format!("language_model.model.layers.{l}.self_attn.rel_proj"),
                ],
                &[&[t.d_rel, t.rel_extent]],
            )?;

            let kv_sconv = if is_local {
                let k_weight = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.attn.k_sconv.weight"),
                        &format!("model.language_model.layers.{l}.self_attn.k_sconv.conv1d.weight"),
                        &format!("language_model.model.layers.{l}.self_attn.k_sconv.conv.weight"),
                    ],
                    &[
                        &[kv_dim, 1, k_sconv],
                        &[kv_dim, k_sconv, 1],
                        &[kv_dim, k_sconv],
                    ],
                )?;
                let v_weight = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.attn.v_sconv.weight"),
                        &format!("model.language_model.layers.{l}.self_attn.v_sconv.conv1d.weight"),
                        &format!("language_model.model.layers.{l}.self_attn.v_sconv.conv.weight"),
                    ],
                    &[
                        &[kv_dim, 1, k_sconv],
                        &[kv_dim, k_sconv, 1],
                        &[kv_dim, k_sconv],
                    ],
                )?;
                LayerKvShortConv::Local { k_weight, v_weight }
            } else {
                let k_static = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.attn.k_sconv.static_w"),
                        &format!("model.language_model.layers.{l}.self_attn.k_sconv.static_weight"),
                        &format!("language_model.model.layers.{l}.self_attn.k_sconv.static_weight"),
                    ],
                    &[&[k_sconv, kv_dim]],
                )?;
                let k_proj = self.resolve_linear_2d(
                    &[
                        &format!("model.llm.layers.{l}.attn.k_sconv.weight_proj"),
                        &format!("model.llm.layers.{l}.attn.k_sconv.weight_proj.weight"),
                        &format!(
                            "model.language_model.layers.{l}.self_attn.k_sconv.weight_proj.weight"
                        ),
                        &format!(
                            "language_model.model.layers.{l}.self_attn.k_sconv.weight_proj.weight"
                        ),
                    ],
                    t.num_key_value_heads * k_sconv,
                    d,
                )?;
                let v_static = self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.attn.v_sconv.static_w"),
                        &format!("model.language_model.layers.{l}.self_attn.v_sconv.static_weight"),
                        &format!("language_model.model.layers.{l}.self_attn.v_sconv.static_weight"),
                    ],
                    &[&[k_sconv, kv_dim]],
                )?;
                let v_proj = self.resolve_linear_2d(
                    &[
                        &format!("model.llm.layers.{l}.attn.v_sconv.weight_proj"),
                        &format!("model.llm.layers.{l}.attn.v_sconv.weight_proj.weight"),
                        &format!(
                            "model.language_model.layers.{l}.self_attn.v_sconv.weight_proj.weight"
                        ),
                        &format!(
                            "language_model.model.layers.{l}.self_attn.v_sconv.weight_proj.weight"
                        ),
                    ],
                    t.num_key_value_heads * k_sconv,
                    d,
                )?;
                LayerKvShortConv::Global {
                    k_static,
                    k_proj: Box::new(k_proj),
                    v_static,
                    v_proj: Box::new(v_proj),
                }
            };

            let attn_sconv = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.layers.{l}.attn_sconv.weight"),
                    &format!(
                        "model.language_model.layers.{l}.post_attention_convolution.conv1d.weight"
                    ),
                    &format!("language_model.model.layers.{l}.attn_sconv.conv.weight"),
                ],
                &[&[d, 1, k_sconv], &[d, k_sconv, 1], &[d, k_sconv]],
            )?;
            let mlp_sconv = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.layers.{l}.mlp_sconv.weight"),
                    &format!("model.language_model.layers.{l}.post_mlp_convolution.conv1d.weight"),
                    &format!("language_model.model.layers.{l}.mlp_sconv.conv.weight"),
                ],
                &[&[d, 1, k_sconv], &[d, k_sconv, 1], &[d, k_sconv]],
            )?;

            let controllers = if is_core {
                let map_ctrl = |hf_role: &str,
                                mlx_role: &str|
                 -> Result<ControllerLinearSet, WeightsError> {
                    let down = self.resolve_linear_2d(
                        &[
                            &format!("model.llm.layers.{l}.controllers.{hf_role}.down_weight"),
                            &format!("model.llm.layers.{l}.controllers.{hf_role}.down.weight"),
                            &format!(
                                "language_model.model.layers.{l}.controllers.{hf_role}.down_weight"
                            ),
                            &format!(
                                "language_model.model.layers.{l}.controllers.{hf_role}.down.weight"
                            ),
                            &format!("model.language_model.layers.{l}.{mlx_role}.down_proj.weight"),
                        ],
                        rank,
                        2 * d,
                    )?;
                    let forget = self.resolve_linear_2d(
                        &[
                            &format!("model.llm.layers.{l}.controllers.{hf_role}.forget_weight"),
                            &format!("model.llm.layers.{l}.controllers.{hf_role}.forget.weight"),
                            &format!(
                                "language_model.model.layers.{l}.controllers.{hf_role}.forget_weight"
                            ),
                            &format!(
                                "language_model.model.layers.{l}.controllers.{hf_role}.forget.weight"
                            ),
                            &format!(
                                "model.language_model.layers.{l}.{mlx_role}.forget_gate_proj.weight"
                            ),
                        ],
                        d,
                        rank,
                    )?;
                    let gain = self.resolve_linear_2d(
                        &[
                            &format!("model.llm.layers.{l}.controllers.{hf_role}.gain_weight"),
                            &format!("model.llm.layers.{l}.controllers.{hf_role}.gain.weight"),
                            &format!(
                                "language_model.model.layers.{l}.controllers.{hf_role}.gain_weight"
                            ),
                            &format!(
                                "language_model.model.layers.{l}.controllers.{hf_role}.gain.weight"
                            ),
                            &format!(
                                "model.language_model.layers.{l}.{mlx_role}.message_gate_proj.weight"
                            ),
                        ],
                        d,
                        rank,
                    )?;
                    Ok(ControllerLinearSet { down, forget, gain })
                };

                Some(MappedLayerControllers {
                    attn: map_ctrl("attn", "q_message_gate")?,
                    k: map_ctrl("k", "k_message_gate")?,
                    v: map_ctrl("v", "v_message_gate")?,
                    mlp: map_ctrl("mlp", "mlp_message_gate")?,
                })
            } else {
                None
            };

            let mlp_norm = self.resolve_float_shape_any(
                &[
                    &format!("model.llm.layers.{l}.mlp_norm.weight"),
                    &format!("model.language_model.layers.{l}.post_attention_layernorm.weight"),
                    &format!("language_model.model.layers.{l}.post_attention_layernorm.weight"),
                ],
                &[&[d]],
            )?;

            let router_gate = self.resolve_linear_2d(
                &[
                    &format!("model.llm.layers.{l}.mlp.gate.weight"),
                    &format!("model.language_model.layers.{l}.mlp.gate.weight"),
                    &format!("language_model.model.layers.{l}.mlp.gate_weight"),
                ],
                t.n_routed_experts,
                d,
            )?;

            let router_bias = if t.use_gate_bias {
                Some(self.resolve_float_shape_any(
                    &[
                        &format!("model.llm.layers.{l}.mlp.gate.bias"),
                        &format!(
                            "model.language_model.layers.{l}.mlp.gate.e_score_correction_bias"
                        ),
                        &format!("language_model.model.layers.{l}.mlp.e_score_correction_bias"),
                    ],
                    &[&[t.n_routed_experts]],
                )?)
            } else {
                None
            };

            let (experts_w13, experts_w2) =
                self.resolve_layer_experts_3d(l, t.n_routed_experts, t.intermediate_size, d)?;

            layers.push(MappedLayerWeights {
                norm,
                attn_query,
                mlp_query,
                wq,
                wk,
                wv,
                wr,
                wsink,
                wgate,
                wo,
                q_l2_clip,
                rel_l2_clip,
                rel_logits_proj,
                kv_sconv,
                attn_sconv,
                mlp_sconv,
                controllers,
                mlp_norm,
                router_gate,
                router_bias,
                experts_w13,
                experts_w2,
            });
        }

        Ok(MappedInkling2Weights {
            embed,
            embed_norm,
            final_norm,
            lm_head,
            output_query,
            cross_pass_queries,
            layers,
        })
    }

    /// Resolve and validate all `inkling2_vision` ViT + projector tensors when present.
    ///
    /// Supports all four checkpoint naming conventions:
    /// 1. `vision_tower.` + `vision_tower.{proj_in,proj_out}` (MLX `mlx-q4-dynamic`)
    /// 2. `model.vision_tower.` + `model.vision_tower.merger.linear_{1,2}` (HF transformers)
    /// 3. `model.visual.backbone.` + `model.visual.{proj_in,proj_out}` (Genie / release)
    /// 4. `vision_tower.backbone.` + `vision_tower.{proj_in,proj_out}` (backbone-prefixed MLX)
    ///
    /// Returns `Ok(None)` when no vision tensors exist in the checkpoint.
    pub fn map_vision(
        &self,
        config: &Inkling2VisionConfig,
    ) -> Result<Option<MappedVisionWeights>, WeightsError> {
        struct Scheme {
            tower: &'static str,
            projector: &'static str,
            release: bool,
        }
        const SCHEMES: [Scheme; 4] = [
            Scheme {
                tower: "vision_tower.",
                projector: "vision_tower.",
                release: false,
            },
            Scheme {
                tower: "model.vision_tower.",
                projector: "",
                release: false,
            },
            Scheme {
                tower: "model.visual.backbone.",
                projector: "model.visual.",
                release: true,
            },
            Scheme {
                tower: "vision_tower.backbone.",
                projector: "vision_tower.",
                release: true,
            },
        ];

        let Some(scheme) = SCHEMES.iter().find(|s| {
            self.tensor(&format!("{}embeddings.patch_embedding.weight", s.tower))
                .is_some()
        }) else {
            return Ok(None);
        };

        let hidden = config.hidden_size;
        let mlp = config.intermediate_size();
        let patch_dim = config.patch_dim();
        let pos_cells = config.posemb_grid_size * config.posemb_grid_size;
        let merged_hidden = config.merged_hidden_size();
        let proj_hidden = config.projection_hidden_dim;
        let text_hidden = config.text_hidden_size;

        let reject_quantized = |name: &str| -> Result<(), WeightsError> {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            for suffix in [".scales", ".weight_scale"] {
                let scale_key = format!("{base}{suffix}");
                if self.tensor(&scale_key).is_some() {
                    return Err(WeightsError::UnsupportedQuantization(format!(
                        "vision tensor '{name}' is quantized ({scale_key}); BF16/F16/F32 required"
                    )));
                }
            }
            Ok(())
        };

        let resolve_vis =
            |candidates: &[&str], shapes: &[&[usize]]| -> Result<TensorMeta, WeightsError> {
                for &cand in candidates {
                    if self.tensor(cand).is_some() {
                        reject_quantized(cand)?;
                    }
                }
                self.resolve_float_shape_any(candidates, shapes)
            };

        let emb = format!("{}embeddings.", scheme.tower);
        let patch_embedding = resolve_vis(
            &[&format!("{emb}patch_embedding.weight")],
            &[&[hidden, patch_dim]],
        )?;
        let position_embedding = resolve_vis(
            &[
                &format!("{emb}position_embedding"),
                &format!("{emb}position_embedding.weight"),
            ],
            &[
                &[pos_cells, hidden],
                &[config.posemb_grid_size, config.posemb_grid_size, hidden],
            ],
        )?;
        let class_embedding = resolve_vis(
            &[&format!("{emb}class_embedding")],
            &[&[hidden], &[1, hidden], &[1, 1, hidden]],
        )?;
        let cls_position_embedding = resolve_vis(
            &[&format!("{emb}cls_position_embedding")],
            &[&[hidden], &[1, hidden], &[1, 1, hidden]],
        )?;

        let pre_ln_stem = if scheme.release {
            format!("{}ln_pre", scheme.tower)
        } else {
            format!("{}pre_layernorm", scheme.tower)
        };
        let pre_layernorm_weight = resolve_vis(&[&format!("{pre_ln_stem}.weight")], &[&[hidden]])?;
        let pre_layernorm_bias = resolve_vis(&[&format!("{pre_ln_stem}.bias")], &[&[hidden]])?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            let layer = format!("{}layers.{idx}.", scheme.tower);
            let (ln1, ln2, fc1, fc2, ls1, ls2) = if scheme.release {
                (
                    "ln_1",
                    "ln_2",
                    "mlp.c_fc",
                    "mlp.c_proj",
                    "ls_1.gamma",
                    "ls_2.gamma",
                )
            } else {
                (
                    "layernorm_before",
                    "layernorm_after",
                    "mlp.fc1",
                    "mlp.fc2",
                    "lambda_1",
                    "lambda_2",
                )
            };

            blocks.push(MappedVisionBlockWeights {
                norm1_weight: resolve_vis(&[&format!("{layer}{ln1}.weight")], &[&[hidden]])?,
                norm1_bias: resolve_vis(&[&format!("{layer}{ln1}.bias")], &[&[hidden]])?,
                q_weight: resolve_vis(
                    &[&format!("{layer}self_attn.q_proj.weight")],
                    &[&[hidden, hidden]],
                )?,
                q_bias: resolve_vis(&[&format!("{layer}self_attn.q_proj.bias")], &[&[hidden]])?,
                k_weight: resolve_vis(
                    &[&format!("{layer}self_attn.k_proj.weight")],
                    &[&[hidden, hidden]],
                )?,
                k_bias: resolve_vis(&[&format!("{layer}self_attn.k_proj.bias")], &[&[hidden]])?,
                v_weight: resolve_vis(
                    &[&format!("{layer}self_attn.v_proj.weight")],
                    &[&[hidden, hidden]],
                )?,
                v_bias: resolve_vis(&[&format!("{layer}self_attn.v_proj.bias")], &[&[hidden]])?,
                out_weight: resolve_vis(
                    &[&format!("{layer}self_attn.out_proj.weight")],
                    &[&[hidden, hidden]],
                )?,
                out_bias: resolve_vis(&[&format!("{layer}self_attn.out_proj.bias")], &[&[hidden]])?,
                lambda_1: resolve_vis(&[&format!("{layer}{ls1}")], &[&[hidden]])?,
                norm2_weight: resolve_vis(&[&format!("{layer}{ln2}.weight")], &[&[hidden]])?,
                norm2_bias: resolve_vis(&[&format!("{layer}{ln2}.bias")], &[&[hidden]])?,
                fc1_weight: resolve_vis(&[&format!("{layer}{fc1}.weight")], &[&[mlp, hidden]])?,
                fc1_bias: resolve_vis(&[&format!("{layer}{fc1}.bias")], &[&[mlp]])?,
                fc2_weight: resolve_vis(&[&format!("{layer}{fc2}.weight")], &[&[hidden, mlp]])?,
                fc2_bias: resolve_vis(&[&format!("{layer}{fc2}.bias")], &[&[hidden]])?,
                lambda_2: resolve_vis(&[&format!("{layer}{ls2}")], &[&[hidden]])?,
            });
        }

        let (proj_in_stem, proj_out_stem) = if scheme.projector.is_empty() {
            (
                format!("{}merger.linear_1", scheme.tower),
                format!("{}merger.linear_2", scheme.tower),
            )
        } else {
            (
                format!("{}proj_in", scheme.projector),
                format!("{}proj_out", scheme.projector),
            )
        };
        let proj_in = resolve_vis(
            &[&format!("{proj_in_stem}.weight")],
            &[&[proj_hidden, merged_hidden]],
        )?;
        let proj_out = resolve_vis(
            &[&format!("{proj_out_stem}.weight")],
            &[&[text_hidden, proj_hidden]],
        )?;
        let proj_in_bias = if config.projector_bias {
            Some(resolve_vis(
                &[&format!("{proj_in_stem}.bias")],
                &[&[proj_hidden]],
            )?)
        } else {
            None
        };
        let proj_out_bias = if config.projector_bias {
            Some(resolve_vis(
                &[&format!("{proj_out_stem}.bias")],
                &[&[text_hidden]],
            )?)
        } else {
            None
        };

        Ok(Some(MappedVisionWeights {
            patch_embedding,
            position_embedding,
            class_embedding,
            cls_position_embedding,
            pre_layernorm_weight,
            pre_layernorm_bias,
            blocks,
            proj_in,
            proj_in_bias,
            proj_out,
            proj_out_bias,
        }))
    }

    fn resolve_layer_experts_3d(
        &self,
        layer_idx: usize,
        num_experts: usize,
        intermediate_size: usize,
        hidden_size: usize,
    ) -> Result<(ExpertLinear3d, ExpertLinear3d), WeightsError> {
        let fused_w13_cands = [
            format!("model.llm.layers.{layer_idx}.mlp.experts.w13_weight"),
            format!("model.llm.layers.{layer_idx}.mlp.experts.w13.weight"),
            format!("model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj.weight"),
        ];
        let fused_w13_refs: Vec<&str> = fused_w13_cands.iter().map(String::as_str).collect();
        let experts_w13 = if self.tensor_any(&fused_w13_refs).is_some() {
            self.resolve_experts_3d(
                &fused_w13_refs,
                num_experts,
                2 * intermediate_size,
                hidden_size,
            )?
        } else {
            let gate = self.resolve_experts_3d(
                &[
                    &format!(
                        "language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"
                    ),
                    &format!(
                        "model.language_model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"
                    ),
                ],
                num_experts,
                intermediate_size,
                hidden_size,
            )?;
            let up = self.resolve_experts_3d(
                &[
                    &format!(
                        "language_model.model.layers.{layer_idx}.mlp.switch_mlp.up_proj.weight"
                    ),
                    &format!(
                        "model.language_model.layers.{layer_idx}.mlp.switch_mlp.up_proj.weight"
                    ),
                ],
                num_experts,
                intermediate_size,
                hidden_size,
            )?;
            match (&gate, &up) {
                (ExpertLinear3d::Quantized(qg), ExpertLinear3d::Quantized(qu))
                    if qg.bits == qu.bits => {}
                (ExpertLinear3d::Dense { .. }, ExpertLinear3d::Dense { .. }) => {}
                _ => {
                    return Err(WeightsError::ShapeDisagreement {
                        key: format!(
                            "language_model.model.layers.{layer_idx}.mlp.switch_mlp.{{gate_proj,up_proj}}"
                        ),
                        reason: "split gate_proj and up_proj must use the same precision"
                            .to_string(),
                    });
                }
            }
            ExpertLinear3d::SplitInterleaved {
                gate: Box::new(gate),
                up: Box::new(up),
            }
        };
        let experts_w2 = self.resolve_experts_3d(
            &[
                &format!("model.llm.layers.{layer_idx}.mlp.experts.w2_weight"),
                &format!("model.llm.layers.{layer_idx}.mlp.experts.w2.weight"),
                &format!("model.language_model.layers.{layer_idx}.mlp.experts.down_proj.weight"),
                &format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"),
                &format!("model.language_model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"),
            ],
            num_experts,
            hidden_size,
            intermediate_size,
        )?;
        Ok((experts_w13, experts_w2))
    }

    fn infer_in_features_from_tensor(&self, meta: &TensorMeta) -> Result<usize, WeightsError> {
        if meta.shape.len() != 3 {
            return Err(WeightsError::ShapeDisagreement {
                key: meta.name.clone(),
                reason: format!("expected rank-3 3D expert tensor, got {:?}", meta.shape),
            });
        }
        if meta.dtype == Dtype::U32 {
            let base = meta
                .name
                .strip_suffix(".weight")
                .or_else(|| meta.name.strip_suffix("_weight"))
                .unwrap_or(&meta.name);
            let scales = self
                .tensor(&format!("{base}.scales"))
                .or_else(|| self.tensor(&format!("{base}_scales")))
                .or_else(|| self.tensor(&format!("{}_scale", meta.name)))
                .ok_or_else(|| WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "scales".to_string(),
                })?;
            if scales.shape.len() != 3 {
                return Err(WeightsError::ShapeDisagreement {
                    key: scales.name.clone(),
                    reason: format!("expected rank-3 scales tensor, got {:?}", scales.shape),
                });
            }
            scales.shape[2]
                .checked_mul(QUANT_GROUP)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: self.shard_paths[scales.shard_index].clone(),
                    key: scales.name.clone(),
                })
        } else {
            Ok(meta.shape[2])
        }
    }

    fn infer_layer_expert_dims(
        &self,
        layer_idx: usize,
    ) -> Result<(usize, usize, usize), WeightsError> {
        let w2_cands = [
            format!("model.llm.layers.{layer_idx}.mlp.experts.w2_weight"),
            format!("model.llm.layers.{layer_idx}.mlp.experts.w2.weight"),
            format!("model.language_model.layers.{layer_idx}.mlp.experts.down_proj.weight"),
            format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"),
            format!("model.language_model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"),
        ];
        let w2_refs: Vec<&str> = w2_cands.iter().map(String::as_str).collect();
        if let Some(w2) = self.tensor_any(&w2_refs) {
            let inter = self.infer_in_features_from_tensor(w2)?;
            return Ok((w2.shape[0], inter, w2.shape[1]));
        }

        let fused_w13_cands = [
            format!("model.llm.layers.{layer_idx}.mlp.experts.w13_weight"),
            format!("model.llm.layers.{layer_idx}.mlp.experts.w13.weight"),
            format!("model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj.weight"),
        ];
        let fused_refs: Vec<&str> = fused_w13_cands.iter().map(String::as_str).collect();
        if let Some(w13) = self.tensor_any(&fused_refs) {
            let hidden = self.infer_in_features_from_tensor(w13)?;
            if !w13.shape[1].is_multiple_of(2) {
                return Err(WeightsError::ShapeDisagreement {
                    key: w13.name.clone(),
                    reason: format!("fused w13 out_features {} must be even", w13.shape[1]),
                });
            }
            return Ok((w13.shape[0], w13.shape[1] / 2, hidden));
        }

        let gate_cands = [
            format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"),
            format!("model.language_model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"),
        ];
        let gate_refs: Vec<&str> = gate_cands.iter().map(String::as_str).collect();
        if let Some(gate) = self.tensor_any(&gate_refs) {
            let hidden = self.infer_in_features_from_tensor(gate)?;
            return Ok((gate.shape[0], gate.shape[1], hidden));
        }

        Err(WeightsError::MissingTensor(format!(
            "model.llm.layers.{layer_idx}.mlp.experts.w2_weight"
        )))
    }

    fn discover_moe_layer_count(&self) -> usize {
        let mut indices = BTreeSet::new();
        for key in self.tensors.keys() {
            if let Some((_, after_layers)) = key.split_once(".layers.") {
                if let Some((idx_str, rest)) = after_layers.split_once('.') {
                    if rest.starts_with("mlp.experts.") || rest.starts_with("mlp.switch_mlp.") {
                        if let Ok(idx) = idx_str.parse::<usize>() {
                            indices.insert(idx);
                        }
                    }
                }
            }
        }
        indices.into_iter().next_back().map_or(0, |max_l| max_l + 1)
    }

    fn config_layer_geometry(&self) -> Result<Option<(usize, usize, usize, usize)>, WeightsError> {
        let config_path = self.directory.join("config.json");
        if !config_path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&config_path).map_err(|err| WeightsError::Index {
            path: config_path.clone(),
            reason: format!("cannot read config.json: {err}"),
        })?;
        let doc: serde_json::Value =
            serde_json::from_str(&raw).map_err(|err| WeightsError::Index {
                path: config_path.clone(),
                reason: format!("config.json is not valid JSON: {err}"),
            })?;
        let has_model_cfg = doc.get("text_config").is_some()
            || doc.get("num_hidden_layers").is_some()
            || doc.get("model_type").is_some();
        if !has_model_cfg {
            return Ok(None);
        }
        let cfg = Inkling2Config::from_json(&raw).map_err(|err| WeightsError::Index {
            path: config_path,
            reason: err.to_string(),
        })?;
        Ok(Some((
            cfg.text.num_hidden_layers,
            cfg.text.n_routed_experts,
            cfg.text.intermediate_size,
            cfg.text.hidden_size,
        )))
    }

    /// Build a validated per-layer, per-expert on-disk byte-span index (`0..num_hidden_layers`)
    /// from safetensors header metadata without reading any expert payload bytes.
    pub fn build_expert_disk_index(&self) -> Result<Vec<LayerExpertDiskIndex>, WeightsError> {
        let mut shard_info = Vec::with_capacity(self.shard_paths.len());
        for path in &self.shard_paths {
            let len = std::fs::metadata(path)
                .map_err(|source| WeightsError::Io {
                    path: path.clone(),
                    source,
                })?
                .len();
            shard_info.push((path.clone(), len));
        }
        let shard_info: Arc<[(PathBuf, u64)]> = shard_info.into();

        if let Some((num_layers, num_experts, inter, hidden)) = self.config_layer_geometry()? {
            let mut out = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let (w13, w2) = self.resolve_layer_experts_3d(l, num_experts, inter, hidden)?;
                out.push(LayerExpertDiskIndex::from_resolved(
                    &w13,
                    &w2,
                    Arc::clone(&shard_info),
                )?);
            }
            return Ok(out);
        }

        let num_layers = self.discover_moe_layer_count();
        let mut out = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let (num_experts, inter, hidden) = self.infer_layer_expert_dims(l)?;
            let (w13, w2) = self.resolve_layer_experts_3d(l, num_experts, inter, hidden)?;
            out.push(LayerExpertDiskIndex::from_resolved(
                &w13,
                &w2,
                Arc::clone(&shard_info),
            )?);
        }
        Ok(out)
    }

    /// Sum of on-disk routed expert bytes across a prebuilt disk index.
    pub fn total_routed_expert_bytes_from_index(
        &self,
        layers: &[LayerExpertDiskIndex],
    ) -> Result<usize, WeightsError> {
        let mut total = 0usize;
        for layer in layers {
            let layer_bytes = layer
                .num_experts
                .checked_mul(layer.bytes_per_expert)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: self.shard_paths.first().cloned().unwrap_or_default(),
                    key: layer.w13_layout.primary_key().to_string(),
                })?;
            total = total
                .checked_add(layer_bytes)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: self.shard_paths.first().cloned().unwrap_or_default(),
                    key: layer.w13_layout.primary_key().to_string(),
                })?;
        }
        Ok(total)
    }

    /// Sum of on-disk routed expert bytes across all physical layers (`w13` + `w2`).
    pub fn total_routed_expert_bytes(&self) -> Result<usize, WeightsError> {
        let layers = self.build_expert_disk_index()?;
        self.total_routed_expert_bytes_from_index(&layers)
    }

    /// Sum of `byte_len` across all indexed non-padding tensors in this checkpoint.
    pub fn total_weight_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|meta| meta.byte_len)
            .fold(0usize, usize::saturating_add)
    }

    /// Total non-expert weight bytes computed from a prebuilt disk index.
    pub fn non_expert_weight_bytes_from_index(
        &self,
        layers: &[LayerExpertDiskIndex],
    ) -> Result<usize, WeightsError> {
        Ok(self
            .total_weight_bytes()
            .saturating_sub(self.total_routed_expert_bytes_from_index(layers)?))
    }

    /// Total non-expert weight bytes (`total_weight_bytes().saturating_sub(total_routed_expert_bytes()?)`).
    pub fn non_expert_weight_bytes(&self) -> Result<usize, WeightsError> {
        let layers = self.build_expert_disk_index()?;
        self.non_expert_weight_bytes_from_index(&layers)
    }

    /// Maximum single-expert split-interleave staging bytes across a prebuilt disk index
    /// (`0` if all layers are fused).
    pub fn max_split_expert_staging_bytes_from_index(layers: &[LayerExpertDiskIndex]) -> usize {
        layers
            .iter()
            .map(LayerExpertDiskIndex::split_staging_bytes_per_expert)
            .max()
            .unwrap_or(0)
    }

    /// Maximum single-expert split-interleave staging bytes across layers (`0` if all layers are fused).
    pub fn max_split_expert_staging_bytes(&self) -> Result<usize, WeightsError> {
        let layers = self.build_expert_disk_index()?;
        Ok(Self::max_split_expert_staging_bytes_from_index(&layers))
    }
}

/// Validated tensor handles for one `inkling2_vision` transformer block.
#[derive(Debug, Clone)]
pub struct MappedVisionBlockWeights {
    pub norm1_weight: TensorMeta,
    pub norm1_bias: TensorMeta,
    pub q_weight: TensorMeta,
    pub q_bias: TensorMeta,
    pub k_weight: TensorMeta,
    pub k_bias: TensorMeta,
    pub v_weight: TensorMeta,
    pub v_bias: TensorMeta,
    pub out_weight: TensorMeta,
    pub out_bias: TensorMeta,
    pub lambda_1: TensorMeta,
    pub norm2_weight: TensorMeta,
    pub norm2_bias: TensorMeta,
    pub fc1_weight: TensorMeta,
    pub fc1_bias: TensorMeta,
    pub fc2_weight: TensorMeta,
    pub fc2_bias: TensorMeta,
    pub lambda_2: TensorMeta,
}

/// All validated tensor handles for the `inkling2_vision` ViT encoder and 2x2 merger projector.
#[derive(Debug, Clone)]
pub struct MappedVisionWeights {
    pub patch_embedding: TensorMeta,
    pub position_embedding: TensorMeta,
    pub class_embedding: TensorMeta,
    pub cls_position_embedding: TensorMeta,
    pub pre_layernorm_weight: TensorMeta,
    pub pre_layernorm_bias: TensorMeta,
    pub blocks: Vec<MappedVisionBlockWeights>,
    pub proj_in: TensorMeta,
    pub proj_in_bias: Option<TensorMeta>,
    pub proj_out: TensorMeta,
    pub proj_out_bias: Option<TensorMeta>,
}

/// Cross-pass message query storage across HF (`q_mlp` + `kv`) vs MLX (`message_input.query`).
#[derive(Debug, Clone)]
pub enum CrossPassQueries {
    HfSplit { q_mlp: TensorMeta, kv: TensorMeta },
    MlxCombined(TensorMeta),
}

impl CrossPassQueries {
    /// Load stacked `[core_len][4 * hidden_size]` message queries in `[attn/q, k, v, mlp]` order.
    pub fn load_per_core_layer(
        &self,
        weights: &Inkling2Weights,
        core_len: usize,
        hidden_size: usize,
    ) -> Result<Vec<Vec<f32>>, WeightsError> {
        match self {
            Self::MlxCombined(meta) => {
                let all = weights.read_f32(meta)?;
                let stride = 4 * hidden_size;
                Ok((0..core_len)
                    .map(|i| all[i * stride..(i + 1) * stride].to_vec())
                    .collect())
            }
            Self::HfSplit { q_mlp, kv } => {
                let qv = weights.read_f32(q_mlp)?;
                let kvv = weights.read_f32(kv)?;
                let mut out = Vec::with_capacity(core_len);
                for i in 0..core_len {
                    let mut mq = Vec::with_capacity(4 * hidden_size);
                    mq.extend_from_slice(&qv[(2 * i) * hidden_size..(2 * i + 1) * hidden_size]);
                    mq.extend_from_slice(&kvv[(2 * i) * hidden_size..(2 * i + 1) * hidden_size]);
                    mq.extend_from_slice(
                        &kvv[(2 * i + 1) * hidden_size..(2 * i + 2) * hidden_size],
                    );
                    mq.extend_from_slice(&qv[(2 * i + 1) * hidden_size..(2 * i + 2) * hidden_size]);
                    out.push(mq);
                }
                Ok(out)
            }
        }
    }
}

/// Per-layer pre-attention RMSNorm weights (`attn_norm` on local SWA layers,
/// separate `q/k/v_input_norm` on global layers).
#[derive(Debug, Clone)]
pub enum LayerInputNorm {
    Local(TensorMeta),
    Global {
        q: TensorMeta,
        k: TensorMeta,
        v: TensorMeta,
    },
}

/// Per-layer K/V causal short-convolution weights.
#[derive(Debug, Clone)]
pub enum LayerKvShortConv {
    Local {
        k_weight: TensorMeta,
        v_weight: TensorMeta,
    },
    Global {
        k_static: TensorMeta,
        k_proj: Box<Linear2d>,
        v_static: TensorMeta,
        v_proj: Box<Linear2d>,
    },
}

impl LayerKvShortConv {
    /// Load static K and V short-convolution weights normalized to `[kv_dim, K]` oldest-to-newest order.
    pub fn load_static_kv(
        &self,
        weights: &Inkling2Weights,
        kv_dim: usize,
        kernel_size: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), WeightsError> {
        match self {
            Self::Local { k_weight, v_weight } => {
                Ok((weights.read_f32(k_weight)?, weights.read_f32(v_weight)?))
            }
            Self::Global {
                k_static, v_static, ..
            } => {
                let ks = weights.read_f32(k_static)?;
                let vs = weights.read_f32(v_static)?;
                let kt =
                    transpose_global_static_weights(&ks, kernel_size, kv_dim).map_err(|e| {
                        WeightsError::ShapeDisagreement {
                            key: k_static.name.clone(),
                            reason: e.to_string(),
                        }
                    })?;
                let vt =
                    transpose_global_static_weights(&vs, kernel_size, kv_dim).map_err(|e| {
                        WeightsError::ShapeDisagreement {
                            key: v_static.name.clone(),
                            reason: e.to_string(),
                        }
                    })?;
                Ok((kt, vt))
            }
        }
    }
}

/// One rank-`R` controller's `{down, forget, gain}` projections.
#[derive(Debug, Clone)]
pub struct ControllerLinearSet {
    pub down: Linear2d,
    pub forget: Linear2d,
    pub gain: Linear2d,
}

/// Four loop message controllers (`attn/q`, `k`, `v`, `mlp`) on a middle-cycle physical layer.
#[derive(Debug, Clone)]
pub struct MappedLayerControllers {
    pub attn: ControllerLinearSet,
    pub k: ControllerLinearSet,
    pub v: ControllerLinearSet,
    pub mlp: ControllerLinearSet,
}

/// All validated tensor handles for one physical `Inkling2Loop` layer.
#[derive(Debug, Clone)]
pub struct MappedLayerWeights {
    pub norm: LayerInputNorm,
    pub attn_query: Option<TensorMeta>,
    pub mlp_query: TensorMeta,
    pub wq: Linear2d,
    pub wk: Linear2d,
    pub wv: Linear2d,
    pub wr: Linear2d,
    pub wsink: Linear2d,
    pub wgate: Linear2d,
    pub wo: Linear2d,
    pub q_l2_clip: TensorMeta,
    pub rel_l2_clip: TensorMeta,
    pub rel_logits_proj: TensorMeta,
    pub kv_sconv: LayerKvShortConv,
    pub attn_sconv: TensorMeta,
    pub mlp_sconv: TensorMeta,
    pub controllers: Option<MappedLayerControllers>,
    pub mlp_norm: TensorMeta,
    pub router_gate: Linear2d,
    pub router_bias: Option<TensorMeta>,
    pub experts_w13: ExpertLinear3d,
    pub experts_w2: ExpertLinear3d,
}

/// Validated architectural weight map covering every layer of an `Inkling2Loop` checkpoint.
#[derive(Debug, Clone)]
pub struct MappedInkling2Weights {
    pub embed: Linear2d,
    pub embed_norm: TensorMeta,
    pub final_norm: TensorMeta,
    pub lm_head: Linear2d,
    pub output_query: TensorMeta,
    pub cross_pass_queries: CrossPassQueries,
    pub layers: Vec<MappedLayerWeights>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn f32_to_bf16_u16(val: f32) -> u16 {
        let u = val.to_bits();
        let rounding = 0x7fff + ((u >> 16) & 1);
        ((u.wrapping_add(rounding)) >> 16) as u16
    }

    fn pack_codes(codes: &[u8], bits: QuantBits) -> Vec<u8> {
        match bits {
            QuantBits::Q4 => codes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[c0, c1]| (c0 & 0x0f) | ((c1 & 0x0f) << 4))
                .collect(),
            QuantBits::Q5 => {
                let mut out = Vec::with_capacity((codes.len() * 5) / 8);
                for &[c0, c1, c2, c3, c4, c5, c6, c7] in codes.as_chunks::<8>().0 {
                    out.push(c0 | ((c1 & 0x07) << 5));
                    out.push((c1 >> 3) | (c2 << 2) | ((c3 & 0x01) << 7));
                    out.push((c3 >> 1) | ((c4 & 0x0f) << 4));
                    out.push((c4 >> 4) | (c5 << 1) | ((c6 & 0x03) << 6));
                    out.push((c6 >> 2) | (c7 << 3));
                }
                out
            }
            QuantBits::Q6 => {
                let mut out = Vec::with_capacity((codes.len() * 3) / 4);
                for &[c0, c1, c2, c3] in codes.as_chunks::<4>().0 {
                    out.push(c0 | ((c1 & 0x03) << 6));
                    out.push((c1 >> 2) | ((c2 & 0x0f) << 4));
                    out.push((c2 >> 4) | (c3 << 2));
                }
                out
            }
            QuantBits::Q8 => codes.to_vec(),
        }
    }

    #[test]
    fn affine_unpacking_matches_exact_q4_q5_q6_q8_codes() {
        for bits in [QuantBits::Q4, QuantBits::Q5, QuantBits::Q6, QuantBits::Q8] {
            let qmax = (1u32 << bits.bits()) - 1;
            let codes: Vec<u8> = (0..128)
                .map(|i| ((i * 7 + 3) as u32 % (qmax + 1)) as u8)
                .collect();
            let packed = pack_codes(&codes, bits);

            let scales = [f32_to_bf16_u16(0.25), f32_to_bf16_u16(0.5)];
            let biases = [f32_to_bf16_u16(-1.0), f32_to_bf16_u16(2.0)];
            let s_bytes: Vec<u8> = scales.iter().flat_map(|u| u.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases.iter().flat_map(|u| u.to_le_bytes()).collect();

            let got = dequantize_affine_block(bits, &packed, &s_bytes, &b_bytes, 1, 128).unwrap();
            for (idx, (&val, &q)) in got.iter().zip(codes.iter()).enumerate() {
                let (sc, bi) = if idx < 64 {
                    (0.25f32, -1.0f32)
                } else {
                    (0.5f32, 2.0f32)
                };
                let want = f32::from(q) * sc + bi;
                assert!(
                    (val - want).abs() <= 1e-6,
                    "{bits:?} idx {idx}: got {val}, want {want}"
                );
            }
        }
    }

    struct SyntheticShardBuilder {
        entries: BTreeMap<String, serde_json::Value>,
        payload: Vec<u8>,
    }

    impl SyntheticShardBuilder {
        fn new() -> Self {
            Self {
                entries: BTreeMap::new(),
                payload: Vec::new(),
            }
        }

        fn add_zero_tensor(&mut self, name: &str, dtype: &str, shape: &[usize], width: usize) {
            let nbytes = shape.iter().product::<usize>() * width;
            let start = self.payload.len();
            self.payload.resize(start + nbytes, 0);
            self.entries.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, start + nbytes]
                }),
            );
        }

        fn add_affine_2d(&mut self, base: &str, out_f: usize, in_f: usize, bits: QuantBits) {
            let words = bits.packed_words(in_f);
            let groups = in_f / 64;
            self.add_zero_tensor(&format!("{base}.weight"), "U32", &[out_f, words], 4);
            self.add_zero_tensor(&format!("{base}.scales"), "BF16", &[out_f, groups], 2);
            self.add_zero_tensor(&format!("{base}.biases"), "BF16", &[out_f, groups], 2);
        }

        fn add_affine_3d(
            &mut self,
            base: &str,
            num_exp: usize,
            out_f: usize,
            in_f: usize,
            bits: QuantBits,
        ) {
            let words = bits.packed_words(in_f);
            let groups = in_f / 64;
            self.add_zero_tensor(
                &format!("{base}.weight"),
                "U32",
                &[num_exp, out_f, words],
                4,
            );
            self.add_zero_tensor(
                &format!("{base}.scales"),
                "BF16",
                &[num_exp, out_f, groups],
                2,
            );
            self.add_zero_tensor(
                &format!("{base}.biases"),
                "BF16",
                &[num_exp, out_f, groups],
                2,
            );
        }

        fn write(&self, path: &Path) -> Vec<String> {
            let keys: Vec<String> = self.entries.keys().cloned().collect();
            let hdr_bytes = serde_json::to_vec(&self.entries).unwrap();
            let mut file = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(&hdr_bytes);
            file.extend_from_slice(&self.payload);
            std::fs::write(path, file).unwrap();
            keys
        }
    }

    fn mini_24layer_config_json(bits: Option<u32>) -> String {
        let mut doc = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 100,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 4096,
                "hidden_size": 64,
                "num_hidden_layers": 24,
                "vocab_size": 128,
                "unpadded_vocab_size": 120,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "d_rel": 16,
                "rel_extent": 32,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 64,
                "n_layers_per_attn_res_block": 6,
                "attn_res_normalize_values": true,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 64,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            }
        });
        if let Some(b) = bits {
            doc["quantization"] = json!({"mode": "affine", "bits": b, "group_size": 64});
        }
        doc.to_string()
    }

    #[test]
    fn maps_all_24_layers_for_mlx_q5_affine_and_hf_bf16_checkpoints_with_weight_identity() {
        let cfg_str = mini_24layer_config_json(Some(5));
        let cfg = Inkling2Config::from_json(&cfg_str).unwrap();

        // 1. Sharded MLX Q5G64 checkpoint with 3D stacked experts and 12 core controller sets.
        let mlx_dir =
            std::env::temp_dir().join(format!("genie-inkling2-mlx-q5-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&mlx_dir);
        std::fs::create_dir_all(&mlx_dir).unwrap();
        std::fs::write(mlx_dir.join("config.json"), &cfg_str).unwrap();

        let mut sb = SyntheticShardBuilder::new();
        sb.add_affine_2d("model.language_model.embed_tokens", 128, 64, QuantBits::Q5);
        sb.add_zero_tensor("model.language_model.embed_norm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("model.language_model.norm.weight", "BF16", &[64], 2);
        sb.add_affine_2d("lm_head", 128, 64, QuantBits::Q5);
        sb.add_zero_tensor("model.language_model.final_input.query", "F32", &[64], 4);
        sb.add_zero_tensor(
            "model.language_model.message_input.query",
            "F32",
            &[12, 4, 64],
            4,
        );

        for l in 0..24usize {
            let local = cfg.is_local_layer(l);
            let p = format!("model.language_model.layers.{l}");
            if local {
                sb.add_zero_tensor(&format!("{p}.input_layernorm.weight"), "BF16", &[64], 2);
                if l > 0 {
                    sb.add_zero_tensor(&format!("{p}.attention_input.query"), "F32", &[64], 4);
                }
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                    "BF16",
                    &[64, 4, 1],
                    2,
                );
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                    "BF16",
                    &[64, 4, 1],
                    2,
                );
            } else {
                sb.add_zero_tensor(&format!("{p}.q_input_layernorm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.k_input_layernorm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.v_input_layernorm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.attention_input.query"), "F32", &[3, 64], 4);
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.k_sconv.static_weight"),
                    "BF16",
                    &[4, 64],
                    2,
                );
                sb.add_affine_2d(
                    &format!("{p}.self_attn.k_sconv.weight_proj"),
                    8,
                    64,
                    QuantBits::Q5,
                );
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.v_sconv.static_weight"),
                    "BF16",
                    &[4, 64],
                    2,
                );
                sb.add_affine_2d(
                    &format!("{p}.self_attn.v_sconv.weight_proj"),
                    8,
                    64,
                    QuantBits::Q5,
                );
            }
            sb.add_zero_tensor(&format!("{p}.mlp_input.query"), "F32", &[64], 4);
            sb.add_affine_2d(&format!("{p}.self_attn.q_proj"), 128, 64, QuantBits::Q5);
            sb.add_affine_2d(&format!("{p}.self_attn.k_proj"), 64, 64, QuantBits::Q5);
            sb.add_affine_2d(&format!("{p}.self_attn.v_proj"), 64, 64, QuantBits::Q5);
            sb.add_affine_2d(&format!("{p}.self_attn.r_proj"), 64, 64, QuantBits::Q5);
            sb.add_affine_2d(&format!("{p}.self_attn.sink_proj"), 4, 64, QuantBits::Q5);
            sb.add_affine_2d(&format!("{p}.self_attn.gate_proj"), 128, 64, QuantBits::Q5);
            sb.add_affine_2d(&format!("{p}.self_attn.o_proj"), 64, 128, QuantBits::Q5);
            sb.add_zero_tensor(
                &format!("{p}.self_attn.q_l2_clip.scale"),
                "BF16",
                &[4, 32],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.self_attn.rel_l2_clip.scale"),
                "BF16",
                &[4, 16],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.self_attn.rel_logits_proj.proj"),
                "BF16",
                &[16, 32],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.post_attention_convolution.conv1d.weight"),
                "BF16",
                &[64, 4, 1],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.post_mlp_convolution.conv1d.weight"),
                "BF16",
                &[64, 4, 1],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                "BF16",
                &[64],
                2,
            );
            sb.add_zero_tensor(&format!("{p}.mlp.gate.weight"), "F32", &[4, 64], 4);
            sb.add_zero_tensor(
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                "F32",
                &[4],
                4,
            );
            sb.add_affine_3d(
                &format!("{p}.mlp.experts.gate_up_proj"),
                4,
                128,
                64,
                QuantBits::Q5,
            );
            sb.add_affine_3d(
                &format!("{p}.mlp.experts.down_proj"),
                4,
                64,
                64,
                QuantBits::Q5,
            );

            if (6..18).contains(&l) {
                for role in [
                    "q_message_gate",
                    "k_message_gate",
                    "v_message_gate",
                    "mlp_message_gate",
                ] {
                    sb.add_zero_tensor(
                        &format!("{p}.{role}.down_proj.weight"),
                        "BF16",
                        &[64, 128],
                        2,
                    );
                    sb.add_zero_tensor(
                        &format!("{p}.{role}.forget_gate_proj.weight"),
                        "F32",
                        &[64, 64],
                        4,
                    );
                    sb.add_zero_tensor(
                        &format!("{p}.{role}.message_gate_proj.weight"),
                        "F32",
                        &[64, 64],
                        4,
                    );
                }
            }
        }

        let shard_name = "model-00001-of-00001.safetensors";
        let keys = sb.write(&mlx_dir.join(shard_name));
        let mut wm = BTreeMap::new();
        for k in keys {
            wm.insert(k, shard_name.to_string());
        }
        std::fs::write(
            mlx_dir.join("model.safetensors.index.json"),
            json!({ "weight_map": wm }).to_string(),
        )
        .unwrap();

        let weights = Inkling2Weights::open(&mlx_dir).expect("MLX Q5 checkpoint opens");
        let mapped = weights
            .map_architecture(&cfg)
            .expect("all 24 MLX Q5 layers map cleanly");
        assert_eq!(mapped.layers.len(), 24);
        assert!(mapped.layers[5].controllers.is_none());
        assert!(mapped.layers[6].controllers.is_some());
        assert!(mapped.layers[17].controllers.is_some());
        assert!(mapped.layers[18].controllers.is_none());
        assert_eq!(mapped.layers[0].experts_w13.shape(), (4, 128, 64));
        assert_eq!(mapped.layers[0].experts_w2.shape(), (4, 64, 64));

        let id1 = weights.weight_identity().unwrap();
        let id2 = Inkling2Weights::open(&mlx_dir)
            .unwrap()
            .weight_identity()
            .unwrap();
        assert_eq!(
            id1, id2,
            "weight_identity must be deterministic across opens"
        );

        // 2. Unquantized HF BF16 single-file checkpoint (`model.safetensors`).
        let bf16_dir =
            std::env::temp_dir().join(format!("genie-inkling2-hf-bf16-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bf16_dir);
        std::fs::create_dir_all(&bf16_dir).unwrap();
        let bf16_cfg_str = mini_24layer_config_json(None);
        let bf16_cfg = Inkling2Config::from_json(&bf16_cfg_str).unwrap();
        std::fs::write(bf16_dir.join("config.json"), &bf16_cfg_str).unwrap();

        let mut hf_sb = SyntheticShardBuilder::new();
        hf_sb.add_zero_tensor("model.llm.embed.weight", "BF16", &[128, 64], 2);
        hf_sb.add_zero_tensor("model.llm.embed_norm.weight", "BF16", &[64], 2);
        hf_sb.add_zero_tensor("model.llm.norm.weight", "BF16", &[64], 2);
        hf_sb.add_zero_tensor("model.llm.unembed.weight", "BF16", &[128, 64], 2);
        hf_sb.add_zero_tensor("model.llm.attn_res.output_query", "F32", &[64], 4);
        hf_sb.add_zero_tensor(
            "model.llm.middle_cycle_cross_pass_queries",
            "F32",
            &[24, 64],
            4,
        );
        hf_sb.add_zero_tensor(
            "model.llm.middle_cycle_cross_pass_kv_queries",
            "F32",
            &[24, 64],
            4,
        );

        for l in 0..24usize {
            let local = bf16_cfg.is_local_layer(l);
            let p = format!("model.llm.layers.{l}");
            if l > 0 {
                let qshape: &[usize] = if local { &[64] } else { &[3, 64] };
                hf_sb.add_zero_tensor(
                    &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                    "F32",
                    qshape,
                    4,
                );
            }
            hf_sb.add_zero_tensor(
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                "F32",
                &[64],
                4,
            );
            if local {
                hf_sb.add_zero_tensor(&format!("{p}.attn_norm.weight"), "BF16", &[64], 2);
                hf_sb.add_zero_tensor(&format!("{p}.attn.k_sconv.weight"), "BF16", &[64, 1, 4], 2);
                hf_sb.add_zero_tensor(&format!("{p}.attn.v_sconv.weight"), "BF16", &[64, 1, 4], 2);
            } else {
                hf_sb.add_zero_tensor(&format!("{p}.q_input_norm.weight"), "BF16", &[64], 2);
                hf_sb.add_zero_tensor(&format!("{p}.k_input_norm.weight"), "BF16", &[64], 2);
                hf_sb.add_zero_tensor(&format!("{p}.v_input_norm.weight"), "BF16", &[64], 2);
                hf_sb.add_zero_tensor(&format!("{p}.attn.k_sconv.static_w"), "BF16", &[4, 64], 2);
                hf_sb.add_zero_tensor(
                    &format!("{p}.attn.k_sconv.weight_proj"),
                    "BF16",
                    &[8, 64],
                    2,
                );
                hf_sb.add_zero_tensor(&format!("{p}.attn.v_sconv.static_w"), "BF16", &[4, 64], 2);
                hf_sb.add_zero_tensor(
                    &format!("{p}.attn.v_sconv.weight_proj"),
                    "BF16",
                    &[8, 64],
                    2,
                );
            }
            hf_sb.add_zero_tensor(&format!("{p}.attn.wq_du.weight"), "BF16", &[128, 64], 2);
            hf_sb.add_zero_tensor(&format!("{p}.attn.wk_dv.weight"), "BF16", &[64, 64], 2);
            hf_sb.add_zero_tensor(&format!("{p}.attn.wv_dv.weight"), "BF16", &[64, 64], 2);
            hf_sb.add_zero_tensor(&format!("{p}.attn.wr_du.weight"), "BF16", &[64, 64], 2);
            hf_sb.add_zero_tensor(
                &format!("{p}.attn.attn_sink_proj.weight"),
                "BF16",
                &[4, 64],
                2,
            );
            hf_sb.add_zero_tensor(&format!("{p}.attn.gate_attn.weight"), "BF16", &[128, 64], 2);
            hf_sb.add_zero_tensor(&format!("{p}.attn.wo_ud.weight"), "BF16", &[64, 128], 2);
            hf_sb.add_zero_tensor(&format!("{p}.attn.q_l2_clip.scale"), "BF16", &[4, 32], 2);
            hf_sb.add_zero_tensor(&format!("{p}.attn.rel_l2_clip.scale"), "BF16", &[4, 16], 2);
            hf_sb.add_zero_tensor(
                &format!("{p}.attn.rel_logits_proj.proj"),
                "BF16",
                &[16, 32],
                2,
            );
            hf_sb.add_zero_tensor(&format!("{p}.attn_sconv.weight"), "BF16", &[64, 1, 4], 2);
            hf_sb.add_zero_tensor(&format!("{p}.mlp_sconv.weight"), "BF16", &[64, 1, 4], 2);
            hf_sb.add_zero_tensor(&format!("{p}.mlp_norm.weight"), "BF16", &[64], 2);
            hf_sb.add_zero_tensor(&format!("{p}.mlp.gate.weight"), "BF16", &[4, 64], 2);
            hf_sb.add_zero_tensor(&format!("{p}.mlp.gate.bias"), "F32", &[4], 4);
            hf_sb.add_zero_tensor(
                &format!("{p}.mlp.experts.w13_weight"),
                "BF16",
                &[4, 128, 64],
                2,
            );
            hf_sb.add_zero_tensor(
                &format!("{p}.mlp.experts.w2_weight"),
                "BF16",
                &[4, 64, 64],
                2,
            );

            if (6..18).contains(&l) {
                for role in ["attn", "k", "v", "mlp"] {
                    hf_sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.down_weight"),
                        "BF16",
                        &[64, 128],
                        2,
                    );
                    hf_sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.forget_weight"),
                        "BF16",
                        &[64, 64],
                        2,
                    );
                    hf_sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.gain_weight"),
                        "BF16",
                        &[64, 64],
                        2,
                    );
                }
            }
        }
        hf_sb.write(&bf16_dir.join("model.safetensors"));

        let bf16_weights = Inkling2Weights::open(&bf16_dir).expect("HF BF16 checkpoint opens");
        assert_eq!(bf16_weights.precision(), &CheckpointPrecision::Bf16);
        let bf16_mapped = bf16_weights
            .map_architecture(&bf16_cfg)
            .expect("all 24 HF BF16 layers map cleanly");
        assert_eq!(bf16_mapped.layers.len(), 24);
        assert_ne!(id1, bf16_weights.weight_identity().unwrap());

        // End-to-end load -> 48-virtual-visit forward execution on both Q5G64 and BF16 checkpoints!
        let ref_q5 = crate::reference::Inkling2Reference::from_weights(cfg.clone(), &weights)
            .expect("Inkling2Reference builds from 24-layer MLX Q5 checkpoint");
        let mut sess_q5 = ref_q5.new_session().unwrap();
        let logits_q5 = ref_q5.decode_step(&mut sess_q5, 7).unwrap();
        assert_eq!(logits_q5.len(), 120);
        assert!(logits_q5.iter().all(|v| v.is_finite()));

        let ref_bf16 =
            crate::reference::Inkling2Reference::from_weights(bf16_cfg.clone(), &bf16_weights)
                .expect("Inkling2Reference builds from 24-layer HF BF16 checkpoint");
        let mut sess_bf16 = ref_bf16.new_session().unwrap();
        let logits_bf16 = ref_bf16.decode_step(&mut sess_bf16, 7).unwrap();
        assert_eq!(logits_bf16, logits_q5);

        let _ = std::fs::remove_dir_all(&mlx_dir);
        let _ = std::fs::remove_dir_all(&bf16_dir);
    }

    #[test]
    fn refuses_nvfp4_incompatible_quantization_and_corrupt_shards() {
        let dir =
            std::env::temp_dir().join(format!("genie-inkling2-refuse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let sb = SyntheticShardBuilder::new();
        sb.write(&dir.join("model.safetensors"));

        for (cfg_json, expected) in [
            (
                json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}),
                "modelopt",
            ),
            (
                json!({"quantization": {"mode": "affine", "bits": 3, "group_size": 64}}),
                "3 bits",
            ),
            (
                json!({"quantization": {"mode": "affine", "bits": 4, "group_size": 128}}),
                "group_size 128",
            ),
            (
                json!({"quantization": {"mode": "mxfp4", "bits": 4, "group_size": 64}}),
                "mxfp4",
            ),
        ] {
            std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
            let err = Inkling2Weights::open(&dir)
                .expect_err("incompatible quantization must fail")
                .to_string();
            assert!(
                err.contains(expected),
                "expected '{expected}' in error, got '{err}'"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn maps_genie_converted_hf_quantized_underscore_scales_and_biases() {
        let dir = std::env::temp_dir().join(format!(
            "genie-inkling2-hf-q4-underscore-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg_str = mini_24layer_config_json(Some(4));
        let cfg = Inkling2Config::from_json(&cfg_str).unwrap();
        std::fs::write(dir.join("config.json"), &cfg_str).unwrap();

        let mut sb = SyntheticShardBuilder::new();
        sb.add_affine_2d("model.llm.embed", 128, 64, QuantBits::Q4);
        sb.add_zero_tensor("model.llm.embed_norm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("model.llm.norm.weight", "BF16", &[64], 2);
        sb.add_affine_2d("model.llm.unembed", 128, 64, QuantBits::Q4);
        sb.add_zero_tensor("model.llm.attn_res.output_query", "F32", &[64], 4);
        sb.add_zero_tensor(
            "model.llm.middle_cycle_cross_pass_queries",
            "F32",
            &[24, 64],
            4,
        );
        sb.add_zero_tensor(
            "model.llm.middle_cycle_cross_pass_kv_queries",
            "F32",
            &[24, 64],
            4,
        );

        let add_underscore_3d =
            |sb: &mut SyntheticShardBuilder, base: &str, exp: usize, out_f: usize, in_f: usize| {
                let words = QuantBits::Q4.packed_words(in_f);
                let groups = in_f / 64;
                sb.add_zero_tensor(&format!("{base}_weight"), "U32", &[exp, out_f, words], 4);
                sb.add_zero_tensor(&format!("{base}_scales"), "BF16", &[exp, out_f, groups], 2);
                sb.add_zero_tensor(&format!("{base}_biases"), "BF16", &[exp, out_f, groups], 2);
            };
        let add_underscore_2d =
            |sb: &mut SyntheticShardBuilder, name: &str, out_f: usize, in_f: usize| {
                let words = QuantBits::Q4.packed_words(in_f);
                let groups = in_f / 64;
                let base = name.strip_suffix("_weight").unwrap_or(name);
                sb.add_zero_tensor(name, "U32", &[out_f, words], 4);
                sb.add_zero_tensor(&format!("{base}_scales"), "BF16", &[out_f, groups], 2);
                sb.add_zero_tensor(&format!("{base}_biases"), "BF16", &[out_f, groups], 2);
            };

        for l in 0..24usize {
            let local = cfg.is_local_layer(l);
            let p = format!("model.llm.layers.{l}");
            if l > 0 {
                let qshape: &[usize] = if local { &[64] } else { &[3, 64] };
                sb.add_zero_tensor(
                    &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                    "F32",
                    qshape,
                    4,
                );
            }
            sb.add_zero_tensor(
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                "F32",
                &[64],
                4,
            );
            if local {
                sb.add_zero_tensor(&format!("{p}.attn_norm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.attn.k_sconv.weight"), "BF16", &[64, 1, 4], 2);
                sb.add_zero_tensor(&format!("{p}.attn.v_sconv.weight"), "BF16", &[64, 1, 4], 2);
            } else {
                sb.add_zero_tensor(&format!("{p}.q_input_norm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.k_input_norm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.v_input_norm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.attn.k_sconv.static_w"), "BF16", &[4, 64], 2);
                add_underscore_2d(&mut sb, &format!("{p}.attn.k_sconv.weight_proj"), 8, 64);
                sb.add_zero_tensor(&format!("{p}.attn.v_sconv.static_w"), "BF16", &[4, 64], 2);
                add_underscore_2d(&mut sb, &format!("{p}.attn.v_sconv.weight_proj"), 8, 64);
            }
            sb.add_affine_2d(&format!("{p}.attn.wq_du"), 128, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.attn.wk_dv"), 64, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.attn.wv_dv"), 64, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.attn.wr_du"), 64, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.attn.attn_sink_proj"), 4, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.attn.gate_attn"), 128, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.attn.wo_ud"), 64, 128, QuantBits::Q4);
            sb.add_zero_tensor(&format!("{p}.attn.q_l2_clip.scale"), "BF16", &[4, 32], 2);
            sb.add_zero_tensor(&format!("{p}.attn.rel_l2_clip.scale"), "BF16", &[4, 16], 2);
            sb.add_zero_tensor(
                &format!("{p}.attn.rel_logits_proj.proj"),
                "BF16",
                &[16, 32],
                2,
            );
            sb.add_zero_tensor(&format!("{p}.attn_sconv.weight"), "BF16", &[64, 1, 4], 2);
            sb.add_zero_tensor(&format!("{p}.mlp_sconv.weight"), "BF16", &[64, 1, 4], 2);
            sb.add_zero_tensor(&format!("{p}.mlp_norm.weight"), "BF16", &[64], 2);
            sb.add_zero_tensor(&format!("{p}.mlp.gate.weight"), "BF16", &[4, 64], 2);
            sb.add_zero_tensor(&format!("{p}.mlp.gate.bias"), "F32", &[4], 4);
            add_underscore_3d(&mut sb, &format!("{p}.mlp.experts.w13"), 4, 128, 64);
            add_underscore_3d(&mut sb, &format!("{p}.mlp.experts.w2"), 4, 64, 64);

            if (6..18).contains(&l) {
                for role in ["attn", "k", "v", "mlp"] {
                    add_underscore_2d(
                        &mut sb,
                        &format!("{p}.controllers.{role}.down_weight"),
                        64,
                        128,
                    );
                    sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.forget_weight"),
                        "BF16",
                        &[64, 64],
                        2,
                    );
                    sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.gain_weight"),
                        "BF16",
                        &[64, 64],
                        2,
                    );
                }
            }
        }
        sb.write(&dir.join("model.safetensors"));

        let weights = Inkling2Weights::open(&dir).expect("opens Genie-converted HF Q4 checkpoint");
        let mapped = weights
            .map_architecture(&cfg)
            .expect("maps w13_weight + w13_scales + w13_biases across all 24 layers");
        assert_eq!(mapped.layers.len(), 24);
        assert_eq!(mapped.layers[0].experts_w13.shape(), (4, 128, 64));
        assert_eq!(mapped.layers[0].experts_w2.shape(), (4, 64, 64));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn maps_mlx_vlm_layout_and_reinterleaves_split_switch_mlp_gate_up() {
        let dir =
            std::env::temp_dir().join(format!("genie-inkling2-mlx-vlm-q4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg_str = mini_24layer_config_json(Some(4));
        let cfg = Inkling2Config::from_json(&cfg_str).unwrap();
        std::fs::write(dir.join("config.json"), &cfg_str).unwrap();

        let mut sb = SyntheticShardBuilder::new();
        sb.add_affine_2d("language_model.model.embed_tokens", 128, 64, QuantBits::Q4);
        sb.add_zero_tensor("language_model.model.embed_norm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("language_model.model.norm.weight", "BF16", &[64], 2);
        sb.add_affine_2d("language_model.lm_head", 128, 64, QuantBits::Q4);
        sb.add_zero_tensor("language_model.model.final_input.query", "F32", &[64], 4);
        sb.add_zero_tensor(
            "language_model.model.message_queries",
            "F32",
            &[12, 4, 64],
            4,
        );

        let add_filled_tensor = |sb: &mut SyntheticShardBuilder,
                                 name: &str,
                                 dtype: &str,
                                 shape: &[usize],
                                 bytes: Vec<u8>| {
            let start = sb.payload.len();
            sb.payload.extend_from_slice(&bytes);
            sb.entries.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, start + bytes.len()]
                }),
            );
        };

        // Layer 0 gets distinct non-zero quantized gate_proj (all codes = 3, scale = 0.5, bias = 1.0 -> 2.5)
        // and up_proj (all codes = 5, scale = 0.25, bias = -2.0 -> -0.75) so we verify exact even/odd interleaving.
        let gate_packed: Vec<u8> = vec![0x33u8; 4 * 64 * 32];
        let up_packed: Vec<u8> = vec![0x55u8; 4 * 64 * 32];
        let gate_scales: Vec<u8> = f32_to_bf16_u16(0.5).to_le_bytes().repeat(4 * 64);
        let gate_biases: Vec<u8> = f32_to_bf16_u16(1.0).to_le_bytes().repeat(4 * 64);
        let up_scales: Vec<u8> = f32_to_bf16_u16(0.25).to_le_bytes().repeat(4 * 64);
        let up_biases: Vec<u8> = f32_to_bf16_u16(-2.0).to_le_bytes().repeat(4 * 64);

        for l in 0..24usize {
            let local = cfg.is_local_layer(l);
            let p = format!("language_model.model.layers.{l}");
            if local {
                sb.add_zero_tensor(&format!("{p}.input_layernorm.weight"), "BF16", &[64], 2);
                if l > 0 {
                    sb.add_zero_tensor(&format!("{p}.attention_input.query"), "F32", &[64], 4);
                }
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.k_sconv.conv.weight"),
                    "BF16",
                    &[64, 4, 1],
                    2,
                );
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.v_sconv.conv.weight"),
                    "BF16",
                    &[64, 4, 1],
                    2,
                );
            } else {
                sb.add_zero_tensor(&format!("{p}.q_input_layernorm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.k_input_layernorm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.v_input_layernorm.weight"), "BF16", &[64], 2);
                sb.add_zero_tensor(&format!("{p}.attention_input.query"), "F32", &[3, 64], 4);
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.k_sconv.static_weight"),
                    "BF16",
                    &[4, 64],
                    2,
                );
                sb.add_affine_2d(
                    &format!("{p}.self_attn.k_sconv.weight_proj"),
                    8,
                    64,
                    QuantBits::Q4,
                );
                sb.add_zero_tensor(
                    &format!("{p}.self_attn.v_sconv.static_weight"),
                    "BF16",
                    &[4, 64],
                    2,
                );
                sb.add_affine_2d(
                    &format!("{p}.self_attn.v_sconv.weight_proj"),
                    8,
                    64,
                    QuantBits::Q4,
                );
            }
            sb.add_zero_tensor(&format!("{p}.mlp_input.query"), "F32", &[64], 4);
            sb.add_affine_2d(&format!("{p}.self_attn.q_proj"), 128, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.self_attn.k_proj"), 64, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.self_attn.v_proj"), 64, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.self_attn.r_proj"), 64, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.self_attn.sink_proj"), 4, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.self_attn.gate_proj"), 128, 64, QuantBits::Q4);
            sb.add_affine_2d(&format!("{p}.self_attn.o_proj"), 64, 128, QuantBits::Q4);
            sb.add_zero_tensor(&format!("{p}.self_attn.q_scale"), "BF16", &[4, 32], 2);
            sb.add_zero_tensor(&format!("{p}.self_attn.rel_scale"), "BF16", &[4, 16], 2);
            sb.add_zero_tensor(&format!("{p}.self_attn.rel_proj"), "BF16", &[16, 32], 2);
            sb.add_zero_tensor(
                &format!("{p}.attn_sconv.conv.weight"),
                "BF16",
                &[64, 4, 1],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.mlp_sconv.conv.weight"),
                "BF16",
                &[64, 4, 1],
                2,
            );
            sb.add_zero_tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                "BF16",
                &[64],
                2,
            );
            sb.add_zero_tensor(&format!("{p}.mlp.gate_weight"), "F32", &[4, 64], 4);
            sb.add_zero_tensor(&format!("{p}.mlp.e_score_correction_bias"), "F32", &[4], 4);
            if l == 0 {
                add_filled_tensor(
                    &mut sb,
                    &format!("{p}.mlp.switch_mlp.gate_proj.weight"),
                    "U32",
                    &[4, 64, 8],
                    gate_packed.clone(),
                );
                add_filled_tensor(
                    &mut sb,
                    &format!("{p}.mlp.switch_mlp.gate_proj.scales"),
                    "BF16",
                    &[4, 64, 1],
                    gate_scales.clone(),
                );
                add_filled_tensor(
                    &mut sb,
                    &format!("{p}.mlp.switch_mlp.gate_proj.biases"),
                    "BF16",
                    &[4, 64, 1],
                    gate_biases.clone(),
                );
                add_filled_tensor(
                    &mut sb,
                    &format!("{p}.mlp.switch_mlp.up_proj.weight"),
                    "U32",
                    &[4, 64, 8],
                    up_packed.clone(),
                );
                add_filled_tensor(
                    &mut sb,
                    &format!("{p}.mlp.switch_mlp.up_proj.scales"),
                    "BF16",
                    &[4, 64, 1],
                    up_scales.clone(),
                );
                add_filled_tensor(
                    &mut sb,
                    &format!("{p}.mlp.switch_mlp.up_proj.biases"),
                    "BF16",
                    &[4, 64, 1],
                    up_biases.clone(),
                );
            } else {
                sb.add_affine_3d(
                    &format!("{p}.mlp.switch_mlp.gate_proj"),
                    4,
                    64,
                    64,
                    QuantBits::Q4,
                );
                sb.add_affine_3d(
                    &format!("{p}.mlp.switch_mlp.up_proj"),
                    4,
                    64,
                    64,
                    QuantBits::Q4,
                );
            }
            sb.add_affine_3d(
                &format!("{p}.mlp.switch_mlp.down_proj"),
                4,
                64,
                64,
                QuantBits::Q4,
            );

            if (6..18).contains(&l) {
                for role in ["attn", "k", "v", "mlp"] {
                    sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.down_weight"),
                        "BF16",
                        &[64, 128],
                        2,
                    );
                    sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.forget_weight"),
                        "BF16",
                        &[64, 64],
                        2,
                    );
                    sb.add_zero_tensor(
                        &format!("{p}.controllers.{role}.gain_weight"),
                        "BF16",
                        &[64, 64],
                        2,
                    );
                }
            }
        }
        sb.write(&dir.join("model.safetensors"));

        let weights = Inkling2Weights::open(&dir).expect("opens mlx-vlm Q4 checkpoint");
        let mapped = weights
            .map_architecture(&cfg)
            .expect("maps mlx-vlm layout across all 24 layers");
        assert_eq!(mapped.layers.len(), 24);
        assert_eq!(mapped.layers[0].experts_w13.shape(), (4, 128, 64));
        assert_eq!(mapped.layers[0].experts_w2.shape(), (4, 64, 64));

        // Verify even rows = gate (2.5) and odd rows = up (-0.75) for every expert.
        for eid in 0..4 {
            let w13 = weights
                .read_expert_f32(&mapped.layers[0].experts_w13, eid)
                .unwrap();
            assert_eq!(w13.len(), 128 * 64);
            for r in 0..64 {
                let even = &w13[(2 * r) * 64..(2 * r + 1) * 64];
                let odd = &w13[(2 * r + 1) * 64..(2 * r + 2) * 64];
                assert!(even.iter().all(|&v| (v - 2.5).abs() < 1e-6));
                assert!(odd.iter().all(|&v| (v - (-0.75)).abs() < 1e-6));
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.push((x >> 24) as u8);
        }
        out
    }

    fn read_disk_span(shard_paths: &[PathBuf], span: DiskByteSpan) -> Vec<u8> {
        let mut file = File::open(&shard_paths[span.shard_index]).unwrap();
        file.seek(SeekFrom::Start(span.file_offset)).unwrap();
        let mut buf = vec![0u8; span.byte_len];
        file.read_exact(&mut buf).unwrap();
        buf
    }

    fn write_shard_with_offset_mod16(
        sb: &SyntheticShardBuilder,
        path: &Path,
        target_tensor: Option<(&str, u64)>,
    ) -> Vec<String> {
        let keys: Vec<String> = sb.entries.keys().cloned().collect();
        let mut hdr_map = sb.entries.clone();
        if let Some((key, want_mod16)) = target_tensor {
            let rel_start = hdr_map[key]["data_offsets"][0].as_u64().unwrap();
            for pad_len in 0..16usize {
                let mut candidate = hdr_map.clone();
                candidate.insert(
                    "__metadata__".to_string(),
                    json!({ "pad": "x".repeat(pad_len) }),
                );
                let hdr_len = serde_json::to_vec(&candidate).unwrap().len() as u64;
                let file_offset = 8 + hdr_len + rel_start;
                if file_offset % 16 == want_mod16 {
                    hdr_map = candidate;
                    break;
                }
            }
        }
        let hdr_bytes = serde_json::to_vec(&hdr_map).unwrap();
        if let Some((key, want_mod16)) = target_tensor {
            let rel_start = hdr_map[key]["data_offsets"][0].as_u64().unwrap();
            assert_eq!(
                (8 + hdr_bytes.len() as u64 + rel_start) % 16,
                want_mod16,
                "failed to align '{key}' to mod 16 == {want_mod16}"
            );
        }
        let mut file = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&hdr_bytes);
        file.extend_from_slice(&sb.payload);
        std::fs::write(path, file).unwrap();
        keys
    }

    fn add_filled_tensor(
        sb: &mut SyntheticShardBuilder,
        name: &str,
        dtype: &str,
        shape: &[usize],
        bytes: Vec<u8>,
    ) {
        let start = sb.payload.len();
        sb.payload.extend_from_slice(&bytes);
        sb.entries.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, start + bytes.len()]
            }),
        );
    }

    fn add_filled_affine_3d(
        sb: &mut SyntheticShardBuilder,
        base: &str,
        num_exp: usize,
        out_f: usize,
        in_f: usize,
        bits: QuantBits,
        seed: u64,
    ) {
        let words = bits.packed_words(in_f);
        let groups = in_f / QUANT_GROUP;
        add_filled_tensor(
            sb,
            &format!("{base}.weight"),
            "U32",
            &[num_exp, out_f, words],
            deterministic_bytes(num_exp * out_f * words * 4, seed),
        );
        add_filled_tensor(
            sb,
            &format!("{base}.scales"),
            "BF16",
            &[num_exp, out_f, groups],
            deterministic_bytes(num_exp * out_f * groups * 2, seed + 1),
        );
        add_filled_tensor(
            sb,
            &format!("{base}.biases"),
            "BF16",
            &[num_exp, out_f, groups],
            deterministic_bytes(num_exp * out_f * groups * 2, seed + 2),
        );
    }

    #[test]
    fn expert_disk_index_fused_all_precisions_and_over_256_experts() {
        #[derive(Clone, Copy)]
        enum FusedKind {
            Affine(QuantBits),
            Bf16,
            F32,
        }

        let cases = [
            (
                "q4",
                FusedKind::Affine(QuantBits::Q4),
                4usize,
                64usize,
                64usize,
            ),
            ("q5", FusedKind::Affine(QuantBits::Q5), 4, 64, 64),
            ("q6", FusedKind::Affine(QuantBits::Q6), 4, 64, 64),
            ("q8", FusedKind::Affine(QuantBits::Q8), 4, 64, 64),
            ("bf16", FusedKind::Bf16, 4, 48, 64),
            ("f32", FusedKind::F32, 4, 48, 64),
            // Ensure no 256-expert hard cap exists.
            ("q4-e300", FusedKind::Affine(QuantBits::Q4), 300, 64, 64),
        ];

        for (tag, kind, num_exp, inter, hidden) in cases {
            let dir = std::env::temp_dir().join(format!(
                "genie-inkling2-disk-fused-{tag}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            if let FusedKind::Affine(bits) = kind {
                std::fs::write(
                    dir.join("config.json"),
                    json!({"quantization": {"mode": "affine", "bits": bits.bits(), "group_size": 64}})
                        .to_string(),
                )
                .unwrap();
            }

            let mut sb = SyntheticShardBuilder::new();
            let num_layers = 2usize;
            for l in 0..num_layers {
                let w13_base = format!("model.llm.layers.{l}.mlp.experts.w13");
                let w2_base = format!("model.llm.layers.{l}.mlp.experts.w2");
                match kind {
                    FusedKind::Affine(bits) => {
                        add_filled_affine_3d(
                            &mut sb,
                            &w13_base,
                            num_exp,
                            2 * inter,
                            hidden,
                            bits,
                            100 + l as u64 * 10,
                        );
                        add_filled_affine_3d(
                            &mut sb,
                            &w2_base,
                            num_exp,
                            hidden,
                            inter,
                            bits,
                            200 + l as u64 * 10,
                        );
                    }
                    FusedKind::Bf16 => {
                        add_filled_tensor(
                            &mut sb,
                            &format!("{w13_base}_weight"),
                            "BF16",
                            &[num_exp, 2 * inter, hidden],
                            deterministic_bytes(num_exp * 2 * inter * hidden * 2, 300 + l as u64),
                        );
                        add_filled_tensor(
                            &mut sb,
                            &format!("{w2_base}_weight"),
                            "BF16",
                            &[num_exp, hidden, inter],
                            deterministic_bytes(num_exp * hidden * inter * 2, 400 + l as u64),
                        );
                    }
                    FusedKind::F32 => {
                        add_filled_tensor(
                            &mut sb,
                            &format!("{w13_base}_weight"),
                            "F32",
                            &[num_exp, 2 * inter, hidden],
                            deterministic_bytes(num_exp * 2 * inter * hidden * 4, 500 + l as u64),
                        );
                        add_filled_tensor(
                            &mut sb,
                            &format!("{w2_base}_weight"),
                            "F32",
                            &[num_exp, hidden, inter],
                            deterministic_bytes(num_exp * hidden * inter * 4, 600 + l as u64),
                        );
                    }
                }
            }
            sb.write(&dir.join("model.safetensors"));

            let weights = Inkling2Weights::open(&dir).unwrap();
            let index = weights.build_expert_disk_index().unwrap();
            assert_eq!(index.len(), num_layers);
            assert_eq!(weights.max_split_expert_staging_bytes().unwrap(), 0);

            for (l, layer_idx) in index.iter().enumerate() {
                assert_eq!(layer_idx.num_experts, num_exp);
                assert_eq!(layer_idx.w13_shape, (2 * inter, hidden));
                assert_eq!(layer_idx.w2_shape, (hidden, inter));
                assert!(!layer_idx.w13_is_split);

                let (w13_meta, w2_meta) = weights
                    .resolve_layer_experts_3d(l, num_exp, inter, hidden)
                    .unwrap();

                for eid in 0..num_exp {
                    let w13_spans = layer_idx.expert_w13(eid).unwrap();
                    let w2_spans = layer_idx.expert_w2(eid).unwrap();
                    assert_eq!(w13_spans.staging_byte_len(), 0);
                    assert_eq!(
                        layer_idx.bytes_per_expert,
                        w13_spans.slot_byte_len() + w2_spans.byte_len()
                    );

                    let ExpertW13Spans::Fused(w13_inner) = w13_spans else {
                        panic!("expected fused w13");
                    };
                    assert_eq!(w13_inner.byte_len(), w13_spans.slot_byte_len());

                    for (expert_spans, linear) in [(w13_inner, &w13_meta), (w2_spans, &w2_meta)] {
                        match (expert_spans, linear) {
                            (
                                ExpertWeightSpans::Affine {
                                    bits,
                                    packed,
                                    scales,
                                    biases,
                                },
                                ExpertLinear3d::Quantized(q),
                            ) => {
                                assert_eq!(bits, q.bits.bits());
                                assert_eq!(
                                    read_disk_span(weights.shard_paths(), packed),
                                    weights
                                        .read_slice(
                                            &q.packed,
                                            eid * packed.byte_len,
                                            packed.byte_len
                                        )
                                        .unwrap()
                                );
                                assert_eq!(
                                    read_disk_span(weights.shard_paths(), scales),
                                    weights
                                        .read_slice(
                                            &q.scales,
                                            eid * scales.byte_len,
                                            scales.byte_len
                                        )
                                        .unwrap()
                                );
                                assert_eq!(
                                    read_disk_span(weights.shard_paths(), biases),
                                    weights
                                        .read_slice(
                                            &q.biases,
                                            eid * biases.byte_len,
                                            biases.byte_len
                                        )
                                        .unwrap()
                                );
                            }
                            (
                                ExpertWeightSpans::Bf16 { weight },
                                ExpertLinear3d::Dense { weight: meta, .. },
                            )
                            | (
                                ExpertWeightSpans::F32 { weight },
                                ExpertLinear3d::Dense { weight: meta, .. },
                            ) => {
                                assert_eq!(
                                    read_disk_span(weights.shard_paths(), weight),
                                    weights
                                        .read_slice(meta, eid * weight.byte_len, weight.byte_len)
                                        .unwrap()
                                );
                            }
                            other => panic!("unexpected variant pair for {tag}: {other:?}"),
                        }
                    }
                }
            }

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn expert_disk_index_split_cross_shard_unaligned_offsets() {
        #[derive(Clone, Copy)]
        enum SplitKind {
            Affine(QuantBits),
            Bf16,
        }

        for (tag, kind) in [
            ("q4", SplitKind::Affine(QuantBits::Q4)),
            ("q5", SplitKind::Affine(QuantBits::Q5)),
            ("bf16", SplitKind::Bf16),
        ] {
            let dir = std::env::temp_dir().join(format!(
                "genie-inkling2-disk-split-{tag}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            if let SplitKind::Affine(bits) = kind {
                std::fs::write(
                    dir.join("config.json"),
                    json!({"quantization": {"mode": "affine", "bits": bits.bits(), "group_size": 64}})
                        .to_string(),
                )
                .unwrap();
            }

            let num_exp = 5usize;
            let inter = 64usize;
            let hidden = 64usize;
            let prefix = "language_model.model.layers.0.mlp.switch_mlp";

            let mut shard0 = SyntheticShardBuilder::new();
            let mut shard1 = SyntheticShardBuilder::new();

            let gate_w_key = format!("{prefix}.gate_proj.weight");
            let up_w_key = format!("{prefix}.up_proj.weight");
            let down_w_key = format!("{prefix}.down_proj.weight");

            match kind {
                SplitKind::Affine(bits) => {
                    let words = bits.packed_words(hidden);
                    let groups = hidden / QUANT_GROUP;
                    // Put gate_proj.weight and up_proj.weight in shard 1, while scales/biases and down_proj live in shard 0.
                    add_filled_tensor(
                        &mut shard1,
                        &gate_w_key,
                        "U32",
                        &[num_exp, inter, words],
                        deterministic_bytes(num_exp * inter * words * 4, 11),
                    );
                    add_filled_tensor(
                        &mut shard0,
                        &format!("{prefix}.gate_proj.scales"),
                        "BF16",
                        &[num_exp, inter, groups],
                        deterministic_bytes(num_exp * inter * groups * 2, 12),
                    );
                    add_filled_tensor(
                        &mut shard0,
                        &format!("{prefix}.gate_proj.biases"),
                        "BF16",
                        &[num_exp, inter, groups],
                        deterministic_bytes(num_exp * inter * groups * 2, 13),
                    );

                    add_filled_tensor(
                        &mut shard1,
                        &up_w_key,
                        "U32",
                        &[num_exp, inter, words],
                        deterministic_bytes(num_exp * inter * words * 4, 21),
                    );
                    add_filled_tensor(
                        &mut shard0,
                        &format!("{prefix}.up_proj.scales"),
                        "BF16",
                        &[num_exp, inter, groups],
                        deterministic_bytes(num_exp * inter * groups * 2, 22),
                    );
                    add_filled_tensor(
                        &mut shard0,
                        &format!("{prefix}.up_proj.biases"),
                        "BF16",
                        &[num_exp, inter, groups],
                        deterministic_bytes(num_exp * inter * groups * 2, 23),
                    );

                    add_filled_affine_3d(
                        &mut shard0,
                        &format!("{prefix}.down_proj"),
                        num_exp,
                        hidden,
                        inter,
                        bits,
                        31,
                    );
                }
                SplitKind::Bf16 => {
                    // Put gate_proj.weight in shard 1, up_proj.weight and down_proj.weight in shard 0.
                    add_filled_tensor(
                        &mut shard1,
                        &gate_w_key,
                        "BF16",
                        &[num_exp, inter, hidden],
                        deterministic_bytes(num_exp * inter * hidden * 2, 41),
                    );
                    add_filled_tensor(
                        &mut shard0,
                        &up_w_key,
                        "BF16",
                        &[num_exp, inter, hidden],
                        deterministic_bytes(num_exp * inter * hidden * 2, 42),
                    );
                    add_filled_tensor(
                        &mut shard0,
                        &down_w_key,
                        "BF16",
                        &[num_exp, hidden, inter],
                        deterministic_bytes(num_exp * hidden * inter * 2, 43),
                    );
                }
            }

            let s0_name = "model-00001-of-00002.safetensors";
            let s1_name = "model-00002-of-00002.safetensors";
            let keys0 = write_shard_with_offset_mod16(&shard0, &dir.join(s0_name), None);
            let keys1 =
                write_shard_with_offset_mod16(&shard1, &dir.join(s1_name), Some((&gate_w_key, 9)));

            let mut wm = BTreeMap::new();
            for k in keys0 {
                wm.insert(k, s0_name.to_string());
            }
            for k in keys1 {
                wm.insert(k, s1_name.to_string());
            }
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                json!({ "weight_map": wm }).to_string(),
            )
            .unwrap();

            let weights = Inkling2Weights::open(&dir).unwrap();
            let index = weights.build_expert_disk_index().unwrap();
            assert_eq!(index.len(), 1);
            let layer = &index[0];
            assert!(layer.w13_is_split);
            assert_eq!(layer.num_experts, num_exp);
            assert_eq!(layer.w13_shape, (2 * inter, hidden));
            assert_eq!(layer.w2_shape, (hidden, inter));

            let (w13_meta, w2_meta) = weights
                .resolve_layer_experts_3d(0, num_exp, inter, hidden)
                .unwrap();
            let ExpertLinear3d::SplitInterleaved {
                gate: gate_l,
                up: up_l,
            } = &w13_meta
            else {
                panic!("expected SplitInterleaved");
            };

            let w13_e0 = layer.expert_w13(0).unwrap();
            assert_eq!(
                weights.max_split_expert_staging_bytes().unwrap(),
                w13_e0.staging_byte_len()
            );
            assert_eq!(w13_e0.staging_byte_len(), w13_e0.slot_byte_len());

            for eid in 0..num_exp {
                let ExpertW13Spans::Split {
                    gate,
                    up,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                } = layer.expert_w13(eid).unwrap()
                else {
                    panic!("expected Split w13 spans");
                };
                assert_eq!(half_rows, inter);

                match kind {
                    SplitKind::Affine(bits) => {
                        assert_eq!(packed_row_bytes, bits.packed_words(hidden) * 4);
                        assert_eq!(sb_row_bytes, (hidden / QUANT_GROUP) * 2);
                        let (
                            ExpertWeightSpans::Affine {
                                packed: gp,
                                scales: gs,
                                biases: gb,
                                ..
                            },
                            ExpertWeightSpans::Affine {
                                packed: up_p,
                                scales: up_s,
                                biases: up_b,
                                ..
                            },
                            ExpertLinear3d::Quantized(qg),
                            ExpertLinear3d::Quantized(qu),
                        ) = (gate, up, gate_l.as_ref(), up_l.as_ref())
                        else {
                            panic!("expected Affine split spans");
                        };
                        assert_eq!(gp.shard_index, 1);
                        assert_eq!(gs.shard_index, 0);
                        assert_eq!(gb.shard_index, 0);
                        assert_eq!(up_p.shard_index, 1);
                        assert_eq!(up_s.shard_index, 0);
                        assert_eq!(up_b.shard_index, 0);
                        if eid == 0 {
                            assert_eq!(gp.file_offset % 16, 9);
                        }
                        for (span, meta) in [
                            (gp, &qg.packed),
                            (gs, &qg.scales),
                            (gb, &qg.biases),
                            (up_p, &qu.packed),
                            (up_s, &qu.scales),
                            (up_b, &qu.biases),
                        ] {
                            assert_eq!(
                                read_disk_span(weights.shard_paths(), span),
                                weights
                                    .read_slice(meta, eid * span.byte_len, span.byte_len)
                                    .unwrap()
                            );
                        }
                    }
                    SplitKind::Bf16 => {
                        assert_eq!(packed_row_bytes, hidden * 2);
                        assert_eq!(sb_row_bytes, 0);
                        let (
                            ExpertWeightSpans::Bf16 { weight: gw },
                            ExpertWeightSpans::Bf16 { weight: uw },
                            ExpertLinear3d::Dense { weight: mg, .. },
                            ExpertLinear3d::Dense { weight: mu, .. },
                        ) = (gate, up, gate_l.as_ref(), up_l.as_ref())
                        else {
                            panic!("expected Bf16 split spans");
                        };
                        assert_eq!(gw.shard_index, 1);
                        assert_eq!(uw.shard_index, 0);
                        if eid == 0 {
                            assert_eq!(gw.file_offset % 16, 9);
                        }
                        assert_eq!(
                            read_disk_span(weights.shard_paths(), gw),
                            weights
                                .read_slice(mg, eid * gw.byte_len, gw.byte_len)
                                .unwrap()
                        );
                        assert_eq!(
                            read_disk_span(weights.shard_paths(), uw),
                            weights
                                .read_slice(mu, eid * uw.byte_len, uw.byte_len)
                                .unwrap()
                        );
                    }
                }

                let w2_spans = layer.expert_w2(eid).unwrap();
                match (w2_spans, &w2_meta) {
                    (
                        ExpertWeightSpans::Affine {
                            packed,
                            scales,
                            biases,
                            ..
                        },
                        ExpertLinear3d::Quantized(q),
                    ) => {
                        assert_eq!(packed.shard_index, 0);
                        assert_eq!(
                            read_disk_span(weights.shard_paths(), packed),
                            weights
                                .read_slice(&q.packed, eid * packed.byte_len, packed.byte_len)
                                .unwrap()
                        );
                        assert_eq!(
                            read_disk_span(weights.shard_paths(), scales),
                            weights
                                .read_slice(&q.scales, eid * scales.byte_len, scales.byte_len)
                                .unwrap()
                        );
                        assert_eq!(
                            read_disk_span(weights.shard_paths(), biases),
                            weights
                                .read_slice(&q.biases, eid * biases.byte_len, biases.byte_len)
                                .unwrap()
                        );
                    }
                    (
                        ExpertWeightSpans::Bf16 { weight },
                        ExpertLinear3d::Dense { weight: meta, .. },
                    ) => {
                        assert_eq!(weight.shard_index, 0);
                        assert_eq!(
                            read_disk_span(weights.shard_paths(), weight),
                            weights
                                .read_slice(meta, eid * weight.byte_len, weight.byte_len)
                                .unwrap()
                        );
                    }
                    other => panic!("unexpected w2 pair: {other:?}"),
                }
            }

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn expert_disk_index_rejects_out_of_bounds_corrupt_span_and_f16() {
        // 1. Out-of-bounds expert_id and post-open shard truncation.
        let dir =
            std::env::temp_dir().join(format!("genie-inkling2-disk-neg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            json!({"quantization": {"mode": "affine", "bits": 4, "group_size": 64}}).to_string(),
        )
        .unwrap();

        let mut sb = SyntheticShardBuilder::new();
        sb.add_affine_3d(
            "model.llm.layers.0.mlp.experts.w13",
            4,
            128,
            64,
            QuantBits::Q4,
        );
        sb.add_affine_3d(
            "model.llm.layers.0.mlp.experts.w2",
            4,
            64,
            64,
            QuantBits::Q4,
        );
        let shard_path = dir.join("model.safetensors");
        sb.write(&shard_path);

        let weights = Inkling2Weights::open(&dir).unwrap();
        let index = weights.build_expert_disk_index().unwrap();
        assert!(matches!(
            index[0].expert_w13(4),
            Err(WeightsError::IndexOutOfBounds {
                index: 4,
                limit: 4,
                ..
            })
        ));
        assert!(matches!(
            index[0].expert_w2(99),
            Err(WeightsError::IndexOutOfBounds {
                index: 99,
                limit: 4,
                ..
            })
        ));

        // Truncate shard file after open -> build_expert_disk_index must detect CorruptSpan.
        let orig_len = std::fs::metadata(&shard_path).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&shard_path)
            .unwrap()
            .set_len(orig_len - 1)
            .unwrap();
        assert!(matches!(
            weights.build_expert_disk_index(),
            Err(WeightsError::CorruptSpan { .. })
        ));
        // Re-opening a truncated shard also fails with CorruptSpan.
        assert!(matches!(
            Inkling2Weights::open(&dir),
            Err(WeightsError::CorruptSpan { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);

        // 2. Dense F16 experts are rejected cleanly.
        let f16_dir =
            std::env::temp_dir().join(format!("genie-inkling2-disk-f16-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&f16_dir);
        std::fs::create_dir_all(&f16_dir).unwrap();
        let mut f16_sb = SyntheticShardBuilder::new();
        f16_sb.add_zero_tensor(
            "model.llm.layers.0.mlp.experts.w13_weight",
            "F16",
            &[2, 128, 64],
            2,
        );
        f16_sb.add_zero_tensor(
            "model.llm.layers.0.mlp.experts.w2_weight",
            "F16",
            &[2, 64, 64],
            2,
        );
        f16_sb.write(&f16_dir.join("model.safetensors"));

        let f16_weights = Inkling2Weights::open(&f16_dir).unwrap();
        assert!(matches!(
            f16_weights.build_expert_disk_index(),
            Err(WeightsError::ShapeDisagreement { .. })
        ));
        let _ = std::fs::remove_dir_all(&f16_dir);
    }

    #[test]
    fn expert_disk_index_byte_accounting_consistency() {
        let dir =
            std::env::temp_dir().join(format!("genie-inkling2-disk-acct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            json!({"quantization": {"mode": "affine", "bits": 4, "group_size": 64}}).to_string(),
        )
        .unwrap();

        let mut sb = SyntheticShardBuilder::new();
        // Alignment padding must NOT be counted in total_weight_bytes().
        sb.add_zero_tensor("__genie_align_0", "U8", &[128], 1);
        // Non-expert weights: embed (BF16 [16, 64] = 2048 B) + router gate (F32 [4, 64] = 1024 B)
        sb.add_zero_tensor(
            "language_model.model.embed_tokens.weight",
            "BF16",
            &[16, 64],
            2,
        );
        sb.add_zero_tensor(
            "language_model.model.layers.0.mlp.gate_weight",
            "F32",
            &[4, 64],
            4,
        );
        sb.add_zero_tensor(
            "language_model.model.layers.1.mlp.gate_weight",
            "F32",
            &[4, 64],
            4,
        );

        // Layer 0: split Q4G64 (4 experts, inter=64, hidden=64)
        let p0 = "language_model.model.layers.0.mlp.switch_mlp";
        sb.add_affine_3d(&format!("{p0}.gate_proj"), 4, 64, 64, QuantBits::Q4);
        sb.add_affine_3d(&format!("{p0}.up_proj"), 4, 64, 64, QuantBits::Q4);
        sb.add_affine_3d(&format!("{p0}.down_proj"), 4, 64, 64, QuantBits::Q4);

        // Layer 1: split Q4G64 with larger inter=128 -> higher split staging bytes
        let p1 = "language_model.model.layers.1.mlp.switch_mlp";
        sb.add_affine_3d(&format!("{p1}.gate_proj"), 4, 128, 64, QuantBits::Q4);
        sb.add_affine_3d(&format!("{p1}.up_proj"), 4, 128, 64, QuantBits::Q4);
        sb.add_affine_3d(&format!("{p1}.down_proj"), 4, 64, 128, QuantBits::Q4);

        sb.write(&dir.join("model.safetensors"));

        let weights = Inkling2Weights::open(&dir).unwrap();
        let routed = weights.total_routed_expert_bytes().unwrap();
        let non_expert = weights.non_expert_weight_bytes().unwrap();
        let total = weights.total_weight_bytes();

        let expected_non_expert = 16 * 64 * 2 + 2 * (4 * 64 * 4);
        assert_eq!(non_expert, expected_non_expert);
        assert_eq!(routed + non_expert, total);

        let index = weights.build_expert_disk_index().unwrap();
        assert_eq!(index.len(), 2);
        let expected_max_staging = index[1].expert_w13(0).unwrap().staging_byte_len();
        assert_eq!(
            weights.max_split_expert_staging_bytes().unwrap(),
            expected_max_staging
        );
        assert!(expected_max_staging > index[0].expert_w13(0).unwrap().staging_byte_len());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
