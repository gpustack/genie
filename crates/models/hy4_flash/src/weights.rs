#![forbid(unsafe_code)]

//! Zero-copy safetensors weight loader, architectural validator, `Hy4ExpertDiskIndex`,
//! `Dfly2Weights` loader, and exact GPU-vs-NVMe byte accounting for `hy_v4_flash`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blocks::gguf::{
    discover_compatible_mmproj, discover_gguf_shards_with_auxiliary, inspect_dfly_gguf,
    inspect_mmproj_gguf, is_dfly_filename_hint, GgmlType, GgufError, GgufFile, GgufShardSet,
    GgufShardTensor, GgufTensorInfo, MmprojDiscovery, PLE_TENSOR_NAME,
};
use metal::nn::ggml_linear::GgmlWeightFormat;
use metal::nn::linear_dispatch::{
    required_ggml_embed_kernels, required_ggml_linear_kernels, HardwareTier,
};
use metal::nn::moe::{required_ggml_moe_kernels, GgmlMoeFormat};
use metal::nn::moe_pool::MoeSlotPrecision;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::{
    Dfly2Config, EngramStoreManifest, Hy4Config, Hy4ConfigError, Hy4LayerAttentionKind, Hy4MlpKind,
    Hy4QuantizationConfig, Hy4VisionConfig, HY4_MMPROJ_PROJECTOR_TYPE, QUANT_GROUP,
};

/// Prefix of alignment-padding entries emitted by `tools/convert`.
pub const PAD_PREFIX: &str = "__genie_align_";

/// Version tag framing [`Hy4Weights::weight_identity`].
const WEIGHT_IDENTITY_VERSION: &str = "genie.hy4-weight-identity/1";

/// Streaming chunk size (`1 MiB`) used when hashing shards on disk.
const DIGEST_CHUNK_BYTES: usize = 1 << 20;

/// Supported safetensors element dtypes for `Hy4-flash` and `DFly2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// 32-bit unsigned integer (packed affine quantized words).
    U32,
    /// 32-bit signed integer (`engram_lookup_table`).
    I32,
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

    /// Packed `u32` words per row for `in_features` (`in_features % 64 == 0`).
    pub const fn packed_words(self, in_features: usize) -> usize {
        (in_features * (self.bits() as usize)) / 32
    }
}

/// Declared checkpoint precision regime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointPrecision {
    /// Affine group-64 quantized with optional per-module overrides.
    Affine(Hy4QuantizationConfig),
    /// Unquantized dense `BF16` or per-tensor mixed checkpoint without top-level `quantization`.
    UnquantizedOrMixed,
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

/// Resolved 2D affine group-64 module (`[out, in]`).
///
/// `scales` and `biases` may be either `BF16` (standard MLX weights) or `F32`
/// (observed on `compressed_indexer.key_gate_projection` and `key_value_projection`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantized2d {
    pub bits: QuantBits,
    pub packed: TensorMeta,
    pub scales: TensorMeta,
    pub biases: TensorMeta,
    pub shape: (usize, usize),
}

/// Resolved 2D linear or embedding weight (`Q4`/`Q5`/`Q6`/`Q8` or dense float).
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

/// Linear weight paired with an optional additive bias vector (`[out_features]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Linear2dWithBias {
    pub weight: Linear2d,
    pub bias: Option<TensorMeta>,
}

/// Resolved 3D affine group-64 tensor (`[d0, out, in]`, used for `embed_q`,
/// `unembed_out`, and stacked MoE experts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantized3d {
    pub bits: QuantBits,
    pub packed: TensorMeta,
    pub scales: TensorMeta,
    pub biases: TensorMeta,
    pub shape: (usize, usize, usize),
}

/// Resolved 3D linear / stacked expert weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertLinear3d {
    Quantized(Quantized3d),
    Dense {
        weight: TensorMeta,
        shape: (usize, usize, usize),
    },
    /// Single `[num_experts, 2 * half_out, in]` tensor whose rows within each
    /// expert are split-halves (`0..half_out` = `gate`, `half_out..2*half_out` = `up`),
    /// as stored by HF and MLX `switch_mlp.gate_up_proj` / `experts.gate_up_proj`.
    SplitHalves(Box<ExpertLinear3d>),
    SplitInterleaved {
        gate: Box<ExpertLinear3d>,
        up: Box<ExpertLinear3d>,
    },
}

impl ExpertLinear3d {
    /// Logical `(num_slices, out_features, in_features)` shape.
    pub fn shape(&self) -> (usize, usize, usize) {
        match self {
            Self::Quantized(q) => q.shape,
            Self::Dense { shape, .. } => *shape,
            Self::SplitHalves(inner) => inner.shape(),
            Self::SplitInterleaved { gate, .. } => {
                let (e, half_out, in_f) = gate.shape();
                (e, half_out * 2, in_f)
            }
        }
    }

    /// Total on-disk payload bytes across all component tensors.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Quantized(q) => q.packed.byte_len + q.scales.byte_len + q.biases.byte_len,
            Self::Dense { weight, .. } => weight.byte_len,
            Self::SplitHalves(inner) => inner.byte_len(),
            Self::SplitInterleaved { gate, up } => gate.byte_len() + up.byte_len(),
        }
    }
}

/// Contiguous byte range inside a single safetensors shard on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskByteSpan {
    pub shard_index: usize,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// On-disk byte spans for a single routed expert's projection matrix (`w13` or `w2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertWeightSpans {
    Affine {
        bits: u32,
        packed: DiskByteSpan,
        scales: DiskByteSpan,
        biases: DiskByteSpan,
    },
    Bf16 {
        weight: DiskByteSpan,
    },
    F32 {
        weight: DiskByteSpan,
    },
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
    Fused(ExpertWeightSpans),
    Split {
        gate: ExpertWeightSpans,
        up: ExpertWeightSpans,
        half_rows: usize,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    },
}

impl ExpertW13Spans {
    /// Exact bytes occupied in a GPU slot for one expert.
    pub const fn slot_byte_len(&self) -> usize {
        match self {
            Self::Fused(spans) => spans.byte_len(),
            Self::Split { gate, up, .. } => gate.byte_len() + up.byte_len(),
        }
    }

    /// Exact bytes needed in the shared split-interleave staging buffer (`0` for `Fused`).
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
        let sb_row_bytes = (in_f / QUANT_GROUP)
            .checked_mul(q.scales.dtype.width())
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

fn split_span_in_half(
    span: DiskByteSpan,
    key: &str,
    shard_info: &[(PathBuf, u64)],
) -> Result<(DiskByteSpan, DiskByteSpan), WeightsError> {
    if !span.byte_len.is_multiple_of(2) {
        let path = shard_info
            .get(span.shard_index)
            .map(|(p, _)| p.clone())
            .unwrap_or_default();
        return Err(WeightsError::CorruptSpan {
            path,
            key: key.to_string(),
        });
    }
    let half = span.byte_len / 2;
    let up_offset =
        span.file_offset
            .checked_add(half as u64)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: shard_info
                    .get(span.shard_index)
                    .map(|(p, _)| p.clone())
                    .unwrap_or_default(),
                key: key.to_string(),
            })?;
    Ok((
        DiskByteSpan {
            shard_index: span.shard_index,
            file_offset: span.file_offset,
            byte_len: half,
        },
        DiskByteSpan {
            shard_index: span.shard_index,
            file_offset: up_offset,
            byte_len: half,
        },
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExpertW13DiskLayout {
    Fused(Box<ExpertMatrixDiskLayout>),
    SplitHalves {
        inner: Box<ExpertMatrixDiskLayout>,
        half_rows: usize,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    },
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
            ExpertLinear3d::SplitHalves(inner) => {
                let (_, two_half_rows, _) = inner.shape();
                if two_half_rows == 0 || !two_half_rows.is_multiple_of(2) {
                    return Err(WeightsError::ShapeDisagreement {
                        key: "<split_halves_experts>".to_string(),
                        reason: format!(
                            "split-halves gate_up_proj out_features={two_half_rows} must be non-zero and even"
                        ),
                    });
                }
                let inner_layout = match inner.as_ref() {
                    ExpertLinear3d::Quantized(q) => {
                        ExpertMatrixDiskLayout::from_quantized(q, shard_info)?
                    }
                    ExpertLinear3d::Dense { weight, shape } => {
                        ExpertMatrixDiskLayout::from_dense(weight, *shape, shard_info)?
                    }
                    ExpertLinear3d::SplitHalves(_) | ExpertLinear3d::SplitInterleaved { .. } => {
                        return Err(WeightsError::ShapeDisagreement {
                            key: "<split_halves_experts>".to_string(),
                            reason: "nested SplitHalves is not supported".to_string(),
                        });
                    }
                };
                let (packed_row_bytes, sb_row_bytes) = inner_layout.row_bytes();
                Ok(Self::SplitHalves {
                    inner: Box::new(inner_layout),
                    half_rows: two_half_rows / 2,
                    packed_row_bytes,
                    sb_row_bytes,
                })
            }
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
                    ExpertLinear3d::SplitHalves(_) | ExpertLinear3d::SplitInterleaved { .. } => {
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
                    ExpertLinear3d::SplitHalves(_) | ExpertLinear3d::SplitInterleaved { .. } => {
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
                            reason: "split gate_proj and up_proj must use identical precision"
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
            Self::SplitHalves { inner, .. } => inner.primary_key(),
            Self::Split { gate, .. } => gate.primary_key(),
        }
    }

    fn slot_bytes_per_expert(&self) -> usize {
        match self {
            Self::Fused(m) => m.bytes_per_expert(),
            Self::SplitHalves { inner, .. } => inner.bytes_per_expert(),
            Self::Split { gate, up, .. } => gate.bytes_per_expert() + up.bytes_per_expert(),
        }
    }

    fn staging_bytes_per_expert(&self) -> usize {
        match self {
            Self::Fused(_) => 0,
            Self::SplitHalves { inner, .. } => inner.bytes_per_expert(),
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
            Self::SplitHalves {
                inner,
                half_rows,
                packed_row_bytes,
                sb_row_bytes,
            } => {
                let key = inner.primary_key();
                let full = inner.spans_for(expert_id, num_experts, shard_info)?;
                let (gate, up) = match full {
                    ExpertWeightSpans::Affine {
                        bits,
                        packed,
                        scales,
                        biases,
                    } => {
                        let (gp, up_p) = split_span_in_half(packed, key, shard_info)?;
                        let (gs, up_s) = split_span_in_half(scales, key, shard_info)?;
                        let (gb, up_b) = split_span_in_half(biases, key, shard_info)?;
                        (
                            ExpertWeightSpans::Affine {
                                bits,
                                packed: gp,
                                scales: gs,
                                biases: gb,
                            },
                            ExpertWeightSpans::Affine {
                                bits,
                                packed: up_p,
                                scales: up_s,
                                biases: up_b,
                            },
                        )
                    }
                    ExpertWeightSpans::Bf16 { weight } => {
                        let (gw, uw) = split_span_in_half(weight, key, shard_info)?;
                        (
                            ExpertWeightSpans::Bf16 { weight: gw },
                            ExpertWeightSpans::Bf16 { weight: uw },
                        )
                    }
                    ExpertWeightSpans::F32 { weight } => {
                        let (gw, uw) = split_span_in_half(weight, key, shard_info)?;
                        (
                            ExpertWeightSpans::F32 { weight: gw },
                            ExpertWeightSpans::F32 { weight: uw },
                        )
                    }
                };
                Ok(ExpertW13Spans::Split {
                    gate,
                    up,
                    half_rows: *half_rows,
                    packed_row_bytes: *packed_row_bytes,
                    sb_row_bytes: *sb_row_bytes,
                })
            }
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
    pub layer_idx: usize,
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
        layer_idx: usize,
        w13: &ExpertLinear3d,
        w2: &ExpertLinear3d,
        shard_info: Arc<[(PathBuf, u64)]>,
    ) -> Result<Self, WeightsError> {
        let (e13, w13_out, w13_in) = w13.shape();
        let (e2, w2_out, w2_in) = w2.shape();
        if e13 != e2 || w13_in != w2_out || w13_out != w2_in * 2 {
            return Err(WeightsError::ShapeDisagreement {
                key: format!(
                    "layer {layer_idx} experts ({e13}, {w13_out}, {w13_in}) vs ({e2}, {w2_out}, {w2_in})"
                ),
                reason: "w13 and w2 expert shapes disagree".to_string(),
            });
        }
        let w13_layout = ExpertW13DiskLayout::from_resolved(w13, &shard_info)?;
        let w2_layout = match w2 {
            ExpertLinear3d::Quantized(q) => ExpertMatrixDiskLayout::from_quantized(q, &shard_info)?,
            ExpertLinear3d::Dense { weight, shape } => {
                ExpertMatrixDiskLayout::from_dense(weight, *shape, &shard_info)?
            }
            ExpertLinear3d::SplitHalves(_) | ExpertLinear3d::SplitInterleaved { .. } => {
                return Err(WeightsError::ShapeDisagreement {
                    key: "<w2>".to_string(),
                    reason: "w2 cannot be SplitHalves or SplitInterleaved".to_string(),
                });
            }
        };
        let w13_is_split = matches!(
            w13_layout,
            ExpertW13DiskLayout::Split { .. } | ExpertW13DiskLayout::SplitHalves { .. }
        );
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
            layer_idx,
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

/// Complete disk-span index across all `num_hidden_layers` of `Hy4-flash`.
///
/// Layer 0 (dense MLP) carries `None`; sparse LatentMoE layers carry `Some`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4ExpertDiskIndex {
    pub layers: Vec<Option<LayerExpertDiskIndex>>,
}

impl Hy4ExpertDiskIndex {
    /// Total routed expert bytes across all sparse MoE layers (`switch_mlp`).
    pub fn total_routed_expert_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|l| l.num_experts.saturating_mul(l.bytes_per_expert))
            .fold(0usize, usize::saturating_add)
    }

    /// Maximum single-expert split-interleave staging bytes (`0` when fused).
    pub fn max_split_staging_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(LayerExpertDiskIndex::split_staging_bytes_per_expert)
            .max()
            .unwrap_or(0)
    }

    /// Sparse layer indices present in this index.
    pub fn moe_layers(&self) -> impl Iterator<Item = &LayerExpertDiskIndex> {
        self.layers.iter().flatten()
    }
}

/// Errors encountered while opening, validating, or reading `Hy4-flash` / `DFly2` weights.
#[derive(Debug)]
pub enum WeightsError {
    /// Index or config file could not be read or parsed.
    Index { path: PathBuf, reason: String },
    /// Config validation error during disk indexing.
    Config(Hy4ConfigError),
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
    /// Unsupported quantization specification or tensor packing.
    UnsupportedQuantization(String),
    /// Required tensor is absent from the checkpoint.
    MissingTensor(String),
    /// Affine quantized module is missing `.weight`, `.scales`, or `.biases`.
    IncompleteModule { base: String, missing: String },
    /// Tensor or module shape/dtype disagreed with architectural expectations.
    ShapeDisagreement { key: String, reason: String },
    /// Requested row or expert index is out of bounds.
    IndexOutOfBounds {
        key: String,
        index: usize,
        limit: usize,
    },
    /// GGUF v3 container or metadata error.
    Gguf(GgufError),
    /// Load-time RMSNorm centering check failed (e.g. zero-centered `(1 + w)` weights).
    InvalidNormCentering {
        tensor: String,
        signed_mean: f64,
        positive_fraction: f64,
        expected_class: &'static str,
    },
    /// Required companion GGUF sidecar (such as external `Hy4.1-flash-Engram-BF16.gguf`) is absent.
    MissingCompanionFile {
        kind: &'static str,
        expected: String,
    },
}

impl From<Hy4ConfigError> for WeightsError {
    fn from(err: Hy4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<GgufError> for WeightsError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl fmt::Display for WeightsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Index { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::Config(err) => fmt::Display::fmt(err, formatter),
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Header { path, reason } => write!(formatter, "{}: {reason}", path.display()),
            Self::UnknownDtype { path, key, dtype } => write!(
                formatter,
                "{}: tensor '{key}' uses unsupported dtype '{dtype}'",
                path.display()
            ),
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
            Self::Gguf(err) => write!(formatter, "GGUF weight error: {err}"),
            Self::InvalidNormCentering {
                tensor,
                signed_mean,
                positive_fraction,
                expected_class,
            } => write!(
                formatter,
                "norm tensor '{tensor}' failed {expected_class} centering check (signed_mean={signed_mean:.5}, positive_fraction={positive_fraction:.4})"
            ),
            Self::MissingCompanionFile { kind, expected } => write!(
                formatter,
                "missing required {kind} companion file (expected '{expected}')"
            ),
        }
    }
}

impl std::error::Error for WeightsError {}

fn read_directory_precision(directory: &Path) -> Result<CheckpointPrecision, WeightsError> {
    let config_path = directory.join("config.json");
    if !config_path.is_file() {
        return Ok(CheckpointPrecision::UnquantizedOrMixed);
    }
    let bytes = std::fs::read(&config_path).map_err(|err| WeightsError::Index {
        path: config_path.clone(),
        reason: format!("cannot read config.json: {err}"),
    })?;
    let doc: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|err| WeightsError::Index {
            path: config_path.clone(),
            reason: format!("config.json is not valid JSON: {error}", error = err),
        })?;
    let Some(quant_val) = doc
        .get("quantization")
        .or_else(|| doc.get("quantization_config"))
    else {
        return Ok(CheckpointPrecision::UnquantizedOrMixed);
    };
    if quant_val.is_null() {
        return Ok(CheckpointPrecision::UnquantizedOrMixed);
    }
    // `dfly/config.json` uses `{"group_size": 64}` without `bits`, mixing Q4/Q8 per tensor.
    if quant_val
        .as_object()
        .is_some_and(|obj| obj.get("bits").is_none())
    {
        return Ok(CheckpointPrecision::UnquantizedOrMixed);
    }
    let parsed = Hy4QuantizationConfig::from_value(quant_val)?;
    Ok(CheckpointPrecision::Affine(parsed))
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

    // Reject overlapping tensor byte spans within the same shard.
    let mut spans: Vec<(u64, u64, &str)> = tensors
        .values()
        .filter(|meta| meta.byte_len > 0)
        .map(|meta| {
            (
                meta.file_offset,
                meta.file_offset + meta.byte_len as u64,
                meta.name.as_str(),
            )
        })
        .collect();
    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(WeightsError::CorruptSpan {
                path: path.to_path_buf(),
                key: pair[1].2.to_string(),
            });
        }
    }

    Ok(tensors)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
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

fn decode_float_bytes(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, &'static str> {
    match dtype {
        Dtype::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err("BF16 byte slice length is not even");
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
            }
            Ok(out)
        }
        Dtype::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err("F16 byte slice length is not even");
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(*chunk)));
            }
            Ok(out)
        }
        Dtype::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err("F32 byte slice length is not divisible by 4");
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        Dtype::U32 | Dtype::I32 | Dtype::U8 => {
            Err("expected floating-point tensor (BF16, F16, or F32)")
        }
    }
}

fn decode_sb_elem(dtype: Dtype, bytes: &[u8]) -> f32 {
    match dtype {
        Dtype::Bf16 => bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        Dtype::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => 0.0,
    }
}

/// Unpack and dequantize `rows * in_features` affine group-64 weights matching
/// `mlx.core.dequantize` (`value = q * scale + bias`), supporting `BF16` or `F32`
/// `scales`/`biases`.
pub fn dequantize_affine_block(
    bits: QuantBits,
    sb_dtype: Dtype,
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
    rows: usize,
    in_features: usize,
) -> Result<Vec<f32>, WeightsError> {
    if !matches!(sb_dtype, Dtype::Bf16 | Dtype::F32) {
        return Err(WeightsError::UnsupportedQuantization(format!(
            "scales/biases dtype must be BF16 or F32, got {sb_dtype:?}"
        )));
    }
    if !in_features.is_multiple_of(QUANT_GROUP) {
        return Err(WeightsError::UnsupportedQuantization(format!(
            "in_features ({in_features}) is not divisible by group {QUANT_GROUP}"
        )));
    }
    let groups_per_row = in_features / QUANT_GROUP;
    let row_packed_bytes = bits.packed_words(in_features) * 4;
    let sb_elem_bytes = sb_dtype.width();
    let row_sb_bytes = groups_per_row * sb_elem_bytes;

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
            let off = g * sb_elem_bytes;
            let scale = decode_sb_elem(sb_dtype, &s_row[off..off + sb_elem_bytes]);
            let bias = decode_sb_elem(sb_dtype, &b_row[off..off + sb_elem_bytes]);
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

/// Discover root-level safetensors shards when neither `index.json` nor
/// `model.safetensors.index.json` exists (used by `Hy4-flash-MLX-Q4s`).
fn discover_root_safetensors(directory: &Path) -> Result<Vec<String>, WeightsError> {
    let entries = std::fs::read_dir(directory).map_err(|err| WeightsError::Index {
        path: directory.to_path_buf(),
        reason: format!("cannot scan checkpoint directory: {err}"),
    })?;
    let mut shards = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| WeightsError::Index {
            path: directory.to_path_buf(),
            reason: format!("cannot read directory entry: {err}"),
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.ends_with(".safetensors") {
            shards.push(name.to_string());
        }
    }
    shards.sort();
    Ok(shards)
}

/// Page-cache-bypassing `pread` handles over root safetensors shards.
pub(crate) struct NocacheShardReaders {
    files: Vec<(PathBuf, File)>,
}

impl NocacheShardReaders {
    /// Read `dst.len()` bytes from `(shard_index, file_offset)` via `pread`.
    pub(crate) fn read_exact_at(
        &self,
        shard_index: usize,
        file_offset: u64,
        key: &str,
        dst: &mut [u8],
    ) -> Result<(), WeightsError> {
        let (path, file) =
            self.files
                .get(shard_index)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: PathBuf::new(),
                    key: key.to_string(),
                })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            file.read_exact_at(dst, file_offset)
                .map_err(|source| WeightsError::Io {
                    path: path.clone(),
                    source,
                })
        }
        #[cfg(not(unix))]
        {
            let _ = (file, file_offset, dst);
            Err(WeightsError::Io {
                path: path.clone(),
                source: std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "NocacheShardReaders requires Unix FileExt::read_exact_at",
                ),
            })
        }
    }

    /// Read a sub-slice `[rel_offset .. rel_offset + len]` of `meta` into a fresh `Vec<u8>`.
    pub(crate) fn read_slice(
        &self,
        meta: &TensorMeta,
        rel_offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, WeightsError> {
        let path = self
            .files
            .get(meta.shard_index)
            .map(|(p, _)| p.clone())
            .unwrap_or_default();
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.clone(),
                key: meta.name.clone(),
            })?;
        if end > meta.byte_len {
            return Err(WeightsError::CorruptSpan {
                path,
                key: meta.name.clone(),
            });
        }
        let mut out = vec![0u8; len];
        self.read_exact_at(
            meta.shard_index,
            meta.file_offset + rel_offset as u64,
            &meta.name,
            &mut out,
        )?;
        Ok(out)
    }
}

/// Validated safetensors directory handle for `Hy4-flash` or `DFly2` checkpoints.
#[derive(Debug, Clone)]
pub struct Hy4Weights {
    directory: PathBuf,
    precision: CheckpointPrecision,
    shard_paths: Vec<PathBuf>,
    tensors: BTreeMap<String, TensorMeta>,
}

impl Hy4Weights {
    /// Open and validate a `Hy4-flash` checkpoint directory.
    ///
    /// Supports:
    /// 1. Genie converted directories (`index.json`)
    /// 2. Sharded HF/MLX directories (`model.safetensors.index.json`)
    /// 3. Root-level sharded MLX directories without an index JSON
    ///    (`model-00001-of-00025.safetensors`, skipping `engrams/` & `dfly/`)
    /// 4. Single-file checkpoints (`model.safetensors`)
    pub fn open(directory: &Path) -> Result<Self, WeightsError> {
        let genie_idx = directory.join("index.json");
        let hf_idx = directory.join("model.safetensors.index.json");

        let (precision, shard_names, declared_map) = if genie_idx.is_file() {
            let bytes = std::fs::read(&genie_idx).map_err(|err| WeightsError::Index {
                path: genie_idx.clone(),
                reason: format!("cannot read index.json: {err}"),
            })?;
            let parsed: SafetensorsIndex =
                serde_json::from_slice(&bytes).map_err(|err| WeightsError::Index {
                    path: genie_idx.clone(),
                    reason: format!("invalid index.json: {err}"),
                })?;
            let precision = read_directory_precision(directory)?;
            let mut names: Vec<String> = parsed.weight_map.values().cloned().collect();
            names.sort();
            names.dedup();
            (precision, names, Some(parsed.weight_map))
        } else if hf_idx.is_file() {
            let bytes = std::fs::read(&hf_idx).map_err(|err| WeightsError::Index {
                path: hf_idx.clone(),
                reason: format!("cannot read model.safetensors.index.json: {err}"),
            })?;
            let parsed: SafetensorsIndex =
                serde_json::from_slice(&bytes).map_err(|err| WeightsError::Index {
                    path: hf_idx.clone(),
                    reason: format!("invalid model.safetensors.index.json: {err}"),
                })?;
            let precision = read_directory_precision(directory)?;
            let mut names: Vec<String> = parsed.weight_map.values().cloned().collect();
            names.sort();
            names.dedup();
            (precision, names, Some(parsed.weight_map))
        } else {
            let names = discover_root_safetensors(directory)?;
            if names.is_empty() {
                return Err(WeightsError::Index {
                    path: directory.to_path_buf(),
                    reason: "no .safetensors shards found in checkpoint directory".to_string(),
                });
            }
            let precision = read_directory_precision(directory)?;
            (precision, names, None)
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
                    .ok_or_else(|| WeightsError::MissingTensor(tensor_key.clone()))?;
                tensors.insert(tensor_key, meta);
            }
        } else {
            for shard_map in all_shard_tensors {
                for (key, meta) in shard_map {
                    if tensors.insert(key.clone(), meta).is_some() {
                        return Err(WeightsError::Header {
                            path: directory.to_path_buf(),
                            reason: format!("duplicate tensor key '{key}' across shards"),
                        });
                    }
                }
            }
        }

        Ok(Self {
            directory: directory.to_path_buf(),
            precision,
            shard_paths,
            tensors,
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn precision(&self) -> &CheckpointPrecision {
        &self.precision
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Open a single standalone `.safetensors` file (for example root `dfly.safetensors`).
    pub fn open_single_file(file_path: &Path) -> Result<Self, WeightsError> {
        let dir = file_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let precision =
            read_directory_precision(&dir).unwrap_or(CheckpointPrecision::UnquantizedOrMixed);
        let parsed = parse_shard_header(file_path, 0)?;
        let tensors = parsed
            .into_iter()
            .filter(|(k, _)| !k.starts_with(PAD_PREFIX))
            .collect();
        Ok(Self {
            directory: dir,
            precision,
            shard_paths: vec![file_path.to_path_buf()],
            tensors,
        })
    }

    /// Open only the shards and tensors from `model.safetensors.index.json` (or
    /// `index.json`) whose tensor key satisfies `predicate`.
    ///
    /// Returns `Ok(None)` when no index file exists or zero tensors match.
    pub fn open_filtered(
        directory: &Path,
        predicate: impl Fn(&str) -> bool,
    ) -> Result<Option<Self>, WeightsError> {
        let idx_path = if directory.join("index.json").is_file() {
            directory.join("index.json")
        } else if directory.join("model.safetensors.index.json").is_file() {
            directory.join("model.safetensors.index.json")
        } else {
            return Ok(None);
        };
        let bytes = std::fs::read(&idx_path).map_err(|err| WeightsError::Index {
            path: idx_path.clone(),
            reason: format!("cannot read {}: {err}", idx_path.display()),
        })?;
        let parsed: SafetensorsIndex =
            serde_json::from_slice(&bytes).map_err(|err| WeightsError::Index {
                path: idx_path.clone(),
                reason: format!("invalid {}: {err}", idx_path.display()),
            })?;
        let matched: Vec<(String, String)> = parsed
            .weight_map
            .into_iter()
            .filter(|(k, _)| !k.starts_with(PAD_PREFIX) && predicate(k))
            .collect();
        if matched.is_empty() {
            return Ok(None);
        }
        let mut shard_names: Vec<String> = matched.iter().map(|(_, s)| s.clone()).collect();
        shard_names.sort();
        shard_names.dedup();

        let precision =
            read_directory_precision(directory).unwrap_or(CheckpointPrecision::UnquantizedOrMixed);
        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut all_shard_tensors = Vec::with_capacity(shard_names.len());
        for (idx, shard_name) in shard_names.iter().enumerate() {
            let shard_path = directory.join(shard_name);
            let header = parse_shard_header(&shard_path, idx)?;
            shard_paths.push(shard_path);
            all_shard_tensors.push(header);
        }
        let mut tensors = BTreeMap::new();
        for (tensor_key, owner_name) in matched {
            let shard_idx = shard_names
                .binary_search(&owner_name)
                .map_err(|_| WeightsError::MissingTensor(tensor_key.clone()))?;
            let meta = all_shard_tensors[shard_idx]
                .get(&tensor_key)
                .cloned()
                .ok_or_else(|| WeightsError::MissingTensor(tensor_key.clone()))?;
            tensors.insert(tensor_key, meta);
        }
        Ok(Some(Self {
            directory: directory.to_path_buf(),
            precision,
            shard_paths,
            tensors,
        }))
    }

    /// Resolve an inline Engram embedding table for `resolved_layer_idx` (0-based)
    /// when stored inside `model.safetensors.index.json` shards (BF16 or affine quantized).
    pub fn resolve_inline_engram_embedding(
        &self,
        resolved_layer_idx: usize,
        expected_dim: usize,
    ) -> Result<Option<InlineEngramEmbedding>, WeightsError> {
        let prefixes = [
            format!(
                "language_model.model.layers.{resolved_layer_idx}.engram_layer.multi_head_embedding.embedding"
            ),
            format!(
                "model.layers.{resolved_layer_idx}.engram_layer.multi_head_embedding.embedding"
            ),
        ];
        for prefix in &prefixes {
            let weight_key = format!("{prefix}.weight");
            let Some(weight) = self.tensors.get(&weight_key).cloned() else {
                continue;
            };
            let path = self.shard_paths[weight.shard_index].clone();
            let scales_key = format!("{prefix}.scales");
            let biases_key = format!("{prefix}.biases");
            if let (Some(scales), Some(biases)) = (
                self.tensors.get(&scales_key).cloned(),
                self.tensors.get(&biases_key).cloned(),
            ) {
                if weight.dtype != Dtype::U32 || weight.shape.len() != 2 {
                    return Err(WeightsError::ShapeDisagreement {
                        key: weight.name,
                        reason: format!(
                            "expected 2D U32 quantized engram embedding, got {:?} {:?}",
                            weight.dtype, weight.shape
                        ),
                    });
                }
                let rows = weight.shape[0];
                let packed_cols = weight.shape[1];
                if scales.shape.len() != 2
                    || biases.shape.len() != 2
                    || scales.shape[0] != rows
                    || biases.shape[0] != rows
                    || scales.shape[1] != biases.shape[1]
                    || scales.shape[1] == 0
                {
                    return Err(WeightsError::ShapeDisagreement {
                        key: scales.name,
                        reason: format!(
                            "expected [{rows}, num_groups] matching biases, got scales {:?}, biases {:?}",
                            scales.shape, biases.shape
                        ),
                    });
                }
                if weight.shard_index != scales.shard_index
                    || weight.shard_index != biases.shard_index
                {
                    return Err(WeightsError::Header {
                        path,
                        reason: format!(
                            "inline quantized engram '{prefix}' tensors span multiple shards"
                        ),
                    });
                }
                let num_groups = scales.shape[1];
                if expected_dim == 0 || !expected_dim.is_multiple_of(num_groups) {
                    return Err(WeightsError::ShapeDisagreement {
                        key: scales.name,
                        reason: format!(
                            "num_groups={num_groups} does not divide dim={expected_dim}"
                        ),
                    });
                }
                let group_size = expected_dim / num_groups;
                let total_bits = packed_cols * 32;
                if !total_bits.is_multiple_of(expected_dim) {
                    return Err(WeightsError::ShapeDisagreement {
                        key: weight.name,
                        reason: format!(
                            "packed_cols={packed_cols} does not pack dim={expected_dim}"
                        ),
                    });
                }
                let bits = (total_bits / expected_dim) as u32;
                if !matches!(bits, 4 | 8) {
                    return Err(WeightsError::ShapeDisagreement {
                        key: weight.name,
                        reason: format!("unsupported affine {bits}-bit engram (supported: 4 or 8)"),
                    });
                }
                return Ok(Some(InlineEngramEmbedding::QuantizedAffine {
                    layer: resolved_layer_idx,
                    path,
                    weight,
                    scales,
                    biases,
                    bits,
                    group_size,
                    dim: expected_dim,
                }));
            }
            if weight.dtype != Dtype::Bf16
                || weight.shape.len() != 2
                || weight.shape[1] != expected_dim
            {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight.name,
                    reason: format!(
                        "expected BF16 [rows, {expected_dim}], got {:?} {:?}",
                        weight.dtype, weight.shape
                    ),
                });
            }
            return Ok(Some(InlineEngramEmbedding::Bf16 {
                layer: resolved_layer_idx,
                path,
                weight,
            }));
        }
        Ok(None)
    }

    /// Map each shard copy-on-write for zero-copy Metal GPU buffer views.
    ///
    /// Note: skips shards containing inline NVMe Engram tables (which can be
    /// 30–118 GiB and are read row-by-row via `F_NOCACHE` `pread` instead).
    /// Failed shards log a warning and return `None` so callers fall back to `F_NOCACHE` `pread`.
    pub(crate) fn map_shards(&self) -> Vec<Option<crate::mmap::MappedShard>> {
        let mut engram_shards = vec![false; self.shard_paths.len()];
        for (key, meta) in &self.tensors {
            if is_engram_embedding_tensor(key) {
                if let Some(slot) = engram_shards.get_mut(meta.shard_index) {
                    *slot = true;
                }
            }
        }
        self.shard_paths
            .iter()
            .enumerate()
            .map(|(idx, path)| {
                if engram_shards[idx] {
                    return None;
                }
                match crate::mmap::MappedShard::open(path) {
                    Ok(mapped) => Some(mapped),
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Metal,
                            model = crate::MODEL_TYPE,
                            "mmap failed for shard {} ({err}); falling back to F_NOCACHE pread",
                            path.display()
                        );
                        None
                    }
                }
            })
            .collect()
    }

    /// Open every root safetensors shard with `F_NOCACHE` + `F_RDAHEAD = 0` for
    /// page-cache-bypassing `pread` uploads when row-interleaving or streaming.
    pub(crate) fn open_nocache_readers(&self) -> Result<NocacheShardReaders, WeightsError> {
        let mut files = Vec::with_capacity(self.shard_paths.len());
        for path in &self.shard_paths {
            let file =
                crate::mmap::open_nocache_readonly(path).map_err(|source| WeightsError::Io {
                    path: path.clone(),
                    source,
                })?;
            files.push((path.clone(), file));
        }
        Ok(NocacheShardReaders { files })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor(&self, key: &str) -> Option<&TensorMeta> {
        self.tensors.get(key)
    }

    pub fn tensor_any(&self, candidates: &[&str]) -> Option<&TensorMeta> {
        candidates.iter().find_map(|&k| self.tensors.get(k))
    }

    /// Deterministic SHA-256 identity over precision metadata and ordered shards.
    pub fn weight_identity(&self) -> Result<String, WeightsError> {
        let mut hasher = Sha256::new();
        update_framed(&mut hasher, WEIGHT_IDENTITY_VERSION.as_bytes());
        match &self.precision {
            CheckpointPrecision::UnquantizedOrMixed => update_framed(&mut hasher, b"mixed_or_bf16"),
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
        let path =
            self.shard_paths
                .get(meta.shard_index)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: self.directory.clone(),
                    key: meta.name.clone(),
                })?;
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.clone(),
                key: meta.name.clone(),
            })?;
        if end > meta.byte_len {
            return Err(WeightsError::CorruptSpan {
                path: path.clone(),
                key: meta.name.clone(),
            });
        }
        let mut file = File::open(path).map_err(|source| WeightsError::Io {
            path: path.clone(),
            source,
        })?;
        let seek_offset = meta
            .file_offset
            .checked_add(rel_offset as u64)
            .ok_or_else(|| WeightsError::CorruptSpan {
                path: path.clone(),
                key: meta.name.clone(),
            })?;
        file.seek(SeekFrom::Start(seek_offset))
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

    /// Read a signed 32-bit integer tensor (`I32`, such as `engram_lookup_table`).
    pub fn read_i32(&self, meta: &TensorMeta) -> Result<Vec<i32>, WeightsError> {
        if meta.dtype != Dtype::I32 {
            return Err(WeightsError::ShapeDisagreement {
                key: meta.name.clone(),
                reason: format!("expected I32 tensor, got {:?}", meta.dtype),
            });
        }
        let bytes = self.read_slice(meta, 0, meta.byte_len)?;
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    /// Dequantize or decode an entire [`Linear2d`] matrix (`[out, in]`) into `Vec<f32>`.
    pub fn read_linear_2d_f32(&self, linear: &Linear2d) -> Result<Vec<f32>, WeightsError> {
        match linear {
            Linear2d::Dense { weight, .. } => self.read_f32(weight),
            Linear2d::Quantized(q) => {
                let p = self.read_slice(&q.packed, 0, q.packed.byte_len)?;
                let s = self.read_slice(&q.scales, 0, q.scales.byte_len)?;
                let b = self.read_slice(&q.biases, 0, q.biases.byte_len)?;
                dequantize_affine_block(q.bits, q.scales.dtype, &p, &s, &b, q.shape.0, q.shape.1)
            }
        }
    }

    /// Decode a single output row `row_index` (`[in_features]`) from `linear`.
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
                let err_path = || {
                    self.shard_paths
                        .get(weight.shard_index)
                        .cloned()
                        .unwrap_or_else(|| self.directory.clone())
                };
                let row_bytes = cols.checked_mul(weight.dtype.width()).ok_or_else(|| {
                    WeightsError::CorruptSpan {
                        path: err_path(),
                        key: weight.name.clone(),
                    }
                })?;
                let row_offset =
                    row_index
                        .checked_mul(row_bytes)
                        .ok_or_else(|| WeightsError::CorruptSpan {
                            path: err_path(),
                            key: weight.name.clone(),
                        })?;
                let raw = self.read_slice(weight, row_offset, row_bytes)?;
                decode_float_bytes(weight.dtype, &raw).map_err(|reason| {
                    WeightsError::ShapeDisagreement {
                        key: weight.name.clone(),
                        reason: reason.to_string(),
                    }
                })
            }
            Linear2d::Quantized(q) => {
                let err_path = |meta: &TensorMeta| {
                    self.shard_paths
                        .get(meta.shard_index)
                        .cloned()
                        .unwrap_or_else(|| self.directory.clone())
                };
                let p_stride = q.bits.packed_words(cols).checked_mul(4).ok_or_else(|| {
                    WeightsError::CorruptSpan {
                        path: err_path(&q.packed),
                        key: q.packed.name.clone(),
                    }
                })?;
                let sb_stride = (cols / QUANT_GROUP)
                    .checked_mul(q.scales.dtype.width())
                    .ok_or_else(|| WeightsError::CorruptSpan {
                        path: err_path(&q.scales),
                        key: q.scales.name.clone(),
                    })?;
                let p_offset =
                    row_index
                        .checked_mul(p_stride)
                        .ok_or_else(|| WeightsError::CorruptSpan {
                            path: err_path(&q.packed),
                            key: q.packed.name.clone(),
                        })?;
                let sb_offset =
                    row_index
                        .checked_mul(sb_stride)
                        .ok_or_else(|| WeightsError::CorruptSpan {
                            path: err_path(&q.scales),
                            key: q.scales.name.clone(),
                        })?;
                let p = self.read_slice(&q.packed, p_offset, p_stride)?;
                let s = self.read_slice(&q.scales, sb_offset, sb_stride)?;
                let b = self.read_slice(&q.biases, sb_offset, sb_stride)?;
                dequantize_affine_block(q.bits, q.scales.dtype, &p, &s, &b, 1, cols)
            }
        }
    }

    /// Sum of `byte_len` across all indexed non-padding target-model tensors.
    ///
    /// Excludes external/inline NVMe Engram embedding tables and inline `DFly2`
    /// drafter weights so GPU residency estimates only count target model weights.
    pub fn total_weight_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|(k, _)| !is_engram_embedding_tensor(k) && !is_dfly_tensor(k))
            .map(|(_, meta)| meta.byte_len)
            .fold(0usize, usize::saturating_add)
    }

    /// Sum of `byte_len` across every indexed tensor in this `Hy4Weights` handle
    /// without filtering (used by dedicated `Dfly2Weights` handles).
    pub(crate) fn raw_tensor_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|meta| meta.byte_len)
            .fold(0usize, usize::saturating_add)
    }

    /// Sum of `byte_len` across all indexed `vision_tower.*`, `vision_model.*`, or `vit.*` tensors.
    pub fn vision_weight_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|(k, _)| {
                k.starts_with("vision_tower.")
                    || k.starts_with("vision_model.")
                    || k.starts_with("vit.")
            })
            .map(|(_, meta)| meta.byte_len)
            .fold(0usize, usize::saturating_add)
    }

    /// Build a validated per-layer disk index for sparse LatentMoE experts (`switch_mlp`).
    pub fn build_expert_disk_index(
        &self,
        config: &Hy4Config,
    ) -> Result<Hy4ExpertDiskIndex, WeightsError> {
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

        let num_layers = config.text.num_hidden_layers;
        let num_experts = config.text.n_routed_experts;
        let moe_inter = config.text.moe_intermediate_size;
        let latent_dim = config.text.latent_expert_dim();

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            match config.text.layer_mlp_kind(l) {
                Some(Hy4MlpKind::Dense) => layers.push(None),
                Some(Hy4MlpKind::Sparse) => {
                    let (w13, w2) =
                        self.resolve_layer_experts_3d(l, num_experts, moe_inter, latent_dim)?;
                    layers.push(Some(LayerExpertDiskIndex::from_resolved(
                        l,
                        &w13,
                        &w2,
                        Arc::clone(&shard_info),
                    )?));
                }
                None => {
                    return Err(WeightsError::ShapeDisagreement {
                        key: format!("text_config.mlp_layer_types[{l}]"),
                        reason: "unknown MLP layer kind".to_string(),
                    });
                }
            }
        }
        Ok(Hy4ExpertDiskIndex { layers })
    }

    /// Total on-disk routed expert bytes across all sparse MoE layers (`switch_mlp`).
    pub fn total_routed_expert_bytes(&self, config: &Hy4Config) -> Result<usize, WeightsError> {
        let idx = self.build_expert_disk_index(config)?;
        Ok(idx.total_routed_expert_bytes())
    }

    /// Total GPU-resident non-expert weight bytes (`total_weight_bytes - total_routed_expert_bytes`).
    ///
    /// Excludes NVMe-streamed Engram tables (`engrams/*.safetensors`).
    pub fn non_expert_weight_bytes(&self, config: &Hy4Config) -> Result<usize, WeightsError> {
        let routed = self.total_routed_expert_bytes(config)?;
        Ok(self.total_weight_bytes().saturating_sub(routed))
    }

    /// Total GPU-resident non-expert weight bytes computed from an existing [`Hy4ExpertDiskIndex`].
    pub fn non_expert_weight_bytes_from_index(&self, index: &Hy4ExpertDiskIndex) -> usize {
        self.total_weight_bytes()
            .saturating_sub(index.total_routed_expert_bytes())
    }

    /// External NVMe Engram table byte total (`engram-store.json`), returning `0` if
    /// no `engram-store.json` is present in `self.directory()`.
    pub fn engram_disk_bytes(&self) -> Result<u64, WeightsError> {
        let path = self.directory.join("engram-store.json");
        if !path.is_file() {
            return Ok(0);
        }
        let manifest = EngramStoreManifest::from_file(&path)?;
        Ok(manifest.total_disk_bytes()?)
    }

    fn effective_bits_override(&self, module_base: &str) -> Option<QuantBits> {
        let CheckpointPrecision::Affine(q) = &self.precision else {
            return None;
        };
        let mut best: Option<(usize, Option<&crate::config::Hy4ModuleQuantization>)> = None;
        for (raw_pat, spec) in &q.overrides {
            let pat = raw_pat.strip_suffix(".weight").unwrap_or(raw_pat);
            let matches = module_base == pat
                || (module_base.starts_with(pat)
                    && matches!(module_base.as_bytes().get(pat.len()), Some(&b'.')))
                || module_base.ends_with(&format!(".{pat}"));
            if matches && best.is_none_or(|(len, _)| pat.len() > len) {
                best = Some((pat.len(), spec.as_ref()));
            }
        }
        match best {
            Some((_, None)) => None,
            Some((_, Some(mq))) => QuantBits::from_u32(mq.bits),
            None => QuantBits::from_u32(q.bits),
        }
    }

    fn infer_bits_from_affine_shapes(
        &self,
        key: &str,
        packed_words: usize,
        in_features: usize,
        scales: &TensorMeta,
        biases: &TensorMeta,
    ) -> Result<QuantBits, WeightsError> {
        if !in_features.is_multiple_of(QUANT_GROUP) {
            return Err(WeightsError::ShapeDisagreement {
                key: key.to_string(),
                reason: format!(
                    "quantized in_features={in_features} not divisible by {QUANT_GROUP}"
                ),
            });
        }
        if scales.dtype != biases.dtype || !matches!(scales.dtype, Dtype::Bf16 | Dtype::F32) {
            return Err(WeightsError::ShapeDisagreement {
                key: scales.name.clone(),
                reason: format!(
                    "scales ({:?}) and biases ({:?}) must match and be BF16 or F32",
                    scales.dtype, biases.dtype
                ),
            });
        }
        for bits in [QuantBits::Q4, QuantBits::Q5, QuantBits::Q6, QuantBits::Q8] {
            if bits.packed_words(in_features) == packed_words {
                return Ok(bits);
            }
        }
        Err(WeightsError::ShapeDisagreement {
            key: key.to_string(),
            reason: format!(
                "packed words {packed_words} does not match Q4/Q5/Q6/Q8 for in_features={in_features}"
            ),
        })
    }

    fn resolve_tensor_exact(
        &self,
        candidates: &[String],
        expected_shape: Option<&[usize]>,
        allowed_dtypes: &[Dtype],
    ) -> Result<TensorMeta, WeightsError> {
        let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
        let meta = self
            .tensor_any(&refs)
            .cloned()
            .ok_or_else(|| WeightsError::MissingTensor(candidates.join(" | ")))?;
        if !allowed_dtypes.is_empty() && !allowed_dtypes.contains(&meta.dtype) {
            return Err(WeightsError::ShapeDisagreement {
                key: meta.name.clone(),
                reason: format!("expected dtype in {allowed_dtypes:?}, got {:?}", meta.dtype),
            });
        }
        if let Some(shape) = expected_shape {
            if meta.shape != shape {
                return Err(WeightsError::ShapeDisagreement {
                    key: meta.name.clone(),
                    reason: format!("expected shape {shape:?}, got {:?}", meta.shape),
                });
            }
        }
        Ok(meta)
    }

    fn resolve_optional_tensor(
        &self,
        candidates: &[String],
        expected_shape: Option<&[usize]>,
        allowed_dtypes: &[Dtype],
    ) -> Result<Option<TensorMeta>, WeightsError> {
        let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
        let Some(meta) = self.tensor_any(&refs).cloned() else {
            return Ok(None);
        };
        if !allowed_dtypes.is_empty() && !allowed_dtypes.contains(&meta.dtype) {
            return Err(WeightsError::ShapeDisagreement {
                key: meta.name.clone(),
                reason: format!("expected dtype in {allowed_dtypes:?}, got {:?}", meta.dtype),
            });
        }
        if let Some(shape) = expected_shape {
            if meta.shape != shape {
                return Err(WeightsError::ShapeDisagreement {
                    key: meta.name.clone(),
                    reason: format!("expected shape {shape:?}, got {:?}", meta.shape),
                });
            }
        }
        Ok(Some(meta))
    }

    fn resolve_linear_2d(
        &self,
        weight_candidates: &[String],
        out_features: usize,
        in_features: usize,
    ) -> Result<Linear2d, WeightsError> {
        let refs: Vec<&str> = weight_candidates.iter().map(String::as_str).collect();
        let weight = self
            .tensor_any(&refs)
            .cloned()
            .ok_or_else(|| WeightsError::MissingTensor(weight_candidates.join(" | ")))?;
        if weight.shape.len() != 2 || weight.shape[0] != out_features {
            return Err(WeightsError::ShapeDisagreement {
                key: weight.name.clone(),
                reason: format!("expected [{out_features}, *], got {:?}", weight.shape),
            });
        }
        if weight.dtype == Dtype::U32 {
            let base = weight.name.strip_suffix(".weight").unwrap_or(&weight.name);
            let scales = self
                .tensor(&format!("{base}.scales"))
                .cloned()
                .ok_or_else(|| WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "scales".to_string(),
                })?;
            let biases = self
                .tensor(&format!("{base}.biases"))
                .cloned()
                .ok_or_else(|| WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "biases".to_string(),
                })?;
            let expected_groups = in_features / QUANT_GROUP;
            if scales.shape != [out_features, expected_groups]
                || biases.shape != [out_features, expected_groups]
            {
                return Err(WeightsError::ShapeDisagreement {
                    key: scales.name.clone(),
                    reason: format!(
                        "expected scales/biases shape [{out_features}, {expected_groups}], got {:?} / {:?}",
                        scales.shape, biases.shape
                    ),
                });
            }
            let bits = self.infer_bits_from_affine_shapes(
                &weight.name,
                weight.shape[1],
                in_features,
                &scales,
                &biases,
            )?;
            if let Some(declared_bits) = self.effective_bits_override(base) {
                if declared_bits != bits {
                    return Err(WeightsError::ShapeDisagreement {
                        key: weight.name.clone(),
                        reason: format!(
                            "packed shape indicates Q{}, but config override declared Q{}",
                            bits.bits(),
                            declared_bits.bits()
                        ),
                    });
                }
            }
            Ok(Linear2d::Quantized(Quantized2d {
                bits,
                packed: weight,
                scales,
                biases,
                shape: (out_features, in_features),
            }))
        } else {
            if !matches!(weight.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight.name.clone(),
                    reason: format!(
                        "expected dense float or U32 quantized, got {:?}",
                        weight.dtype
                    ),
                });
            }
            if weight.shape[1] != in_features {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight.name.clone(),
                    reason: format!(
                        "expected [{out_features}, {in_features}], got {:?}",
                        weight.shape
                    ),
                });
            }
            Ok(Linear2d::Dense {
                weight,
                shape: (out_features, in_features),
            })
        }
    }

    fn resolve_linear_2d_with_bias(
        &self,
        base_candidates: &[String],
        out_features: usize,
        in_features: usize,
        require_bias: bool,
    ) -> Result<Linear2dWithBias, WeightsError> {
        let weight_cands: Vec<String> = base_candidates
            .iter()
            .map(|b| format!("{b}.weight"))
            .collect();
        let bias_cands: Vec<String> = base_candidates
            .iter()
            .map(|b| format!("{b}.bias"))
            .collect();
        let weight = self.resolve_linear_2d(&weight_cands, out_features, in_features)?;
        let bias = if require_bias {
            Some(self.resolve_tensor_exact(
                &bias_cands,
                Some(&[out_features]),
                &[Dtype::Bf16, Dtype::F32],
            )?)
        } else {
            self.resolve_optional_tensor(
                &bias_cands,
                Some(&[out_features]),
                &[Dtype::Bf16, Dtype::F32],
            )?
        };
        Ok(Linear2dWithBias { weight, bias })
    }

    fn resolve_linear_3d(
        &self,
        weight_candidates: &[String],
        d0: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<ExpertLinear3d, WeightsError> {
        let refs: Vec<&str> = weight_candidates.iter().map(String::as_str).collect();
        let weight = self
            .tensor_any(&refs)
            .cloned()
            .ok_or_else(|| WeightsError::MissingTensor(weight_candidates.join(" | ")))?;
        if weight.shape.len() != 3 || weight.shape[0] != d0 || weight.shape[1] != out_features {
            return Err(WeightsError::ShapeDisagreement {
                key: weight.name.clone(),
                reason: format!("expected [{d0}, {out_features}, *], got {:?}", weight.shape),
            });
        }
        if weight.dtype == Dtype::U32 {
            let base = weight.name.strip_suffix(".weight").unwrap_or(&weight.name);
            let scales = self
                .tensor(&format!("{base}.scales"))
                .cloned()
                .ok_or_else(|| WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "scales".to_string(),
                })?;
            let biases = self
                .tensor(&format!("{base}.biases"))
                .cloned()
                .ok_or_else(|| WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "biases".to_string(),
                })?;
            let expected_groups = in_features / QUANT_GROUP;
            if scales.shape != [d0, out_features, expected_groups]
                || biases.shape != [d0, out_features, expected_groups]
            {
                return Err(WeightsError::ShapeDisagreement {
                    key: scales.name.clone(),
                    reason: format!(
                        "expected scales/biases shape [{d0}, {out_features}, {expected_groups}], got {:?} / {:?}",
                        scales.shape, biases.shape
                    ),
                });
            }
            let bits = self.infer_bits_from_affine_shapes(
                &weight.name,
                weight.shape[2],
                in_features,
                &scales,
                &biases,
            )?;
            if let Some(declared_bits) = self.effective_bits_override(base) {
                if declared_bits != bits {
                    return Err(WeightsError::ShapeDisagreement {
                        key: weight.name.clone(),
                        reason: format!(
                            "packed shape indicates Q{}, but config override declared Q{}",
                            bits.bits(),
                            declared_bits.bits()
                        ),
                    });
                }
            }
            Ok(ExpertLinear3d::Quantized(Quantized3d {
                bits,
                packed: weight,
                scales,
                biases,
                shape: (d0, out_features, in_features),
            }))
        } else {
            if !matches!(weight.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight.name.clone(),
                    reason: format!(
                        "expected dense float or U32 quantized, got {:?}",
                        weight.dtype
                    ),
                });
            }
            if weight.shape[2] != in_features {
                return Err(WeightsError::ShapeDisagreement {
                    key: weight.name.clone(),
                    reason: format!(
                        "expected [{d0}, {out_features}, {in_features}], got {:?}",
                        weight.shape
                    ),
                });
            }
            Ok(ExpertLinear3d::Dense {
                weight,
                shape: (d0, out_features, in_features),
            })
        }
    }

    fn resolve_layer_experts_3d(
        &self,
        layer_idx: usize,
        num_experts: usize,
        moe_inter: usize,
        latent_dim: usize,
    ) -> Result<(ExpertLinear3d, ExpertLinear3d), WeightsError> {
        let pre_interleaved_cands = [
            format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.w13.weight"),
            format!("model.layers.{layer_idx}.mlp.switch_mlp.w13.weight"),
            format!("language_model.model.layers.{layer_idx}.mlp.experts.w13.weight"),
            format!("model.layers.{layer_idx}.mlp.experts.w13.weight"),
        ];
        let pre_interleaved_refs: Vec<&str> =
            pre_interleaved_cands.iter().map(String::as_str).collect();
        let split_halves_cands = [
            format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_up_proj.weight"),
            format!("model.layers.{layer_idx}.mlp.switch_mlp.gate_up_proj.weight"),
            format!("language_model.model.layers.{layer_idx}.mlp.experts.gate_up_proj.weight"),
            format!("model.layers.{layer_idx}.mlp.experts.gate_up_proj.weight"),
        ];
        let split_halves_refs: Vec<&str> = split_halves_cands.iter().map(String::as_str).collect();

        let w13 = if self.tensor_any(&pre_interleaved_refs).is_some() {
            self.resolve_linear_3d(
                &pre_interleaved_cands,
                num_experts,
                moe_inter * 2,
                latent_dim,
            )?
        } else if self.tensor_any(&split_halves_refs).is_some() {
            let raw = self.resolve_linear_3d(
                &split_halves_cands,
                num_experts,
                moe_inter * 2,
                latent_dim,
            )?;
            ExpertLinear3d::SplitHalves(Box::new(raw))
        } else {
            let gate = self.resolve_linear_3d(
                &[
                    format!(
                        "language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"
                    ),
                    format!("model.layers.{layer_idx}.mlp.switch_mlp.gate_proj.weight"),
                ],
                num_experts,
                moe_inter,
                latent_dim,
            )?;
            let up = self.resolve_linear_3d(
                &[
                    format!(
                        "language_model.model.layers.{layer_idx}.mlp.switch_mlp.up_proj.weight"
                    ),
                    format!("model.layers.{layer_idx}.mlp.switch_mlp.up_proj.weight"),
                ],
                num_experts,
                moe_inter,
                latent_dim,
            )?;
            ExpertLinear3d::SplitInterleaved {
                gate: Box::new(gate),
                up: Box::new(up),
            }
        };
        let w2 = self.resolve_linear_3d(
            &[
                format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.w2.weight"),
                format!("model.layers.{layer_idx}.mlp.switch_mlp.w2.weight"),
                format!("language_model.model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"),
                format!("model.layers.{layer_idx}.mlp.switch_mlp.down_proj.weight"),
                format!("language_model.model.layers.{layer_idx}.mlp.experts.down_proj.weight"),
                format!("model.layers.{layer_idx}.mlp.experts.down_proj.weight"),
            ],
            num_experts,
            latent_dim,
            moe_inter,
        )?;
        Ok((w13, w2))
    }

    fn resolve_ihc_layer(
        &self,
        prefix: &str,
        alt_prefix: &str,
        sub: &str,
        hc_mult: usize,
        hidden_size: usize,
    ) -> Result<MappedIhcLayer, WeightsError> {
        let base_cands = [
            format!("{prefix}.{sub}.hc_pre.hc_base"),
            format!("{alt_prefix}.{sub}.hc_pre.hc_base"),
        ];
        let fn_cands = [
            format!("{prefix}.{sub}.hc_pre.hc_fn"),
            format!("{alt_prefix}.{sub}.hc_pre.hc_fn"),
        ];
        let scale_cands = [
            format!("{prefix}.{sub}.hc_pre.hc_scale"),
            format!("{alt_prefix}.{sub}.hc_pre.hc_scale"),
        ];
        Ok(MappedIhcLayer {
            hc_base: self.resolve_tensor_exact(&base_cands, Some(&[2 * hc_mult]), &[Dtype::F32])?,
            hc_fn: self.resolve_tensor_exact(
                &fn_cands,
                Some(&[2 * hc_mult, hc_mult * hidden_size]),
                &[Dtype::F32],
            )?,
            hc_scale: self.resolve_tensor_exact(&scale_cands, Some(&[2]), &[Dtype::F32])?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_mla_kv_b(
        &self,
        embed_q_cands: &[String],
        unembed_out_cands: &[String],
        kv_b_cands: &[String],
        num_heads: usize,
        qk_nope_head_dim: usize,
        v_head_dim: usize,
        kv_lora_rank: usize,
    ) -> Result<MappedMlaKvB, WeightsError> {
        let embed_refs: Vec<&str> = embed_q_cands.iter().map(String::as_str).collect();
        if self.tensor_any(&embed_refs).is_some() {
            let embed_q =
                self.resolve_linear_3d(embed_q_cands, num_heads, kv_lora_rank, qk_nope_head_dim)?;
            let unembed_out =
                self.resolve_linear_3d(unembed_out_cands, num_heads, v_head_dim, kv_lora_rank)?;
            Ok(MappedMlaKvB::Split {
                embed_q: Box::new(embed_q),
                unembed_out: Box::new(unembed_out),
            })
        } else {
            let out_features = num_heads * (qk_nope_head_dim + v_head_dim);
            let kv_b_proj = self.resolve_linear_2d(kv_b_cands, out_features, kv_lora_rank)?;
            Ok(MappedMlaKvB::Fused {
                kv_b_proj: Box::new(kv_b_proj),
                num_heads,
                qk_nope_head_dim,
                v_head_dim,
                kv_lora_rank,
            })
        }
    }

    fn resolve_compressed_indexer(
        &self,
        prefix: &str,
        alt_prefix: &str,
        cfg: &crate::config::Hy4TextConfig,
    ) -> Result<MappedCompressedIndexerWeights, WeightsError> {
        let idx_heads = cfg.indexer_num_heads();
        let idx_dim = cfg.indexer_head_dim();
        let ratio = cfg.indexer_compress_ratio();
        let hidden = cfg.hidden_size;
        let q_rank = cfg.q_lora_rank;

        let p0 = format!("{prefix}.self_attn.compressed_indexer");
        let p1 = format!("{alt_prefix}.self_attn.compressed_indexer");
        let p2 = format!("{prefix}.self_attn.indexer");
        let p3 = format!("{alt_prefix}.self_attn.indexer");
        let cands = |suffix: &str| {
            vec![
                format!("{p0}.{suffix}"),
                format!("{p1}.{suffix}"),
                format!("{p2}.{suffix}"),
                format!("{p3}.{suffix}"),
            ]
        };

        Ok(MappedCompressedIndexerWeights {
            query_projection: self.resolve_linear_2d(
                &cands("query_projection.weight"),
                idx_heads * idx_dim,
                q_rank,
            )?,
            head_weight_projection: self.resolve_linear_2d(
                &cands("head_weight_projection.weight"),
                idx_heads,
                hidden,
            )?,
            token_key_projection: self.resolve_linear_2d(
                &cands("token_key_projection.weight"),
                idx_dim,
                hidden,
            )?,
            token_key_norm: self.resolve_tensor_exact(
                &cands("token_key_norm.weight"),
                Some(&[idx_dim]),
                &[Dtype::Bf16, Dtype::F32],
            )?,
            key_gate_projection: self.resolve_linear_2d(
                &cands("key_gate_projection.weight"),
                idx_dim,
                idx_dim,
            )?,
            key_value_projection: self.resolve_linear_2d(
                &cands("key_value_projection.weight"),
                idx_dim,
                idx_dim,
            )?,
            key_norm: self.resolve_tensor_exact(
                &cands("key_norm.weight"),
                Some(&[idx_dim]),
                &[Dtype::Bf16, Dtype::F32],
            )?,
            intra_group_ape: self.resolve_tensor_exact(
                &cands("intra_group_ape"),
                Some(&[ratio, idx_dim]),
                &[Dtype::F32, Dtype::Bf16],
            )?,
        })
    }

    fn resolve_engram_layer(
        &self,
        declared_layer_id: usize,
        cfg: &crate::config::Hy4TextConfig,
    ) -> Result<MappedHy4EngramLayerWeights, WeightsError> {
        let hc_mult = cfg.hc_mult.max(1);
        let hidden = cfg.hidden_size;
        let orders = cfg.engram_num_orders();
        let n_embed = cfg.engram_n_embed_per_ngram.unwrap_or(768);
        let heads_per_ngram = cfg.engram_n_head_per_ngram.unwrap_or(8);
        let engram_in = orders * n_embed;
        let total_heads = orders * heads_per_ngram;
        let head_dim = engram_in / total_heads;

        // `Hy4-flash-MLX-Q4s` declares 1-indexed `engram_layer_ids: [2, 12, 22, 32]`
        // while storing safetensors under `layers.{1, 11, 21, 31}.engram_layer.*`.
        let mut candidate_indices = vec![declared_layer_id];
        if declared_layer_id > 0 {
            candidate_indices.push(declared_layer_id - 1);
        }
        let resolved_idx = candidate_indices
            .into_iter()
            .find(|&idx| {
                self.tensor_any(&[
                    &format!("language_model.model.layers.{idx}.engram_layer.value_proj.weight"),
                    &format!("model.layers.{idx}.engram_layer.value_proj.weight"),
                ])
                .is_some()
            })
            .ok_or_else(|| {
                WeightsError::MissingTensor(format!(
                    "language_model.model.layers.{declared_layer_id}.engram_layer.value_proj.weight"
                ))
            })?;

        let p0 = format!("language_model.model.layers.{resolved_idx}.engram_layer");
        let p1 = format!("model.layers.{resolved_idx}.engram_layer");

        let mut key_projs = Vec::with_capacity(hc_mult);
        let mut norm_key = Vec::with_capacity(hc_mult);
        let mut norm_query = Vec::with_capacity(hc_mult);
        let mut unified_per_hc_scales = Vec::with_capacity(hc_mult);
        for h in 0..hc_mult {
            key_projs.push(self.resolve_linear_2d_with_bias(
                &[format!("{p0}.key_projs.{h}"), format!("{p1}.key_projs.{h}")],
                hidden,
                engram_in,
                false,
            )?);
            norm_key.push(self.resolve_tensor_exact(
                &[
                    format!("{p0}.norm_key.{h}.weight"),
                    format!("{p1}.norm_key.{h}.weight"),
                ],
                Some(&[hidden]),
                &[Dtype::Bf16, Dtype::F32],
            )?);
            norm_query.push(self.resolve_tensor_exact(
                &[
                    format!("{p0}.norm_query.{h}.weight"),
                    format!("{p1}.norm_query.{h}.weight"),
                ],
                Some(&[hidden]),
                &[Dtype::Bf16, Dtype::F32],
            )?);
            unified_per_hc_scales.push(self.resolve_tensor_exact(
                &[
                    format!("{p0}.unified_per_hc_scales.{h}"),
                    format!("{p1}.unified_per_hc_scales.{h}"),
                ],
                Some(&[hidden]),
                &[Dtype::Bf16, Dtype::F32],
            )?);
        }

        let value_proj = self.resolve_linear_2d_with_bias(
            &[format!("{p0}.value_proj"), format!("{p1}.value_proj")],
            hidden,
            engram_in,
            false,
        )?;

        let mut lookup_per_head_norms = Vec::with_capacity(total_heads);
        for head in 0..total_heads {
            lookup_per_head_norms.push(self.resolve_tensor_exact(
                &[
                    format!("{p0}.lookup_per_head_norms.{head}.weight"),
                    format!("{p1}.lookup_per_head_norms.{head}.weight"),
                ],
                Some(&[head_dim]),
                &[Dtype::Bf16, Dtype::F32],
            )?);
        }

        let unified_pre_gamma = self.resolve_tensor_exact(
            &[
                format!("{p0}.unified_pre_gamma"),
                format!("{p1}.unified_pre_gamma"),
            ],
            Some(&[hidden]),
            &[Dtype::Bf16, Dtype::F32],
        )?;

        Ok(MappedHy4EngramLayerWeights {
            layer_idx: resolved_idx,
            key_projs,
            value_proj,
            lookup_per_head_norms,
            norm_key,
            norm_query,
            unified_per_hc_scales,
            unified_pre_gamma,
        })
    }

    /// Resolve and strictly validate all tensors in `Hy4-flash` against `config`.
    pub fn map_architecture(&self, config: &Hy4Config) -> Result<MappedHy4Weights, WeightsError> {
        let tc = &config.text;
        let embed_tokens = self.resolve_linear_2d(
            &[
                "language_model.model.embed_tokens.weight".to_string(),
                "model.embed_tokens.weight".to_string(),
            ],
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let norm = self.resolve_tensor_exact(
            &[
                "language_model.model.norm.weight".to_string(),
                "model.norm.weight".to_string(),
            ],
            Some(&[tc.hidden_size]),
            &[Dtype::Bf16, Dtype::F32],
        )?;
        let lm_head = if config.tie_word_embeddings {
            if self
                .tensor_any(&["language_model.lm_head.weight", "lm_head.weight"])
                .is_some()
            {
                self.resolve_linear_2d(
                    &[
                        "language_model.lm_head.weight".to_string(),
                        "lm_head.weight".to_string(),
                    ],
                    tc.vocab_size,
                    tc.hidden_size,
                )?
            } else {
                embed_tokens.clone()
            }
        } else {
            self.resolve_linear_2d(
                &[
                    "language_model.lm_head.weight".to_string(),
                    "lm_head.weight".to_string(),
                ],
                tc.vocab_size,
                tc.hidden_size,
            )?
        };

        let hc_head = if tc.enable_ihc {
            Some(MappedIhcHead {
                hc_head_base: self.resolve_tensor_exact(
                    &[
                        "language_model.model.hc_head.hc_head_base".to_string(),
                        "model.hc_head.hc_head_base".to_string(),
                    ],
                    Some(&[tc.hc_mult]),
                    &[Dtype::F32],
                )?,
                hc_head_fn: self.resolve_tensor_exact(
                    &[
                        "language_model.model.hc_head.hc_head_fn".to_string(),
                        "model.hc_head.hc_head_fn".to_string(),
                    ],
                    Some(&[tc.hc_mult, tc.hc_mult * tc.hidden_size]),
                    &[Dtype::F32],
                )?,
                hc_head_scale: self.resolve_tensor_exact(
                    &[
                        "language_model.model.hc_head.hc_head_scale".to_string(),
                        "model.hc_head.hc_head_scale".to_string(),
                    ],
                    Some(&[1]),
                    &[Dtype::F32],
                )?,
            })
        } else {
            None
        };

        let engram_lookup_table = if !tc.engram_layer_ids.is_empty() {
            let meta = self.resolve_tensor_exact(
                &[
                    "language_model.model.engram_lookup_table".to_string(),
                    "model.engram_lookup_table".to_string(),
                ],
                None,
                &[Dtype::I32],
            )?;
            if meta.shape.len() != 1 || meta.shape[0] == 0 || meta.shape[0] > tc.vocab_size {
                return Err(WeightsError::ShapeDisagreement {
                    key: meta.name.clone(),
                    reason: format!(
                        "engram_lookup_table must be rank-1 with length in 1..={}, got {:?}",
                        tc.vocab_size, meta.shape
                    ),
                });
            }
            Some(meta)
        } else {
            None
        };

        let mut engram_by_resolved_layer = BTreeMap::new();
        for &declared_id in &tc.engram_layer_ids {
            let mapped = self.resolve_engram_layer(declared_id, tc)?;
            engram_by_resolved_layer.insert(mapped.layer_idx, mapped);
        }

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let p0 = format!("language_model.model.layers.{l}");
            let p1 = format!("model.layers.{l}");

            let input_layernorm = self.resolve_tensor_exact(
                &[
                    format!("{p0}.input_layernorm.weight"),
                    format!("{p1}.input_layernorm.weight"),
                ],
                Some(&[tc.hidden_size]),
                &[Dtype::Bf16, Dtype::F32],
            )?;
            let post_attention_layernorm = self.resolve_tensor_exact(
                &[
                    format!("{p0}.post_attention_layernorm.weight"),
                    format!("{p1}.post_attention_layernorm.weight"),
                ],
                Some(&[tc.hidden_size]),
                &[Dtype::Bf16, Dtype::F32],
            )?;

            let (hc_attn_layer, hc_mlp_layer) = if tc.enable_ihc {
                (
                    Some(self.resolve_ihc_layer(
                        &p0,
                        &p1,
                        "hc_attn_layer",
                        tc.hc_mult,
                        tc.hidden_size,
                    )?),
                    Some(self.resolve_ihc_layer(
                        &p0,
                        &p1,
                        "hc_mlp_layer",
                        tc.hc_mult,
                        tc.hidden_size,
                    )?),
                )
            } else {
                (None, None)
            };

            let heads = tc.layer_num_heads(l);
            let q_out = heads * (tc.qk_nope_head_dim + tc.qk_rope_head_dim);
            let v_total = heads * tc.v_head_dim;

            let is_dsa = matches!(tc.layer_attention_kind(l), Some(Hy4LayerAttentionKind::Dsa));
            let compressed_indexer = if is_dsa && tc.use_dsa && tc.use_compressed_indexer {
                Some(self.resolve_compressed_indexer(&p0, &p1, tc)?)
            } else {
                None
            };

            let self_attn = MappedHy4AttentionWeights {
                q_a_proj: self.resolve_linear_2d(
                    &[
                        format!("{p0}.self_attn.q_a_proj.weight"),
                        format!("{p1}.self_attn.q_a_proj.weight"),
                    ],
                    tc.q_lora_rank,
                    tc.hidden_size,
                )?,
                q_a_layernorm: self.resolve_tensor_exact(
                    &[
                        format!("{p0}.self_attn.q_a_layernorm.weight"),
                        format!("{p1}.self_attn.q_a_layernorm.weight"),
                    ],
                    Some(&[tc.q_lora_rank]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                q_b_proj: self.resolve_linear_2d(
                    &[
                        format!("{p0}.self_attn.q_b_proj.weight"),
                        format!("{p1}.self_attn.q_b_proj.weight"),
                    ],
                    q_out,
                    tc.q_lora_rank,
                )?,
                kv_a_proj_with_mqa: self.resolve_linear_2d(
                    &[
                        format!("{p0}.self_attn.kv_a_proj_with_mqa.weight"),
                        format!("{p1}.self_attn.kv_a_proj_with_mqa.weight"),
                    ],
                    tc.kv_lora_rank + tc.qk_rope_head_dim,
                    tc.hidden_size,
                )?,
                kv_a_layernorm: self.resolve_tensor_exact(
                    &[
                        format!("{p0}.self_attn.kv_a_layernorm.weight"),
                        format!("{p1}.self_attn.kv_a_layernorm.weight"),
                    ],
                    Some(&[tc.kv_lora_rank]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                kv_b: self.resolve_mla_kv_b(
                    &[
                        format!("{p0}.self_attn.embed_q.weight"),
                        format!("{p1}.self_attn.embed_q.weight"),
                    ],
                    &[
                        format!("{p0}.self_attn.unembed_out.weight"),
                        format!("{p1}.self_attn.unembed_out.weight"),
                    ],
                    &[
                        format!("{p0}.self_attn.kv_b_proj.weight"),
                        format!("{p1}.self_attn.kv_b_proj.weight"),
                    ],
                    heads,
                    tc.qk_nope_head_dim,
                    tc.v_head_dim,
                    tc.kv_lora_rank,
                )?,
                linear_gate: if tc.gated_mla {
                    Some(self.resolve_linear_2d(
                        &[
                            format!("{p0}.self_attn.linear_gate.weight"),
                            format!("{p1}.self_attn.linear_gate.weight"),
                            format!("{p0}.self_attn.gate_proj.weight"),
                            format!("{p1}.self_attn.gate_proj.weight"),
                        ],
                        v_total,
                        tc.hidden_size,
                    )?)
                } else {
                    None
                },
                o_proj: self.resolve_linear_2d(
                    &[
                        format!("{p0}.self_attn.o_proj.weight"),
                        format!("{p1}.self_attn.o_proj.weight"),
                    ],
                    tc.hidden_size,
                    v_total,
                )?,
                post_proj_norm: if tc.sandwich_norm {
                    Some(self.resolve_tensor_exact(
                        &[
                            format!("{p0}.self_attn.post_proj_norm.weight"),
                            format!("{p1}.self_attn.post_proj_norm.weight"),
                        ],
                        Some(&[tc.hidden_size]),
                        &[Dtype::Bf16, Dtype::F32],
                    )?)
                } else {
                    self.resolve_optional_tensor(
                        &[
                            format!("{p0}.self_attn.post_proj_norm.weight"),
                            format!("{p1}.self_attn.post_proj_norm.weight"),
                        ],
                        Some(&[tc.hidden_size]),
                        &[Dtype::Bf16, Dtype::F32],
                    )?
                },
                learnable_sink_param: if tc.learnable_sink {
                    Some(self.resolve_tensor_exact(
                        &[
                            format!("{p0}.self_attn.learnable_sink_param"),
                            format!("{p1}.self_attn.learnable_sink_param"),
                            format!("{p0}.self_attn.sinks"),
                            format!("{p1}.self_attn.sinks"),
                        ],
                        Some(&[heads]),
                        &[Dtype::F32, Dtype::Bf16],
                    )?)
                } else {
                    None
                },
                compressed_indexer,
            };

            let mlp = match tc.layer_mlp_kind(l) {
                Some(Hy4MlpKind::Dense) => {
                    MappedHy4MlpWeights::Dense(Box::new(MappedDenseMlpWeights {
                        gate_proj: self.resolve_linear_2d(
                            &[
                                format!("{p0}.mlp.gate_proj.weight"),
                                format!("{p1}.mlp.gate_proj.weight"),
                            ],
                            tc.intermediate_size,
                            tc.hidden_size,
                        )?,
                        up_proj: self.resolve_linear_2d(
                            &[
                                format!("{p0}.mlp.up_proj.weight"),
                                format!("{p1}.mlp.up_proj.weight"),
                            ],
                            tc.intermediate_size,
                            tc.hidden_size,
                        )?,
                        down_proj: self.resolve_linear_2d(
                            &[
                                format!("{p0}.mlp.down_proj.weight"),
                                format!("{p1}.mlp.down_proj.weight"),
                            ],
                            tc.hidden_size,
                            tc.intermediate_size,
                        )?,
                        post_norm: self.resolve_optional_tensor(
                            &[
                                format!("{p0}.mlp.post_fc2_norm.weight"),
                                format!("{p1}.mlp.post_fc2_norm.weight"),
                            ],
                            Some(&[tc.hidden_size]),
                            &[Dtype::Bf16, Dtype::F32],
                        )?,
                    }))
                }
                Some(Hy4MlpKind::Sparse) => {
                    let latent_dim = tc.latent_expert_dim();
                    let (switch_gate_up_proj, switch_down_proj) = self.resolve_layer_experts_3d(
                        l,
                        tc.n_routed_experts,
                        tc.moe_intermediate_size,
                        latent_dim,
                    )?;
                    let shared_experts = if tc.n_shared_experts > 0 {
                        let shared_inter = tc.moe_intermediate_size * tc.n_shared_experts;
                        Some(MappedDenseMlpWeights {
                            gate_proj: self.resolve_linear_2d(
                                &[
                                    format!("{p0}.mlp.shared_experts.gate_proj.weight"),
                                    format!("{p1}.mlp.shared_experts.gate_proj.weight"),
                                ],
                                shared_inter,
                                tc.hidden_size,
                            )?,
                            up_proj: self.resolve_linear_2d(
                                &[
                                    format!("{p0}.mlp.shared_experts.up_proj.weight"),
                                    format!("{p1}.mlp.shared_experts.up_proj.weight"),
                                ],
                                shared_inter,
                                tc.hidden_size,
                            )?,
                            down_proj: self.resolve_linear_2d(
                                &[
                                    format!("{p0}.mlp.shared_experts.down_proj.weight"),
                                    format!("{p1}.mlp.shared_experts.down_proj.weight"),
                                ],
                                tc.hidden_size,
                                shared_inter,
                            )?,
                            post_norm: None,
                        })
                    } else {
                        None
                    };
                    MappedHy4MlpWeights::LatentMoe(Box::new(MappedLatentMoeWeights {
                        gate_weight: self.resolve_tensor_exact(
                            &[
                                format!("{p0}.mlp.gate.weight"),
                                format!("{p1}.mlp.gate.weight"),
                            ],
                            Some(&[tc.n_routed_experts, tc.hidden_size]),
                            &[Dtype::Bf16, Dtype::F32],
                        )?,
                        gate_bias: if tc.moe_router_enable_expert_bias {
                            Some(self.resolve_tensor_exact(
                                &[
                                    format!("{p0}.mlp.gate.e_score_correction_bias"),
                                    format!("{p1}.mlp.gate.e_score_correction_bias"),
                                ],
                                Some(&[tc.n_routed_experts]),
                                &[Dtype::F32, Dtype::Bf16],
                            )?)
                        } else {
                            None
                        },
                        routed_expert_down_proj: self.resolve_linear_2d(
                            &[
                                format!("{p0}.mlp.routed_expert_down_proj.weight"),
                                format!("{p1}.mlp.routed_expert_down_proj.weight"),
                            ],
                            latent_dim,
                            tc.hidden_size,
                        )?,
                        routed_expert_up_proj: self.resolve_linear_2d(
                            &[
                                format!("{p0}.mlp.routed_expert_up_proj.weight"),
                                format!("{p1}.mlp.routed_expert_up_proj.weight"),
                            ],
                            tc.hidden_size,
                            latent_dim,
                        )?,
                        switch_gate_up_proj,
                        switch_down_proj,
                        shared_experts,
                        combine_output_norm: if tc.sandwich_norm {
                            Some(self.resolve_tensor_exact(
                                &[
                                    format!("{p0}.mlp.combine_output_norm.weight"),
                                    format!("{p1}.mlp.combine_output_norm.weight"),
                                ],
                                Some(&[tc.hidden_size]),
                                &[Dtype::Bf16, Dtype::F32],
                            )?)
                        } else {
                            self.resolve_optional_tensor(
                                &[
                                    format!("{p0}.mlp.combine_output_norm.weight"),
                                    format!("{p1}.mlp.combine_output_norm.weight"),
                                ],
                                Some(&[tc.hidden_size]),
                                &[Dtype::Bf16, Dtype::F32],
                            )?
                        },
                    }))
                }
                None => unreachable!("validated by Hy4Config"),
            };

            layers.push(MappedHy4LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                hc_attn_layer,
                hc_mlp_layer,
                self_attn,
                mlp,
                engram: engram_by_resolved_layer.remove(&l),
            });
        }

        let vision = if let Some(vc) = &config.vision {
            Some(self.map_vision(vc)?)
        } else {
            None
        };

        Ok(MappedHy4Weights {
            embed_tokens,
            norm,
            lm_head,
            hc_head,
            engram_lookup_table,
            layers,
            vision,
        })
    }

    /// Resolve and validate `vision_tower.*` weights against [`crate::config::Hy4VisionConfig`].
    pub fn map_vision(
        &self,
        vc: &crate::config::Hy4VisionConfig,
    ) -> Result<MappedHy4VisionWeights, WeightsError> {
        let h = vc.hidden_size;
        let inter = vc.intermediate_size;
        let merge = vc.spatial_merge_size;
        let merged_h = vc.merged_hidden_size();

        let patch_embedding_weight = self.resolve_tensor_exact(
            &["vision_tower.embeddings.patch_embedding.weight".to_string()],
            None,
            &[Dtype::Bf16, Dtype::F32],
        )?;
        let valid_patch_shape = patch_embedding_weight.shape
            == [h, vc.patch_size, vc.patch_size, vc.num_channels]
            || patch_embedding_weight.shape == [h, vc.num_channels, vc.patch_size, vc.patch_size];
        if !valid_patch_shape {
            return Err(WeightsError::ShapeDisagreement {
                key: patch_embedding_weight.name.clone(),
                reason: format!(
                    "unexpected patch_embedding shape {:?}",
                    patch_embedding_weight.shape
                ),
            });
        }
        let patch_embedding_bias = if vc.add_patchemb_bias {
            Some(self.resolve_tensor_exact(
                &["vision_tower.embeddings.patch_embedding.bias".to_string()],
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?)
        } else {
            self.resolve_optional_tensor(
                &["vision_tower.embeddings.patch_embedding.bias".to_string()],
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?
        };

        let pos_w = self
            .tensor("vision_tower.embeddings.position_embedding.weight")
            .cloned()
            .ok_or_else(|| {
                WeightsError::MissingTensor(
                    "vision_tower.embeddings.position_embedding.weight".to_string(),
                )
            })?;
        if pos_w.shape.len() != 2 || pos_w.shape[0] == 0 {
            return Err(WeightsError::ShapeDisagreement {
                key: pos_w.name.clone(),
                reason: format!(
                    "expected rank-2 non-empty position_embedding, got {:?}",
                    pos_w.shape
                ),
            });
        }
        let position_embedding = self.resolve_linear_2d(
            &["vision_tower.embeddings.position_embedding.weight".to_string()],
            pos_w.shape[0],
            h,
        )?;

        let mut layers = Vec::with_capacity(vc.num_hidden_layers);
        for i in 0..vc.num_hidden_layers {
            let p = format!("vision_tower.layers.{i}");
            layers.push(MappedHy4VisionLayerWeights {
                input_layernorm_weight: self.resolve_tensor_exact(
                    &[format!("{p}.input_layernorm.weight")],
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                input_layernorm_bias: self.resolve_tensor_exact(
                    &[format!("{p}.input_layernorm.bias")],
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                post_attention_layernorm_weight: self.resolve_tensor_exact(
                    &[format!("{p}.post_attention_layernorm.weight")],
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                post_attention_layernorm_bias: self.resolve_tensor_exact(
                    &[format!("{p}.post_attention_layernorm.bias")],
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                q_proj: self.resolve_linear_2d_with_bias(
                    &[format!("{p}.self_attn.q_proj")],
                    h,
                    h,
                    true,
                )?,
                k_proj: self.resolve_linear_2d_with_bias(
                    &[format!("{p}.self_attn.k_proj")],
                    h,
                    h,
                    true,
                )?,
                v_proj: self.resolve_linear_2d_with_bias(
                    &[format!("{p}.self_attn.v_proj")],
                    h,
                    h,
                    true,
                )?,
                o_proj: self.resolve_linear_2d_with_bias(
                    &[format!("{p}.self_attn.o_proj")],
                    h,
                    h,
                    true,
                )?,
                dense_h_to_4h: self.resolve_linear_2d_with_bias(
                    &[format!("{p}.mlp.dense_h_to_4h")],
                    inter,
                    h,
                    true,
                )?,
                dense_4h_to_h: self.resolve_linear_2d_with_bias(
                    &[format!("{p}.mlp.dense_4h_to_h")],
                    h,
                    inter,
                    true,
                )?,
            });
        }

        let perceive_norm = if vc.perceive_pre_norm {
            Some(self.resolve_tensor_exact(
                &["vision_tower.perceive.norm.weight".to_string()],
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?)
        } else {
            self.resolve_optional_tensor(
                &["vision_tower.perceive.norm.weight".to_string()],
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?
        };

        let proj_0_weight = self.resolve_tensor_exact(
            &["vision_tower.perceive.proj.layers.0.weight".to_string()],
            None,
            &[Dtype::Bf16, Dtype::F32],
        )?;
        if proj_0_weight.shape != [merged_h, merge, merge, h]
            && proj_0_weight.shape != [merged_h, h, merge, merge]
        {
            return Err(WeightsError::ShapeDisagreement {
                key: proj_0_weight.name.clone(),
                reason: format!(
                    "unexpected perceive.proj.layers.0 shape {:?}",
                    proj_0_weight.shape
                ),
            });
        }
        let proj_0_bias = self.resolve_optional_tensor(
            &["vision_tower.perceive.proj.layers.0.bias".to_string()],
            Some(&[merged_h]),
            &[Dtype::Bf16, Dtype::F32],
        )?;
        let proj_2_weight = self.resolve_tensor_exact(
            &["vision_tower.perceive.proj.layers.2.weight".to_string()],
            None,
            &[Dtype::Bf16, Dtype::F32],
        )?;
        if proj_2_weight.shape != [vc.out_hidden_size, 1, 1, merged_h]
            && proj_2_weight.shape != [vc.out_hidden_size, merged_h, 1, 1]
        {
            return Err(WeightsError::ShapeDisagreement {
                key: proj_2_weight.name.clone(),
                reason: format!(
                    "unexpected perceive.proj.layers.2 shape {:?}",
                    proj_2_weight.shape
                ),
            });
        }
        let proj_2_bias = self.resolve_optional_tensor(
            &["vision_tower.perceive.proj.layers.2.bias".to_string()],
            Some(&[vc.out_hidden_size]),
            &[Dtype::Bf16, Dtype::F32],
        )?;
        let image_newline = self.resolve_tensor_exact(
            &["vision_tower.perceive.image_newline".to_string()],
            Some(&[vc.out_hidden_size]),
            &[Dtype::Bf16, Dtype::F32],
        )?;

        Ok(MappedHy4VisionWeights {
            patch_embedding_weight,
            patch_embedding_bias,
            position_embedding,
            layers,
            perceive: MappedHy4PerceiveWeights {
                norm: perceive_norm,
                proj_0_weight,
                proj_0_bias,
                proj_2_weight,
                proj_2_bias,
                image_newline,
            },
        })
    }
}

/// Validated tensor handles for `Hy4-flash`.
#[derive(Debug, Clone)]
pub struct MappedHy4Weights {
    pub embed_tokens: Linear2d,
    pub norm: TensorMeta,
    pub lm_head: Linear2d,
    pub hc_head: Option<MappedIhcHead>,
    pub engram_lookup_table: Option<TensorMeta>,
    pub layers: Vec<MappedHy4LayerWeights>,
    pub vision: Option<MappedHy4VisionWeights>,
}

#[derive(Debug, Clone)]
pub struct MappedIhcHead {
    pub hc_head_base: TensorMeta,
    pub hc_head_fn: TensorMeta,
    pub hc_head_scale: TensorMeta,
}

#[derive(Debug, Clone)]
pub struct MappedIhcLayer {
    pub hc_base: TensorMeta,
    pub hc_fn: TensorMeta,
    pub hc_scale: TensorMeta,
}

#[derive(Debug, Clone)]
pub struct MappedCompressedIndexerWeights {
    pub query_projection: Linear2d,
    pub head_weight_projection: Linear2d,
    pub token_key_projection: Linear2d,
    pub token_key_norm: TensorMeta,
    pub key_gate_projection: Linear2d,
    pub key_value_projection: Linear2d,
    pub key_norm: TensorMeta,
    pub intra_group_ape: TensorMeta,
}

/// Whether a safetensors key belongs to an inline NVMe Engram embedding table
/// (`model.layers.{L}.engram_layer.multi_head_embedding.embedding.*`).
pub fn is_engram_embedding_tensor(name: &str) -> bool {
    name.contains(".engram_layer.multi_head_embedding.embedding.")
}

/// Whether a safetensors key belongs to inline `DFly2` speculative drafter
/// weights (`model.dfly_layers.*` or `dfly_layers.*`).
pub fn is_dfly_tensor(name: &str) -> bool {
    name.starts_with("model.dfly_layers.") || name.starts_with("dfly_layers.")
}

/// Resolved inline Engram embedding table stored inside a checkpoint shard
/// indexed by `model.safetensors.index.json`.
#[derive(Debug, Clone)]
pub enum InlineEngramEmbedding {
    /// Unquantized BF16 table (`[num_rows, dim]`).
    Bf16 {
        layer: usize,
        path: PathBuf,
        weight: TensorMeta,
    },
    /// Affine quantized table (`U32` packed `[num_rows, packed_cols]` +
    /// `BF16`/`F16`/`F32` `scales` & `biases` `[num_rows, num_groups]`).
    QuantizedAffine {
        layer: usize,
        path: PathBuf,
        weight: TensorMeta,
        scales: TensorMeta,
        biases: TensorMeta,
        bits: u32,
        group_size: usize,
        dim: usize,
    },
}

/// MLA `kv_b` projection in either pre-split absorbed 3D layout (`embed_q` +
/// `unembed_out`) or fused 2D `kv_b_proj` layout (`[heads*(qk_nope+v_dim), kv_lora_rank]`).
#[derive(Debug, Clone)]
pub enum MappedMlaKvB {
    Split {
        embed_q: Box<ExpertLinear3d>,
        unembed_out: Box<ExpertLinear3d>,
    },
    Fused {
        kv_b_proj: Box<Linear2d>,
        num_heads: usize,
        qk_nope_head_dim: usize,
        v_head_dim: usize,
        kv_lora_rank: usize,
    },
}

#[derive(Debug, Clone)]
pub struct MappedHy4AttentionWeights {
    pub q_a_proj: Linear2d,
    pub q_a_layernorm: TensorMeta,
    pub q_b_proj: Linear2d,
    pub kv_a_proj_with_mqa: Linear2d,
    pub kv_a_layernorm: TensorMeta,
    pub kv_b: MappedMlaKvB,
    pub linear_gate: Option<Linear2d>,
    pub o_proj: Linear2d,
    pub post_proj_norm: Option<TensorMeta>,
    pub learnable_sink_param: Option<TensorMeta>,
    pub compressed_indexer: Option<MappedCompressedIndexerWeights>,
}

#[derive(Debug, Clone)]
pub struct MappedDenseMlpWeights {
    pub gate_proj: Linear2d,
    pub up_proj: Linear2d,
    pub down_proj: Linear2d,
    pub post_norm: Option<TensorMeta>,
}

#[derive(Debug, Clone)]
pub struct MappedLatentMoeWeights {
    pub gate_weight: TensorMeta,
    pub gate_bias: Option<TensorMeta>,
    pub routed_expert_down_proj: Linear2d,
    pub routed_expert_up_proj: Linear2d,
    pub switch_gate_up_proj: ExpertLinear3d,
    pub switch_down_proj: ExpertLinear3d,
    pub shared_experts: Option<MappedDenseMlpWeights>,
    pub combine_output_norm: Option<TensorMeta>,
}

#[derive(Debug, Clone)]
pub enum MappedHy4MlpWeights {
    Dense(Box<MappedDenseMlpWeights>),
    LatentMoe(Box<MappedLatentMoeWeights>),
}

#[derive(Debug, Clone)]
pub struct MappedHy4EngramLayerWeights {
    pub layer_idx: usize,
    pub key_projs: Vec<Linear2dWithBias>,
    pub value_proj: Linear2dWithBias,
    pub lookup_per_head_norms: Vec<TensorMeta>,
    pub norm_key: Vec<TensorMeta>,
    pub norm_query: Vec<TensorMeta>,
    pub unified_per_hc_scales: Vec<TensorMeta>,
    pub unified_pre_gamma: TensorMeta,
}

#[derive(Debug, Clone)]
pub struct MappedHy4LayerWeights {
    pub input_layernorm: TensorMeta,
    pub post_attention_layernorm: TensorMeta,
    pub hc_attn_layer: Option<MappedIhcLayer>,
    pub hc_mlp_layer: Option<MappedIhcLayer>,
    pub self_attn: MappedHy4AttentionWeights,
    pub mlp: MappedHy4MlpWeights,
    pub engram: Option<MappedHy4EngramLayerWeights>,
}

#[derive(Debug, Clone)]
pub struct MappedHy4VisionLayerWeights {
    pub input_layernorm_weight: TensorMeta,
    pub input_layernorm_bias: TensorMeta,
    pub post_attention_layernorm_weight: TensorMeta,
    pub post_attention_layernorm_bias: TensorMeta,
    pub q_proj: Linear2dWithBias,
    pub k_proj: Linear2dWithBias,
    pub v_proj: Linear2dWithBias,
    pub o_proj: Linear2dWithBias,
    pub dense_h_to_4h: Linear2dWithBias,
    pub dense_4h_to_h: Linear2dWithBias,
}

#[derive(Debug, Clone)]
pub struct MappedHy4PerceiveWeights {
    pub norm: Option<TensorMeta>,
    pub proj_0_weight: TensorMeta,
    pub proj_0_bias: Option<TensorMeta>,
    pub proj_2_weight: TensorMeta,
    pub proj_2_bias: Option<TensorMeta>,
    pub image_newline: TensorMeta,
}

#[derive(Debug, Clone)]
pub struct MappedHy4VisionWeights {
    pub patch_embedding_weight: TensorMeta,
    pub patch_embedding_bias: Option<TensorMeta>,
    pub position_embedding: Linear2d,
    pub layers: Vec<MappedHy4VisionLayerWeights>,
    pub perceive: MappedHy4PerceiveWeights,
}

/// Loader and validated tensor handles for bundled `DFly2` (`dfly/model.safetensors`).
#[derive(Debug, Clone)]
pub struct Dfly2Weights {
    inner: Hy4Weights,
}

impl Dfly2Weights {
    /// Open `dfly/` directory containing `model.safetensors`.
    pub fn open(dfly_dir: &Path) -> Result<Self, WeightsError> {
        let inner = Hy4Weights::open(dfly_dir)?;
        Ok(Self { inner })
    }

    /// Open inline `model.dfly_layers.*` weights from `model.safetensors.index.json`
    /// (opening only the shard(s) containing DFly2 tensors) or standalone root
    /// `<model_dir>/dfly.safetensors`. Returns `Ok(None)` when neither exists.
    pub fn open_inline_or_root(model_dir: &Path) -> Result<Option<Self>, WeightsError> {
        let root_dfly = model_dir.join("dfly.safetensors");
        if root_dfly.is_file() {
            let inner = Hy4Weights::open_single_file(&root_dfly)?;
            return Ok(Some(Self { inner }));
        }
        match Hy4Weights::open_filtered(model_dir, is_dfly_tensor)? {
            Some(inner) => Ok(Some(Self { inner })),
            None => Ok(None),
        }
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.inner.raw_tensor_bytes()
    }

    pub fn inner(&self) -> &Hy4Weights {
        &self.inner
    }

    /// Map and validate `dfly/model.safetensors`, root `dfly.safetensors`, or
    /// inline `model.dfly_layers.*` tensors against [`Dfly2Config`].
    pub fn map_architecture(
        &self,
        config: &Dfly2Config,
    ) -> Result<MappedDfly2Weights, WeightsError> {
        let h = config.hidden_size;
        let heads = config.num_attention_heads;
        let q_out = heads * (config.qk_nope_head_dim + config.qk_rope_head_dim);
        let v_total = heads * config.v_head_dim;

        let root_cands = |suffix: &str| {
            vec![
                suffix.to_string(),
                format!("model.dfly_layers.{suffix}"),
                format!("dfly_layers.{suffix}"),
            ]
        };

        let mtp_fusion = MappedDfly2MtpFusion {
            eh_proj: self.inner.resolve_linear_2d(
                &root_cands("mtp_fusion.eh_proj.weight"),
                h,
                2 * h,
            )?,
            enorm: self.inner.resolve_tensor_exact(
                &root_cands("mtp_fusion.enorm.weight"),
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?,
            hnorm: self.inner.resolve_tensor_exact(
                &root_cands("mtp_fusion.hnorm.weight"),
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?,
            gate: self.inner.resolve_tensor_exact(
                &root_cands("mtp_fusion.gate"),
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?,
        };

        let hidden_correction = if config.enable_hidden_correction {
            Some(MappedDfly2HiddenCorrection {
                embed_norm: self.inner.resolve_tensor_exact(
                    &root_cands("hidden_correction.embed_norm.weight"),
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                hidden_norm: self.inner.resolve_tensor_exact(
                    &root_cands("hidden_correction.hidden_norm.weight"),
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                gate_proj: self.inner.resolve_linear_2d(
                    &root_cands("hidden_correction.gate_proj.weight"),
                    h,
                    2 * h,
                )?,
                up_proj: self.inner.resolve_linear_2d(
                    &root_cands("hidden_correction.up_proj.weight"),
                    h,
                    2 * h,
                )?,
                down_proj: self.inner.resolve_linear_2d(
                    &root_cands("hidden_correction.down_proj.weight"),
                    h,
                    h,
                )?,
            })
        } else {
            None
        };

        let final_norm = self.inner.resolve_tensor_exact(
            &root_cands("final_norm.weight"),
            Some(&[h]),
            &[Dtype::Bf16, Dtype::F32],
        )?;

        let conf_cands = [
            "confidence_head.weight".to_string(),
            "confidence_head.proj.weight".to_string(),
            "model.dfly_layers.confidence_head.weight".to_string(),
            "model.dfly_layers.confidence_head.proj.weight".to_string(),
            "dfly_layers.confidence_head.weight".to_string(),
            "dfly_layers.confidence_head.proj.weight".to_string(),
        ];
        let conf_refs: Vec<&str> = conf_cands.iter().map(String::as_str).collect();
        let confidence_head = if self.inner.tensor_any(&conf_refs).is_some() {
            Some(self.inner.resolve_linear_2d(&conf_cands, 1, h)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lc = |suffix: &str| {
                vec![
                    format!("layers.{i}.{suffix}"),
                    format!("model.dfly_layers.{i}.{suffix}"),
                    format!("dfly_layers.{i}.{suffix}"),
                ]
            };
            let input_layernorm = self.inner.resolve_tensor_exact(
                &lc("input_layernorm.weight"),
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?;
            let post_attention_layernorm = self.inner.resolve_tensor_exact(
                &lc("post_attention_layernorm.weight"),
                Some(&[h]),
                &[Dtype::Bf16, Dtype::F32],
            )?;
            let mut gate_cands = lc("self_attn.linear_gate.weight");
            gate_cands.extend(lc("self_attn.gate_proj.weight"));
            let mut sink_cands = lc("self_attn.learnable_sink_param");
            sink_cands.extend(lc("self_attn.sinks"));
            let self_attn = MappedHy4AttentionWeights {
                q_a_proj: self.inner.resolve_linear_2d(
                    &lc("self_attn.q_a_proj.weight"),
                    config.q_lora_rank,
                    h,
                )?,
                q_a_layernorm: self.inner.resolve_tensor_exact(
                    &lc("self_attn.q_a_layernorm.weight"),
                    Some(&[config.q_lora_rank]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                q_b_proj: self.inner.resolve_linear_2d(
                    &lc("self_attn.q_b_proj.weight"),
                    q_out,
                    config.q_lora_rank,
                )?,
                kv_a_proj_with_mqa: self.inner.resolve_linear_2d(
                    &lc("self_attn.kv_a_proj_with_mqa.weight"),
                    config.kv_lora_rank + config.qk_rope_head_dim,
                    h,
                )?,
                kv_a_layernorm: self.inner.resolve_tensor_exact(
                    &lc("self_attn.kv_a_layernorm.weight"),
                    Some(&[config.kv_lora_rank]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                kv_b: self.inner.resolve_mla_kv_b(
                    &lc("self_attn.embed_q.weight"),
                    &lc("self_attn.unembed_out.weight"),
                    &lc("self_attn.kv_b_proj.weight"),
                    heads,
                    config.qk_nope_head_dim,
                    config.v_head_dim,
                    config.kv_lora_rank,
                )?,
                linear_gate: Some(self.inner.resolve_linear_2d(&gate_cands, v_total, h)?),
                o_proj: self
                    .inner
                    .resolve_linear_2d(&lc("self_attn.o_proj.weight"), h, v_total)?,
                post_proj_norm: self.inner.resolve_optional_tensor(
                    &lc("self_attn.post_proj_norm.weight"),
                    Some(&[h]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                learnable_sink_param: self.inner.resolve_optional_tensor(
                    &sink_cands,
                    Some(&[heads]),
                    &[Dtype::Bf16, Dtype::F32],
                )?,
                compressed_indexer: None,
            };
            let mlp = MappedDenseMlpWeights {
                gate_proj: self.inner.resolve_linear_2d(
                    &lc("mlp.gate_proj.weight"),
                    config.intermediate_size,
                    h,
                )?,
                up_proj: self.inner.resolve_linear_2d(
                    &lc("mlp.up_proj.weight"),
                    config.intermediate_size,
                    h,
                )?,
                down_proj: self.inner.resolve_linear_2d(
                    &lc("mlp.down_proj.weight"),
                    h,
                    config.intermediate_size,
                )?,
                post_norm: None,
            };
            layers.push(MappedDfly2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                self_attn,
                mlp,
            });
        }

        Ok(MappedDfly2Weights {
            mtp_fusion,
            hidden_correction,
            final_norm,
            confidence_head,
            layers,
        })
    }
}

#[derive(Debug, Clone)]
pub struct MappedDfly2MtpFusion {
    pub eh_proj: Linear2d,
    pub enorm: TensorMeta,
    pub hnorm: TensorMeta,
    pub gate: TensorMeta,
}

#[derive(Debug, Clone)]
pub struct MappedDfly2HiddenCorrection {
    pub embed_norm: TensorMeta,
    pub hidden_norm: TensorMeta,
    pub gate_proj: Linear2d,
    pub up_proj: Linear2d,
    pub down_proj: Linear2d,
}

#[derive(Debug, Clone)]
pub struct MappedDfly2LayerWeights {
    pub input_layernorm: TensorMeta,
    pub post_attention_layernorm: TensorMeta,
    pub self_attn: MappedHy4AttentionWeights,
    pub mlp: MappedDenseMlpWeights,
}

#[derive(Debug, Clone)]
pub struct MappedDfly2Weights {
    pub mtp_fusion: MappedDfly2MtpFusion,
    pub hidden_correction: Option<MappedDfly2HiddenCorrection>,
    pub final_norm: TensorMeta,
    pub confidence_head: Option<Linear2d>,
    pub layers: Vec<MappedDfly2LayerWeights>,
}

// ---------------------------------------------------------------------------
// GGUF v3 Backbone, Norm Validation, Expert Disk Index, & Kernel Discovery
// ---------------------------------------------------------------------------

/// Version tag framing [`Hy4GgufWeights::weight_identity`].
const GGUF_WEIGHT_IDENTITY_VERSION: &str = "hy4gguf-v1-";

/// Payload sample window (`4 KiB`) hashed at head/mid/tail of GGUF shards for
/// fast Cold Tier identity isolation without reading tens of gigabytes.
const GGUF_IDENTITY_SAMPLE_BYTES: usize = 4096;

/// Per-tensor-class RMSNorm centering expectation enforced at GGUF load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufNormClass {
    /// Damped pre-norms (`blk.*.attn_norm`, `blk.*.ffn_norm` including `blk.0.ffn_norm`
    /// `mean = +0.01845`, `attn_{q,kv}_a_norm`, `indexer.*_norm`, `engram_lookup_norm`,
    /// `engram_pre_gamma`): `signed_mean in [0.010, 4.0]` AND `positive_fraction >= 0.90`.
    SmallPositivePreNorm,
    /// Unit-scale post/output/fusion/correction RMSNorms (`output_norm`,
    /// `blk.*.post_attention_norm`, `blk.*.post_ffw_norm`, `dfly_fusion_{e,h}norm`,
    /// `dfly_correction_{e,h}norm`): `signed_mean in [0.35, 8.0]` AND `positive_fraction >= 0.95`.
    UnitScalePositive,
}

impl GgufNormClass {
    const fn label(self) -> &'static str {
        match self {
            Self::SmallPositivePreNorm => "SmallPositivePreNorm",
            Self::UnitScalePositive => "UnitScalePositive",
        }
    }
}

/// Validate a GGUF RMSNorm weight vector against its expected [`GgufNormClass`].
pub fn validate_gguf_norm_values(
    tensor: &str,
    values: &[f32],
    class: GgufNormClass,
) -> Result<(), WeightsError> {
    if values.is_empty() {
        return Err(WeightsError::ShapeDisagreement {
            key: tensor.to_string(),
            reason: "RMSNorm weight tensor is empty".to_string(),
        });
    }
    let mut sum = 0.0f64;
    let mut positive = 0usize;
    for &v in values {
        if !v.is_finite() {
            return Err(WeightsError::InvalidNormCentering {
                tensor: tensor.to_string(),
                signed_mean: f64::NAN,
                positive_fraction: 0.0,
                expected_class: class.label(),
            });
        }
        sum += f64::from(v);
        if v > 0.0 {
            positive += 1;
        }
    }
    let mean = sum / (values.len() as f64);
    let pos_frac = (positive as f64) / (values.len() as f64);
    let ok = match class {
        GgufNormClass::SmallPositivePreNorm => (0.010..=4.0).contains(&mean) && pos_frac >= 0.90,
        GgufNormClass::UnitScalePositive => (0.35..=8.0).contains(&mean) && pos_frac >= 0.95,
    };
    if !ok {
        return Err(WeightsError::InvalidNormCentering {
            tensor: tensor.to_string(),
            signed_mean: mean,
            positive_fraction: pos_frac,
            expected_class: class.label(),
        });
    }
    Ok(())
}

/// Map a dense GGML weight dtype to [`GgmlWeightFormat`] when supported by
/// `metal::nn::ggml_linear`.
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
        _ => None,
    }
}

/// Map a routed-expert 3D GGML dtype to [`GgmlMoeFormat`] (including T4 `Q1_0`).
pub const fn ggml_type_to_moe_format(ty: GgmlType) -> Option<GgmlMoeFormat> {
    match ty {
        GgmlType::Q1_0 => Some(GgmlMoeFormat::Q1_0),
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

/// Decode one IEEE-754 half-precision (`F16`) bit pattern to `f32` losslessly.
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127u32 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

/// Read exact bytes at `offset` from `file` without moving its seek cursor on Unix.
pub(crate) fn read_exact_at_file(
    file: &File,
    path: &Path,
    offset: u64,
    dst: &mut [u8],
) -> Result<(), WeightsError> {
    #[cfg(unix)]
    {
        file.read_exact_at(dst, offset)
            .map_err(|source| WeightsError::Io {
                path: path.to_path_buf(),
                source,
            })
    }
    #[cfg(not(unix))]
    {
        let mut f = file.try_clone().map_err(|source| WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|source| WeightsError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        f.read_exact(dst).map_err(|source| WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })
    }
}

/// Read a float GGUF tensor (`F32`, `BF16`, or `F16`) as `Vec<f32>` via `F_NOCACHE` `pread`
/// (zero `MAP_PRIVATE` page faults).
pub(crate) fn read_gguf_tensor_f32_from_path(
    path: &Path,
    info: &GgufTensorInfo,
) -> Result<Vec<f32>, WeightsError> {
    let file = crate::mmap::open_nocache_readonly(path).map_err(|source| WeightsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let byte_len = usize::try_from(info.byte_len).map_err(|_| WeightsError::CorruptSpan {
        path: path.to_path_buf(),
        key: info.name.clone(),
    })?;
    let mut raw = vec![0u8; byte_len];
    read_exact_at_file(&file, path, info.data_offset, &mut raw)?;
    match info.ggml_type {
        GgmlType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        GgmlType::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect()),
        GgmlType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        other => Err(WeightsError::ShapeDisagreement {
            key: info.name.clone(),
            reason: format!("expected F32/BF16/F16 tensor, got {other}"),
        }),
    }
}

/// Read raw bytes of a GGUF tensor via `F_NOCACHE` `pread`.
pub(crate) fn read_gguf_tensor_raw_from_path(
    path: &Path,
    info: &GgufTensorInfo,
) -> Result<Vec<u8>, WeightsError> {
    let file = crate::mmap::open_nocache_readonly(path).map_err(|source| WeightsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let byte_len = usize::try_from(info.byte_len).map_err(|_| WeightsError::CorruptSpan {
        path: path.to_path_buf(),
        key: info.name.clone(),
    })?;
    let mut raw = vec![0u8; byte_len];
    read_exact_at_file(&file, path, info.data_offset, &mut raw)?;
    Ok(raw)
}

/// Map a GGUF file read-only via page-aligned `MAP_PRIVATE` and wrap it in a
/// single zero-copy Metal [`metal::nn::Buffer`] when within `device.max_buffer_length()`.
pub(crate) fn map_gguf_shard_zero_copy(
    device: &metal::nn::Device,
    path: &Path,
) -> Option<metal::nn::Buffer> {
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

/// Dequantize a contiguous GGML `Q8_0` byte slice (`34 B` per `32` elements: `f16` scale +
/// `32 × i8` quants) into `Vec<f32>`.
pub(crate) fn dequantize_ggml_q8_0_to_f32(
    raw: &[u8],
    expected_elems: usize,
    tensor_name: &str,
) -> Result<Vec<f32>, WeightsError> {
    if !expected_elems.is_multiple_of(32) {
        return Err(WeightsError::ShapeDisagreement {
            key: tensor_name.to_string(),
            reason: format!("Q8_0 element count {expected_elems} is not divisible by 32"),
        });
    }
    let blocks = expected_elems / 32;
    let expected_bytes = blocks * 34;
    if raw.len() != expected_bytes {
        return Err(WeightsError::ShapeDisagreement {
            key: tensor_name.to_string(),
            reason: format!(
                "Q8_0 byte length {} disagrees with expected {expected_bytes}",
                raw.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_elems);
    for b in 0..blocks {
        let block = &raw[b * 34..(b + 1) * 34];
        let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &q in &block[2..34] {
            out.push(d * f32::from(q as i8));
        }
    }
    Ok(out)
}

fn is_trailing_mtp_tensor(name: &str, num_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((idx_str, _)) = rest.split_once('.') else {
        return false;
    };
    idx_str.parse::<usize>().is_ok_and(|l| l >= num_layers)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hash_file_samples(hasher: &mut Sha256, path: &Path, file_len: u64) -> Result<(), WeightsError> {
    let file = crate::mmap::open_nocache_readonly(path).map_err(|source| WeightsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut buf = [0u8; GGUF_IDENTITY_SAMPLE_BYTES];
    let offsets = [
        0u64,
        file_len / 2,
        file_len.saturating_sub(GGUF_IDENTITY_SAMPLE_BYTES as u64),
    ];
    for off in offsets {
        let take = (file_len.saturating_sub(off) as usize).min(GGUF_IDENTITY_SAMPLE_BYTES);
        if take > 0 {
            read_exact_at_file(&file, path, off, &mut buf[..take])?;
            hasher.update((take as u64).to_le_bytes());
            hasher.update(&buf[..take]);
        }
    }
    Ok(())
}

/// Summary of GGML dense, embedding, and MoE kernel formats present in a
/// [`Hy4GgufWeights`] checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Hy4GgufFormatSummary {
    pub embed_formats: Vec<GgmlWeightFormat>,
    pub linear_formats: Vec<GgmlWeightFormat>,
    pub moe_formats: Vec<GgmlMoeFormat>,
}

/// Per-layer on-disk byte-span descriptor for `RawSplit` GGUF routed MoE streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufLayerExpertDiskIndex {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub latent_dim: usize,
    pub moe_intermediate_size: usize,
    pub gate_up_format: GgmlMoeFormat,
    pub down_format: GgmlMoeFormat,
    pub gate_shard_index: usize,
    pub gate_base_offset: u64,
    pub gate_row_stride_bytes: usize,
    pub gate_expert_bytes: usize,
    pub up_shard_index: usize,
    pub up_base_offset: u64,
    pub up_row_stride_bytes: usize,
    pub up_expert_bytes: usize,
    pub down_shard_index: usize,
    pub down_base_offset: u64,
    pub down_row_stride_bytes: usize,
    pub down_expert_bytes: usize,
    pub gate_slot_stride: usize,
    pub up_slot_stride: usize,
    pub down_slot_stride: usize,
    pub bytes_per_expert: usize,
}

impl GgufLayerExpertDiskIndex {
    /// Compute [`MoeSlotPrecision::RawSplit`] for this layer's `(gate, up, down)` slots.
    pub const fn slot_precision(&self) -> MoeSlotPrecision {
        MoeSlotPrecision::RawSplit {
            gate_stride: self.gate_slot_stride,
            up_stride: self.up_slot_stride,
            down_stride: self.down_slot_stride,
        }
    }

    /// Validated on-disk span for expert `eid`'s `ffn_gate_exps` matrix.
    pub fn gate_span(&self, eid: usize) -> Result<DiskByteSpan, WeightsError> {
        if eid >= self.num_experts {
            return Err(WeightsError::IndexOutOfBounds {
                key: format!("blk.{}.ffn_gate_exps.weight", self.layer_idx),
                index: eid,
                limit: self.num_experts,
            });
        }
        Ok(DiskByteSpan {
            shard_index: self.gate_shard_index,
            file_offset: self.gate_base_offset + (eid as u64) * (self.gate_expert_bytes as u64),
            byte_len: self.gate_expert_bytes,
        })
    }

    /// Validated on-disk span for expert `eid`'s `ffn_up_exps` matrix.
    pub fn up_span(&self, eid: usize) -> Result<DiskByteSpan, WeightsError> {
        if eid >= self.num_experts {
            return Err(WeightsError::IndexOutOfBounds {
                key: format!("blk.{}.ffn_up_exps.weight", self.layer_idx),
                index: eid,
                limit: self.num_experts,
            });
        }
        Ok(DiskByteSpan {
            shard_index: self.up_shard_index,
            file_offset: self.up_base_offset + (eid as u64) * (self.up_expert_bytes as u64),
            byte_len: self.up_expert_bytes,
        })
    }

    /// Validated on-disk span for expert `eid`'s `ffn_down_exps` matrix.
    pub fn down_span(&self, eid: usize) -> Result<DiskByteSpan, WeightsError> {
        if eid >= self.num_experts {
            return Err(WeightsError::IndexOutOfBounds {
                key: format!("blk.{}.ffn_down_exps.weight", self.layer_idx),
                index: eid,
                limit: self.num_experts,
            });
        }
        Ok(DiskByteSpan {
            shard_index: self.down_shard_index,
            file_offset: self.down_base_offset + (eid as u64) * (self.down_expert_bytes as u64),
            byte_len: self.down_expert_bytes,
        })
    }
}

/// Validated zero-copy `hy_v4_flash` GGUF v3 checkpoint handle separating
/// GPU-resident backbone shards from external NVMe-only `BF16` Engram,
/// `mmproj`, and `DFly2.1` companions.
pub struct Hy4GgufWeights {
    source_path: PathBuf,
    shards: GgufShardSet,
    config: Hy4Config,
    backbone_shard_paths: Vec<PathBuf>,
    engram_gguf_path: Option<PathBuf>,
    mmproj_gguf_path: Option<PathBuf>,
    dfly_gguf_path: Option<PathBuf>,
    non_expert_weight_bytes: u64,
    routed_expert_weight_bytes: u64,
    mmproj_weight_bytes: u64,
    engram_disk_bytes: u64,
    formats: Hy4GgufFormatSummary,
    weight_identity: String,
}

impl fmt::Debug for Hy4GgufWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hy4GgufWeights")
            .field("source_path", &self.source_path)
            .field("backbone_shards", &self.backbone_shard_paths.len())
            .field("engram_gguf_path", &self.engram_gguf_path)
            .field("mmproj_gguf_path", &self.mmproj_gguf_path)
            .field("dfly_gguf_path", &self.dfly_gguf_path)
            .field("non_expert_weight_bytes", &self.non_expert_weight_bytes)
            .field(
                "routed_expert_weight_bytes",
                &self.routed_expert_weight_bytes,
            )
            .field("mmproj_weight_bytes", &self.mmproj_weight_bytes)
            .field("engram_disk_bytes", &self.engram_disk_bytes)
            .finish()
    }
}

struct ClassifiedAuxiliaryPaths {
    explicit_engram: Option<PathBuf>,
    explicit_mmproj: Option<PathBuf>,
    explicit_dfly: Option<PathBuf>,
    other_aux: Vec<PathBuf>,
}

fn classify_auxiliary_paths(
    auxiliary_paths: &[PathBuf],
) -> Result<ClassifiedAuxiliaryPaths, WeightsError> {
    let mut explicit_engram: Option<PathBuf> = None;
    let mut explicit_mmproj: Option<PathBuf> = None;
    let mut explicit_dfly: Option<PathBuf> = None;
    let mut other_aux: Vec<PathBuf> = Vec::new();
    for aux in auxiliary_paths {
        let parsed = GgufFile::open(aux)?;
        if parsed.is_ple_only() {
            if let Some(prev) = &explicit_engram {
                return Err(WeightsError::Index {
                    path: aux.clone(),
                    reason: format!(
                        "duplicate Engram GGUF auxiliary paths: '{}' and '{}'",
                        prev.display(),
                        aux.display()
                    ),
                });
            }
            explicit_engram = Some(aux.clone());
        } else if parsed.is_mmproj() {
            if let Some(prev) = &explicit_mmproj {
                return Err(WeightsError::Index {
                    path: aux.clone(),
                    reason: format!(
                        "duplicate mmproj GGUF auxiliary paths: '{}' and '{}'",
                        prev.display(),
                        aux.display()
                    ),
                });
            }
            explicit_mmproj = Some(aux.clone());
        } else if parsed.is_speculator_draft()
            || parsed
                .metadata("general.architecture")
                .and_then(|v| v.as_str())
                == Some(crate::config::HY4_DFLY_GGUF_ARCHITECTURE)
        {
            if let Some(prev) = &explicit_dfly {
                return Err(WeightsError::Index {
                    path: aux.clone(),
                    reason: format!(
                        "duplicate DFly GGUF auxiliary paths: '{}' and '{}'",
                        prev.display(),
                        aux.display()
                    ),
                });
            }
            explicit_dfly = Some(aux.clone());
        } else {
            other_aux.push(aux.clone());
        }
    }
    Ok(ClassifiedAuxiliaryPaths {
        explicit_engram,
        explicit_mmproj,
        explicit_dfly,
        other_aux,
    })
}

fn find_sibling_engram_gguf(base_dir: &Path, hint_filename: Option<&str>) -> Option<PathBuf> {
    if let Some(name) = hint_filename {
        let hinted = base_dir.join(name);
        if hinted.is_file() {
            if let Ok(parsed) = GgufFile::open(&hinted) {
                if parsed.tensor(PLE_TENSOR_NAME).is_some() {
                    return Some(hinted);
                }
            }
        }
    }
    let entries = std::fs::read_dir(base_dir).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    candidates.sort();
    for cand in candidates {
        if let Ok(parsed) = GgufFile::open(&cand) {
            if parsed.is_ple_only() && parsed.tensor(PLE_TENSOR_NAME).is_some() {
                return Some(cand);
            }
        }
    }
    None
}

fn discover_sibling_dfly_gguf(base_dir: &Path, target_cfg: &Hy4Config) -> Option<PathBuf> {
    let entries = std::fs::read_dir(base_dir).ok()?;
    let mut candidates: Vec<(bool, PathBuf)> = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !path.is_file()
            || !name.to_ascii_lowercase().ends_with(".gguf")
            || !is_dfly_filename_hint(name)
        {
            continue;
        }
        let Ok(meta) = inspect_dfly_gguf(&path) else {
            continue;
        };
        let Ok(file) = GgufFile::open(&path) else {
            continue;
        };
        let Ok(dfly_cfg) = Dfly2Config::from_dfly_metadata(&meta, &file) else {
            continue;
        };
        if dfly_cfg.validate_against_target(target_cfg).is_ok() {
            let prefer_bf16 = meta.weight_type == GgmlType::Bf16;
            candidates.push((prefer_bf16, path));
        }
    }
    // Prefer BF16 over Q8_0, then deterministic lexical path order.
    candidates.sort_by(|(bf_a, p_a), (bf_b, p_b)| bf_b.cmp(bf_a).then_with(|| p_a.cmp(p_b)));
    candidates.into_iter().next().map(|(_, p)| p)
}

impl Hy4GgufWeights {
    /// Discover and open a `hy_v4_flash` GGUF checkpoint from a `.gguf` file or directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        Self::open_with_auxiliary(path, &[])
    }

    /// Discover and open a `hy_v4_flash` GGUF checkpoint with optional explicit
    /// auxiliary GGUF paths (external Engram, `mmproj`, or `DFly2.1` sidecars).
    pub fn open_with_auxiliary(
        path: impl AsRef<Path>,
        auxiliary_paths: &[PathBuf],
    ) -> Result<Self, WeightsError> {
        let source_path = path.as_ref().to_path_buf();
        let ClassifiedAuxiliaryPaths {
            explicit_engram,
            explicit_mmproj,
            explicit_dfly,
            other_aux,
        } = classify_auxiliary_paths(auxiliary_paths)?;

        let discovered = discover_gguf_shards_with_auxiliary(&source_path, &other_aux)?;
        let shards = GgufShardSet::open_explicit(&discovered.backbone_shards, &other_aux)?;
        if shards.primary().is_ple_only() {
            return Err(WeightsError::Index {
                path: source_path,
                reason: "primary GGUF shard cannot be an Engram/PLE-only shard".to_string(),
            });
        }

        let mut config = Hy4Config::from_gguf(&shards)?;
        let num_layers = config.text.num_hidden_layers;

        let mut backbone_shard_paths = Vec::with_capacity(shards.backbone_shards().len());
        for (idx, shard) in shards.backbone_shards().iter().enumerate() {
            let p = shard
                .path
                .as_ref()
                .ok_or_else(|| WeightsError::Index {
                    path: source_path.clone(),
                    reason: format!("GGUF backbone shard {idx} has no backing path"),
                })?
                .clone();
            backbone_shard_paths.push(p);
        }

        let anchor_path = backbone_shard_paths
            .first()
            .cloned()
            .unwrap_or_else(|| source_path.clone());
        let base_dir = if anchor_path.is_dir() {
            anchor_path.clone()
        } else {
            anchor_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        };

        // Resolve and validate external NVMe Engram GGUF (header-only inspection; NEVER mmap!).
        let (engram_gguf_path, engram_disk_bytes, engram_header_info) = if let Some(eng_cfg) =
            &config.gguf_engram
        {
            let resolved = explicit_engram
                .or(discovered.ple_shard)
                .or_else(|| {
                    find_sibling_engram_gguf(&base_dir, eng_cfg.default_engram_filename.as_deref())
                })
                .ok_or_else(|| WeightsError::MissingCompanionFile {
                    kind: "engram",
                    expected: eng_cfg
                        .default_engram_filename
                        .clone()
                        .unwrap_or_else(|| "Hy4.1-flash-Engram-BF16.gguf".to_string()),
                })?;
            let eng_file = GgufFile::open(&resolved)?;
            let eng_tensor = eng_file
                .tensor(PLE_TENSOR_NAME)
                .ok_or_else(|| WeightsError::MissingTensor(PLE_TENSOR_NAME.to_string()))?;
            if eng_tensor.ggml_type != GgmlType::Bf16 {
                return Err(WeightsError::ShapeDisagreement {
                    key: PLE_TENSOR_NAME.to_string(),
                    reason: format!(
                        "expected BF16 external Engram table, got {}",
                        eng_tensor.ggml_type
                    ),
                });
            }
            if eng_tensor.dims.len() != 2
                || eng_tensor.dims[0] != eng_cfg.row_dim as u64
                || eng_tensor.dims[1] < eng_cfg.required_rows
            {
                return Err(WeightsError::ShapeDisagreement {
                    key: PLE_TENSOR_NAME.to_string(),
                    reason: format!(
                        "expected dims [{}, >= {}], got {:?}",
                        eng_cfg.row_dim, eng_cfg.required_rows, eng_tensor.dims
                    ),
                });
            }
            let expected_bytes = eng_tensor.dims[1]
                .checked_mul(eng_tensor.dims[0])
                .and_then(|e| e.checked_mul(2))
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: resolved.clone(),
                    key: PLE_TENSOR_NAME.to_string(),
                })?;
            let required_end = eng_tensor
                .data_offset
                .checked_add(expected_bytes)
                .ok_or_else(|| WeightsError::CorruptSpan {
                    path: resolved.clone(),
                    key: PLE_TENSOR_NAME.to_string(),
                })?;
            if eng_file.file_len < required_end {
                return Err(WeightsError::CorruptSpan {
                    path: resolved.clone(),
                    key: PLE_TENSOR_NAME.to_string(),
                });
            }
            (
                Some(resolved),
                expected_bytes,
                Some((eng_file.file_len, eng_tensor.clone())),
            )
        } else {
            (None, 0, None)
        };

        // Resolve optional companion `mmproj` GGUF (fail-closed if explicit, fail-open if auto).
        let (mmproj_gguf_path, mmproj_weight_bytes, mmproj_file_opt) =
            if let Some(mm_path) = explicit_mmproj {
                let mm_meta = inspect_mmproj_gguf(&mm_path)?;
                let mm_file = GgufFile::open(&mm_path)?;
                let vcfg =
                    Hy4VisionConfig::from_mmproj_gguf(&mm_file, &mm_meta, config.text.hidden_size)?;
                let bytes: u64 = mm_file.tensors.iter().map(|t| t.byte_len).sum();
                config.vision = Some(vcfg);
                (Some(mm_path), bytes, Some(mm_file))
            } else {
                match discover_compatible_mmproj(
                    &anchor_path,
                    HY4_MMPROJ_PROJECTOR_TYPE,
                    config.text.hidden_size,
                ) {
                    Ok(MmprojDiscovery::Selected { path: mm_path, .. }) => {
                        if let (Ok(mm_meta), Ok(mm_file)) =
                            (inspect_mmproj_gguf(&mm_path), GgufFile::open(&mm_path))
                        {
                            if let Ok(vcfg) = Hy4VisionConfig::from_mmproj_gguf(
                                &mm_file,
                                &mm_meta,
                                config.text.hidden_size,
                            ) {
                                let bytes: u64 = mm_file.tensors.iter().map(|t| t.byte_len).sum();
                                config.vision = Some(vcfg);
                                (Some(mm_path), bytes, Some(mm_file))
                            } else {
                                (None, 0, None)
                            }
                        } else {
                            (None, 0, None)
                        }
                    }
                    _ => (None, 0, None),
                }
            };

        // Resolve optional companion `DFly2.1` GGUF (fail-closed if explicit, fail-open if auto).
        let dfly_gguf_path = if let Some(dfly_path) = explicit_dfly {
            let meta = inspect_dfly_gguf(&dfly_path)?;
            let file = GgufFile::open(&dfly_path)?;
            let dfly_cfg = Dfly2Config::from_dfly_metadata(&meta, &file)?;
            dfly_cfg.validate_against_target(&config)?;
            Some(dfly_path)
        } else {
            discover_sibling_dfly_gguf(&base_dir, &config)
        };

        // Byte accounting & kernel format summary across backbone tensors.
        let mut non_expert_weight_bytes = 0u64;
        let mut routed_expert_weight_bytes = 0u64;
        let mut formats = Hy4GgufFormatSummary::default();
        let push_w = |v: &mut Vec<GgmlWeightFormat>, f: GgmlWeightFormat| {
            if !v.contains(&f) {
                v.push(f);
            }
        };
        let push_m = |v: &mut Vec<GgmlMoeFormat>, f: GgmlMoeFormat| {
            if !v.contains(&f) {
                v.push(f);
            }
        };

        for shard in shards.backbone_shards() {
            for tensor in &shard.tensors {
                if tensor.name == PLE_TENSOR_NAME
                    || is_trailing_mtp_tensor(&tensor.name, num_layers)
                {
                    continue;
                }
                if tensor.name.ends_with(".ffn_gate_exps.weight")
                    || tensor.name.ends_with(".ffn_up_exps.weight")
                    || tensor.name.ends_with(".ffn_down_exps.weight")
                {
                    routed_expert_weight_bytes =
                        routed_expert_weight_bytes.saturating_add(tensor.byte_len);
                    let mf = ggml_type_to_moe_format(tensor.ggml_type).ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "unsupported GGML MoE dtype {} on '{}'",
                            tensor.ggml_type, tensor.name
                        ))
                    })?;
                    push_m(&mut formats.moe_formats, mf);
                } else {
                    non_expert_weight_bytes =
                        non_expert_weight_bytes.saturating_add(tensor.byte_len);
                    if tensor.name == "token_embd.weight" {
                        if let Some(wf) = ggml_type_to_weight_format(tensor.ggml_type) {
                            push_w(&mut formats.embed_formats, wf);
                        }
                    } else if tensor.dims.len() == 2 {
                        if let Some(wf) = ggml_type_to_weight_format(tensor.ggml_type) {
                            push_w(&mut formats.linear_formats, wf);
                        }
                    }
                }
            }
        }

        // Compute deterministic Cold Tier weight identity covering backbone + Engram + mmproj.
        let mut hasher = Sha256::new();
        hasher.update(GGUF_WEIGHT_IDENTITY_VERSION.as_bytes());
        hasher.update(b"backbone:");
        for (shard_idx, shard) in shards.backbone_shards().iter().enumerate() {
            let p = &backbone_shard_paths[shard_idx];
            let fname = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("backbone.gguf");
            hasher.update((fname.len() as u64).to_le_bytes());
            hasher.update(fname.as_bytes());
            hasher.update(shard.file_len.to_le_bytes());
            hasher.update(shard.data_offset.to_le_bytes());
            hasher.update((shard.tensor_count() as u64).to_le_bytes());
            hash_file_samples(&mut hasher, p, shard.file_len)?;
        }
        let mut sorted_names: Vec<&str> = shards
            .tensor_names()
            .iter()
            .map(String::as_str)
            .filter(|n| *n != PLE_TENSOR_NAME && !is_trailing_mtp_tensor(n, num_layers))
            .collect();
        sorted_names.sort_unstable();
        for name in sorted_names {
            if let Some(st) = shards.tensor(name) {
                hasher.update((name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
                hasher.update((st.shard_index as u64).to_le_bytes());
                hasher.update(st.info.ggml_type.as_u32().to_le_bytes());
                hasher.update(st.info.data_offset.to_le_bytes());
                hasher.update(st.info.byte_len.to_le_bytes());
                for &d in &st.info.dims {
                    hasher.update(d.to_le_bytes());
                }
            }
        }
        hasher.update(b"engram:");
        if let (Some(ep), Some((ef_len, et))) = (&engram_gguf_path, &engram_header_info) {
            hasher.update([1u8]);
            let fname = ep
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("engram.gguf");
            hasher.update((fname.len() as u64).to_le_bytes());
            hasher.update(fname.as_bytes());
            hasher.update(ef_len.to_le_bytes());
            hasher.update(et.ggml_type.as_u32().to_le_bytes());
            hasher.update(et.data_offset.to_le_bytes());
            for &d in &et.dims {
                hasher.update(d.to_le_bytes());
            }
            hash_file_samples(&mut hasher, ep, *ef_len)?;
        } else {
            hasher.update([0u8]);
        }
        hasher.update(b"mmproj:");
        if let (Some(mp), Some(mf)) = (&mmproj_gguf_path, &mmproj_file_opt) {
            hasher.update([1u8]);
            let fname = mp
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("mmproj.gguf");
            hasher.update((fname.len() as u64).to_le_bytes());
            hasher.update(fname.as_bytes());
            hasher.update(mf.file_len.to_le_bytes());
            hasher.update((mf.tensor_count() as u64).to_le_bytes());
            for t in &mf.tensors {
                hasher.update((t.name.len() as u64).to_le_bytes());
                hasher.update(t.name.as_bytes());
                hasher.update(t.ggml_type.as_u32().to_le_bytes());
                hasher.update(t.data_offset.to_le_bytes());
                for &d in &t.dims {
                    hasher.update(d.to_le_bytes());
                }
            }
            hash_file_samples(&mut hasher, mp, mf.file_len)?;
        } else {
            hasher.update([0u8]);
        }
        let weight_identity = format!(
            "{GGUF_WEIGHT_IDENTITY_VERSION}{}",
            hex_lower(&hasher.finalize())
        );

        let weights = Self {
            source_path,
            shards,
            config,
            backbone_shard_paths,
            engram_gguf_path,
            mmproj_gguf_path,
            dfly_gguf_path,
            non_expert_weight_bytes,
            routed_expert_weight_bytes,
            mmproj_weight_bytes,
            engram_disk_bytes,
            formats,
            weight_identity,
        };
        weights.validate_backbone_structure_and_norms()?;
        Ok(weights)
    }

    /// Original source path passed to [`Self::open`].
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Parsed and validated [`Hy4Config`].
    pub const fn config(&self) -> &Hy4Config {
        &self.config
    }

    /// Underlying validated [`GgufShardSet`] (backbone shards only).
    pub const fn shards(&self) -> &GgufShardSet {
        &self.shards
    }

    /// Ordered backbone GGUF shard file paths (strictly excludes external Engram GGUF).
    pub fn backbone_shard_paths(&self) -> &[PathBuf] {
        &self.backbone_shard_paths
    }

    /// Deterministic Cold Tier identity covering backbone + Engram + mmproj.
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }

    /// Non-expert backbone weight bytes (`token_embd`, attention, dense MLP, iHC, indexer, `output`).
    pub const fn non_expert_weight_bytes(&self) -> u64 {
        self.non_expert_weight_bytes
    }

    /// Routed MoE expert weight bytes (`blk.{1..41}.ffn_{gate,up,down}_exps.weight`).
    pub const fn routed_expert_weight_bytes(&self) -> u64 {
        self.routed_expert_weight_bytes
    }

    /// Total GPU-resident backbone bytes (`non_expert + routed_expert`, excluding NVMe Engram).
    pub const fn gpu_weight_bytes(&self) -> u64 {
        self.non_expert_weight_bytes
            .saturating_add(self.routed_expert_weight_bytes)
    }

    /// Companion `mmproj` tensor bytes (`0` if no `mmproj` is present).
    pub const fn mmproj_weight_bytes(&self) -> u64 {
        self.mmproj_weight_bytes
    }

    /// External NVMe-only Engram table bytes (`0 B` GPU UMA).
    pub const fn engram_disk_bytes(&self) -> u64 {
        self.engram_disk_bytes
    }

    /// Resolved companion external `BF16` Engram GGUF path, if Engram is enabled.
    pub fn engram_gguf_path(&self) -> Option<&Path> {
        self.engram_gguf_path.as_deref()
    }

    /// Resolved companion `mmproj` GGUF path, if discovered or explicitly supplied.
    pub fn mmproj_gguf_path(&self) -> Option<&Path> {
        self.mmproj_gguf_path.as_deref()
    }

    /// Resolved companion `DFly2.1` GGUF path, if discovered or explicitly supplied.
    pub fn dfly_gguf_path(&self) -> Option<&Path> {
        self.dfly_gguf_path.as_deref()
    }

    /// Collected GGML linear/embed/MoE formats present in backbone tensors.
    pub const fn formats(&self) -> &Hy4GgufFormatSummary {
        &self.formats
    }

    /// Collect all Metal kernel names needed for this GGUF checkpoint (plus optional
    /// `mmproj` and `DFly2.1` GGML linear formats).
    pub fn required_kernels(&self) -> Vec<&'static str> {
        let dfly_formats = [GgmlWeightFormat::Q8_0];
        required_hy4_flash_gguf_kernels(
            &self.formats,
            self.mmproj_gguf_path.is_some(),
            &dfly_formats,
        )
    }

    /// Require a backbone tensor by exact GGUF name.
    pub fn require_tensor(&self, name: &str) -> Result<&GgufShardTensor, WeightsError> {
        let st = self
            .shards
            .tensor(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        if st.shard_index >= self.backbone_shard_paths.len() {
            return Err(WeightsError::MissingTensor(name.to_string()));
        }
        Ok(st)
    }

    /// Read a float backbone tensor (`F32`, `BF16`, or `F16`) as `Vec<f32>` via `F_NOCACHE`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, WeightsError> {
        let st = self.require_tensor(name)?;
        let path = &self.backbone_shard_paths[st.shard_index];
        read_gguf_tensor_f32_from_path(path, &st.info)
    }

    /// Validate all required backbone tensor shapes, dtypes, and load-time per-class
    /// RMSNorm centering invariants.
    fn validate_backbone_structure_and_norms(&self) -> Result<(), WeightsError> {
        let tc = &self.config.text;
        let h = tc.hidden_size as u64;
        let hc = tc.hc_mult as u64;
        let vocab = tc.vocab_size as u64;

        self.check_dims("token_embd.weight", &[h, vocab])?;
        self.check_dims("output.weight", &[h, vocab])?;
        self.check_norm("output_norm.weight", &[h], GgufNormClass::UnitScalePositive)?;
        if tc.enable_ihc {
            self.check_dims("output_hc_fn.weight", &[hc * h, hc])?;
            self.check_dims("output_hc_scale.weight", &[1])?;
            self.check_dims("output_hc_base.weight", &[hc])?;
        }

        let engram_layers: &[usize] = self
            .config
            .gguf_engram
            .as_ref()
            .map_or(&[], |e| e.layers_0based.as_slice());

        for l in 0..tc.num_hidden_layers {
            let nh = tc.layer_num_heads(l) as u64;
            let qk_dim = (tc.qk_nope_head_dim + tc.qk_rope_head_dim) as u64;
            let q_lora = tc.q_lora_rank as u64;
            let kv_lora = tc.kv_lora_rank as u64;
            let qk_nope = tc.qk_nope_head_dim as u64;
            let qk_rope = tc.qk_rope_head_dim as u64;
            let v_dim = tc.v_head_dim as u64;

            self.check_norm(
                &format!("blk.{l}.attn_norm.weight"),
                &[h],
                GgufNormClass::SmallPositivePreNorm,
            )?;
            self.check_dims(&format!("blk.{l}.attn_q_a.weight"), &[h, q_lora])?;
            self.check_norm(
                &format!("blk.{l}.attn_q_a_norm.weight"),
                &[q_lora],
                GgufNormClass::SmallPositivePreNorm,
            )?;
            self.check_dims(&format!("blk.{l}.attn_q_b.weight"), &[q_lora, nh * qk_dim])?;
            self.check_dims(
                &format!("blk.{l}.attn_kv_a_mqa.weight"),
                &[h, kv_lora + qk_rope],
            )?;
            self.check_norm(
                &format!("blk.{l}.attn_kv_a_norm.weight"),
                &[kv_lora],
                GgufNormClass::SmallPositivePreNorm,
            )?;
            self.check_dims(&format!("blk.{l}.attn_k_b.weight"), &[qk_nope, kv_lora, nh])?;
            self.check_dims(&format!("blk.{l}.attn_v_b.weight"), &[kv_lora, v_dim, nh])?;
            self.check_dims(&format!("blk.{l}.attn_gate.weight"), &[h, nh * v_dim])?;
            self.check_dims(&format!("blk.{l}.attn_output.weight"), &[nh * v_dim, h])?;
            self.check_norm(
                &format!("blk.{l}.post_attention_norm.weight"),
                &[h],
                GgufNormClass::UnitScalePositive,
            )?;
            self.check_dims(&format!("blk.{l}.attn_sinks.weight"), &[nh])?;
            self.check_norm(
                &format!("blk.{l}.ffn_norm.weight"),
                &[h],
                GgufNormClass::SmallPositivePreNorm,
            )?;
            self.check_norm(
                &format!("blk.{l}.post_ffw_norm.weight"),
                &[h],
                GgufNormClass::UnitScalePositive,
            )?;

            if tc.enable_ihc {
                for kind in ["attn", "ffn"] {
                    self.check_dims(&format!("blk.{l}.hc_{kind}_fn.weight"), &[hc * h, 2 * hc])?;
                    self.check_dims(&format!("blk.{l}.hc_{kind}_scale.weight"), &[2])?;
                    self.check_dims(&format!("blk.{l}.hc_{kind}_base.weight"), &[2 * hc])?;
                }
            }

            if !tc.is_swa_layer(l) && tc.use_dsa && tc.use_compressed_indexer {
                let idx_h = tc.indexer_head_dim() as u64;
                let idx_nh = tc.indexer_num_heads() as u64;
                let kpool = tc.indexer_compress_ratio() as u64;
                self.check_dims(
                    &format!("blk.{l}.indexer.attn_q_b.weight"),
                    &[q_lora, idx_nh * idx_h],
                )?;
                self.check_dims(&format!("blk.{l}.indexer.proj.weight"), &[h, idx_nh])?;
                self.check_dims(&format!("blk.{l}.indexer.attn_k.weight"), &[h, idx_h])?;
                self.check_norm(
                    &format!("blk.{l}.indexer.k_norm.weight"),
                    &[idx_h],
                    GgufNormClass::SmallPositivePreNorm,
                )?;
                self.check_dims(
                    &format!("blk.{l}.indexer_compressor_value.weight"),
                    &[idx_h, idx_h],
                )?;
                self.check_dims(
                    &format!("blk.{l}.indexer_compressor_gate.weight"),
                    &[idx_h, idx_h],
                )?;
                self.check_dims(
                    &format!("blk.{l}.indexer_compressor_ape.weight"),
                    &[idx_h, kpool],
                )?;
                self.check_norm(
                    &format!("blk.{l}.indexer_compressor_norm.weight"),
                    &[idx_h],
                    GgufNormClass::SmallPositivePreNorm,
                )?;
            }

            if engram_layers.contains(&l) {
                let eng_cfg = self.config.gguf_engram.as_ref().expect("checked");
                let num_heads = (eng_cfg.heads_per_ngram * 2) as u64;
                let row_dim = eng_cfg.row_dim as u64;
                let in_dim = num_heads * row_dim;
                self.check_dims(
                    &format!("blk.{l}.engram_kv.weight"),
                    &[in_dim, (hc + 1) * h],
                )?;
                self.check_dims(&format!("blk.{l}.engram_kv_b.weight"), &[h, hc + 1])?;
                self.check_dims(&format!("blk.{l}.engram_gate.weight"), &[h, hc])?;
                self.check_norm(
                    &format!("blk.{l}.engram_lookup_norm.weight"),
                    &[row_dim, num_heads],
                    GgufNormClass::SmallPositivePreNorm,
                )?;
                self.check_norm(
                    &format!("blk.{l}.engram_pre_gamma.weight"),
                    &[h],
                    GgufNormClass::SmallPositivePreNorm,
                )?;
                self.check_dims(&format!("blk.{l}.engram_hc_scale.weight"), &[h, hc])?;
            }

            match tc.layer_mlp_kind(l) {
                Some(Hy4MlpKind::Dense) => {
                    let inter = tc.intermediate_size as u64;
                    self.check_dims(&format!("blk.{l}.ffn_gate.weight"), &[h, inter])?;
                    self.check_dims(&format!("blk.{l}.ffn_up.weight"), &[h, inter])?;
                    self.check_dims(&format!("blk.{l}.ffn_down.weight"), &[inter, h])?;
                }
                Some(Hy4MlpKind::Sparse) => {
                    let n_exp = tc.n_routed_experts as u64;
                    let lat = tc.latent_expert_dim() as u64;
                    let moe_inter = tc.moe_intermediate_size as u64;
                    self.check_dims(&format!("blk.{l}.ffn_gate_inp.weight"), &[h, n_exp])?;
                    if self
                        .shards
                        .tensor(&format!("blk.{l}.exp_probs_b.bias"))
                        .is_some()
                    {
                        self.check_dims(&format!("blk.{l}.exp_probs_b.bias"), &[n_exp])?;
                    }
                    self.check_dims(&format!("blk.{l}.ffn_routed_down.weight"), &[h, lat])?;
                    self.check_dims(&format!("blk.{l}.ffn_routed_up.weight"), &[lat, h])?;
                    let g_st = self.check_dims(
                        &format!("blk.{l}.ffn_gate_exps.weight"),
                        &[lat, moe_inter, n_exp],
                    )?;
                    let u_st = self.check_dims(
                        &format!("blk.{l}.ffn_up_exps.weight"),
                        &[lat, moe_inter, n_exp],
                    )?;
                    if g_st.info.ggml_type != u_st.info.ggml_type {
                        return Err(WeightsError::UnsupportedQuantization(format!(
                            "blk.{l}.ffn_gate_exps ({}) and ffn_up_exps ({}) must share GGML format",
                            g_st.info.ggml_type, u_st.info.ggml_type
                        )));
                    }
                    self.check_dims(
                        &format!("blk.{l}.ffn_down_exps.weight"),
                        &[moe_inter, lat, n_exp],
                    )?;
                    if tc.n_shared_experts > 0 {
                        let sh_inter = (tc.moe_intermediate_size * tc.n_shared_experts) as u64;
                        self.check_dims(&format!("blk.{l}.ffn_gate_shexp.weight"), &[h, sh_inter])?;
                        self.check_dims(&format!("blk.{l}.ffn_up_shexp.weight"), &[h, sh_inter])?;
                        self.check_dims(&format!("blk.{l}.ffn_down_shexp.weight"), &[sh_inter, h])?;
                    }
                }
                None => {}
            }
        }
        Ok(())
    }

    fn check_dims(&self, name: &str, expected: &[u64]) -> Result<&GgufShardTensor, WeightsError> {
        let st = self.require_tensor(name)?;
        if st.info.dims.as_slice() != expected {
            return Err(WeightsError::ShapeDisagreement {
                key: name.to_string(),
                reason: format!("expected dims {expected:?}, got {:?}", st.info.dims),
            });
        }
        Ok(st)
    }

    fn check_norm(
        &self,
        name: &str,
        expected: &[u64],
        class: GgufNormClass,
    ) -> Result<(), WeightsError> {
        let st = self.check_dims(name, expected)?;
        let path = &self.backbone_shard_paths[st.shard_index];
        let vals = read_gguf_tensor_f32_from_path(path, &st.info)?;
        validate_gguf_norm_values(name, &vals, class)
    }

    /// Build a validated per-layer GGUF MoE disk-span index for `RawSplit` streaming.
    pub fn build_gguf_expert_disk_index(
        &self,
    ) -> Result<Vec<Option<GgufLayerExpertDiskIndex>>, WeightsError> {
        let tc = &self.config.text;
        let num_experts = tc.n_routed_experts;
        let latent_dim = tc.latent_expert_dim();
        let moe_inter = tc.moe_intermediate_size;
        let mut out = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            if tc.layer_mlp_kind(l) != Some(Hy4MlpKind::Sparse) {
                out.push(None);
                continue;
            }
            let g_st = self.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight"))?;
            let u_st = self.require_tensor(&format!("blk.{l}.ffn_up_exps.weight"))?;
            let d_st = self.require_tensor(&format!("blk.{l}.ffn_down_exps.weight"))?;
            let gate_up_format = ggml_type_to_moe_format(g_st.info.ggml_type).ok_or_else(|| {
                WeightsError::UnsupportedQuantization(format!(
                    "unsupported MoE format {} on blk.{l}.ffn_gate_exps.weight",
                    g_st.info.ggml_type
                ))
            })?;
            let down_format = ggml_type_to_moe_format(d_st.info.ggml_type).ok_or_else(|| {
                WeightsError::UnsupportedQuantization(format!(
                    "unsupported MoE format {} on blk.{l}.ffn_down_exps.weight",
                    d_st.info.ggml_type
                ))
            })?;
            if u_st.info.ggml_type != g_st.info.ggml_type {
                return Err(WeightsError::UnsupportedQuantization(format!(
                    "blk.{l}.ffn_up_exps.weight dtype {} disagrees with blk.{l}.ffn_gate_exps.weight dtype {}",
                    u_st.info.ggml_type, g_st.info.ggml_type
                )));
            }
            let gate_row_stride_bytes =
                gate_up_format.row_stride_bytes(latent_dim).map_err(|e| {
                    WeightsError::UnsupportedQuantization(format!(
                        "blk.{l}.ffn_gate_exps row stride error: {e}"
                    ))
                })?;
            let down_row_stride_bytes = down_format.row_stride_bytes(moe_inter).map_err(|e| {
                WeightsError::UnsupportedQuantization(format!(
                    "blk.{l}.ffn_down_exps row stride error: {e}"
                ))
            })?;
            let gate_expert_bytes = moe_inter * gate_row_stride_bytes;
            let up_expert_bytes = moe_inter * gate_row_stride_bytes;
            let down_expert_bytes = latent_dim * down_row_stride_bytes;
            for (name, actual, exp_bytes) in [
                (
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    g_st.info.byte_len,
                    gate_expert_bytes,
                ),
                (
                    format!("blk.{l}.ffn_up_exps.weight"),
                    u_st.info.byte_len,
                    up_expert_bytes,
                ),
                (
                    format!("blk.{l}.ffn_down_exps.weight"),
                    d_st.info.byte_len,
                    down_expert_bytes,
                ),
            ] {
                let expected = (num_experts as u64)
                    .checked_mul(exp_bytes as u64)
                    .ok_or_else(|| WeightsError::ShapeDisagreement {
                        key: name.clone(),
                        reason: format!(
                            "expert matrix byte size overflow ({num_experts} experts * {exp_bytes} B)"
                        ),
                    })?;
                if actual != expected {
                    return Err(WeightsError::ShapeDisagreement {
                        key: name,
                        reason: format!(
                            "expected {expected} bytes for {num_experts} experts, got {actual}"
                        ),
                    });
                }
            }
            let gate_slot_stride = gate_expert_bytes.next_multiple_of(16);
            let up_slot_stride = up_expert_bytes.next_multiple_of(16);
            let down_slot_stride = down_expert_bytes.next_multiple_of(16);
            let bytes_per_expert = gate_slot_stride + up_slot_stride + down_slot_stride;
            out.push(Some(GgufLayerExpertDiskIndex {
                layer_idx: l,
                num_experts,
                latent_dim,
                moe_intermediate_size: moe_inter,
                gate_up_format,
                down_format,
                gate_shard_index: g_st.shard_index,
                gate_base_offset: g_st.info.data_offset,
                gate_row_stride_bytes,
                gate_expert_bytes,
                up_shard_index: u_st.shard_index,
                up_base_offset: u_st.info.data_offset,
                up_row_stride_bytes: gate_row_stride_bytes,
                up_expert_bytes,
                down_shard_index: d_st.shard_index,
                down_base_offset: d_st.info.data_offset,
                down_row_stride_bytes,
                down_expert_bytes,
                gate_slot_stride,
                up_slot_stride,
                down_slot_stride,
                bytes_per_expert,
            }));
        }
        Ok(out)
    }
}

/// Collect the deduplicated Metal kernel list required to run a `Hy4.1-Flash` GGUF
/// checkpoint (backbone + optional `mmproj` + optional `DFly2.1` GGML formats).
pub fn required_hy4_flash_gguf_kernels(
    formats: &Hy4GgufFormatSummary,
    has_mmproj: bool,
    dfly_formats: &[GgmlWeightFormat],
) -> Vec<&'static str> {
    let mut kernels = crate::model::required_hy4_kernels();
    let mut lin_fmts = formats.linear_formats.clone();
    if has_mmproj && !lin_fmts.contains(&GgmlWeightFormat::Q8_0) {
        lin_fmts.push(GgmlWeightFormat::Q8_0);
    }
    for &f in dfly_formats {
        if !lin_fmts.contains(&f) {
            lin_fmts.push(f);
        }
    }
    for tier in [
        HardwareTier::BaselineMma,
        HardwareTier::HalfMma,
        HardwareTier::TensorOps,
    ] {
        kernels.extend(required_ggml_linear_kernels(&lin_fmts, tier));
    }
    kernels.extend(required_ggml_embed_kernels(&formats.embed_formats));
    if !formats.moe_formats.is_empty() {
        kernels.extend(required_ggml_moe_kernels());
    }
    kernels.sort_unstable();
    kernels.dedup();
    kernels
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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

        fn add_bytes(&mut self, key: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
            let start = self.payload.len() as u64;
            self.payload.extend_from_slice(raw);
            let end = self.payload.len() as u64;
            self.entries.insert(
                key.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }

        fn add_zero_tensor(&mut self, key: &str, dtype: &str, shape: &[usize], elem_bytes: usize) {
            let elems: usize = shape.iter().product();
            let raw = vec![0u8; elems * elem_bytes];
            self.add_bytes(key, dtype, shape, &raw);
        }

        fn add_affine_2d_sb(
            &mut self,
            base: &str,
            out_f: usize,
            in_f: usize,
            bits: QuantBits,
            sb_dtype: &str,
        ) {
            let words = bits.packed_words(in_f);
            let groups = in_f / QUANT_GROUP;
            let sb_w = if sb_dtype == "F32" { 4 } else { 2 };
            self.add_zero_tensor(&format!("{base}.weight"), "U32", &[out_f, words], 4);
            self.add_zero_tensor(&format!("{base}.scales"), sb_dtype, &[out_f, groups], sb_w);
            self.add_zero_tensor(&format!("{base}.biases"), sb_dtype, &[out_f, groups], sb_w);
        }

        fn add_affine_3d(
            &mut self,
            base: &str,
            d0: usize,
            out_f: usize,
            in_f: usize,
            bits: QuantBits,
        ) {
            let words = bits.packed_words(in_f);
            let groups = in_f / QUANT_GROUP;
            self.add_zero_tensor(&format!("{base}.weight"), "U32", &[d0, out_f, words], 4);
            self.add_zero_tensor(&format!("{base}.scales"), "BF16", &[d0, out_f, groups], 2);
            self.add_zero_tensor(&format!("{base}.biases"), "BF16", &[d0, out_f, groups], 2);
        }

        fn write(&self, path: &Path) {
            let hdr_bytes = serde_json::to_vec(&self.entries).unwrap();
            let mut file = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(&hdr_bytes);
            file.extend_from_slice(&self.payload);
            std::fs::write(path, file).unwrap();
        }
    }

    fn mini_hy4_config() -> (String, Hy4Config) {
        let vision_cfg = json!({
            "model_type": "hy_v4_flash",
            "hidden_size": 64,
            "intermediate_size": 100,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "interpolate_mode": "bilinear",
            "rope_2d_theta": 10000.0,
            "perceive_pre_norm": true,
            "min_image_size": 512,
            "max_image_size": 2048
        });
        let mut text_cfg = json!({
            "model_type": "hy_v4_flash",
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "routed_expert_hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "swa_num_attention_heads": 4,
            "head_dim": 64,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "q_lora_rank": 64,
            "kv_lora_rank": 64,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "vocab_size": 128,
            "rms_norm_eps": 1e-5,
            "swa_pattern": [0, 0, 1],
            "layer_types": [
                "deepseek_sparse_attention",
                "deepseek_sparse_attention",
                "sliding_attention"
            ],
            "mlp_layer_types": ["dense", "sparse", "sparse"],
            "rope_parameters": {
                "sliding_attention": {"mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_theta": 10000.0},
                "deepseek_sparse_attention": {"mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_theta": 10000000.0}
            }
        });
        let extra = text_cfg.as_object_mut().unwrap();
        extra.insert("use_mla".into(), json!(true));
        extra.insert("use_dsa".into(), json!(true));
        extra.insert("use_compressed_indexer".into(), json!(true));
        extra.insert("index_n_heads".into(), json!(2));
        extra.insert("index_head_dim".into(), json!(64));
        extra.insert("index_topk".into(), json!(16));
        extra.insert("compressed_indexer_compress_ratio".into(), json!(4));
        extra.insert("gated_mla".into(), json!(true));
        extra.insert("learnable_sink".into(), json!(true));
        extra.insert("sandwich_norm".into(), json!(true));
        extra.insert("enable_ihc".into(), json!(true));
        extra.insert("hc_mult".into(), json!(4));
        extra.insert("engram_layer_ids".into(), json!([2]));
        extra.insert("engram_max_ngram_size".into(), json!(3));
        extra.insert("engram_n_embed_per_ngram".into(), json!(64));
        extra.insert("engram_n_head_per_ngram".into(), json!(4));
        extra.insert("n_routed_experts".into(), json!(4));
        extra.insert("num_experts_per_tok".into(), json!(2));
        extra.insert("n_shared_experts".into(), json!(1));
        extra.insert("swiglu_limit".into(), json!(10.0));
        extra.insert("routed_scaling_factor".into(), json!(3.998));
        extra.insert("moe_router_enable_expert_bias".into(), json!(true));

        let cfg_str = json!({
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "tie_word_embeddings": false,
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "vision_tower.embeddings.position_embedding": {"bits": 8, "group_size": 64, "mode": "affine"},
                "vision_tower.layers.0.self_attn.q_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
                "vision_tower.layers.0.self_attn.k_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
                "vision_tower.layers.0.self_attn.v_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
                "vision_tower.layers.0.self_attn.o_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
                "vision_tower.layers.0.mlp.dense_h_to_4h": {"bits": 8, "group_size": 64, "mode": "affine"}
            },
            "vision_config": vision_cfg,
            "text_config": text_cfg
        })
        .to_string();
        let cfg = Hy4Config::from_json(&cfg_str).unwrap();
        (cfg_str, cfg)
    }

    fn populate_layer(sb: &mut SyntheticShardBuilder, l: usize, cfg: &Hy4Config) {
        let p = format!("language_model.model.layers.{l}");
        let is_swa = cfg.text.is_swa_layer(l);
        let heads = cfg.text.layer_num_heads(l);
        sb.add_zero_tensor(&format!("{p}.input_layernorm.weight"), "BF16", &[64], 2);
        sb.add_zero_tensor(
            &format!("{p}.post_attention_layernorm.weight"),
            "BF16",
            &[64],
            2,
        );
        for hc in ["hc_attn_layer", "hc_mlp_layer"] {
            sb.add_zero_tensor(&format!("{p}.{hc}.hc_pre.hc_base"), "F32", &[8], 4);
            sb.add_zero_tensor(&format!("{p}.{hc}.hc_pre.hc_fn"), "F32", &[8, 256], 4);
            sb.add_zero_tensor(&format!("{p}.{hc}.hc_pre.hc_scale"), "F32", &[2], 4);
        }
        sb.add_affine_2d_sb(
            &format!("{p}.self_attn.q_a_proj"),
            64,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_zero_tensor(
            &format!("{p}.self_attn.q_a_layernorm.weight"),
            "BF16",
            &[64],
            2,
        );
        sb.add_affine_2d_sb(
            &format!("{p}.self_attn.q_b_proj"),
            heads * 128,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_affine_2d_sb(
            &format!("{p}.self_attn.kv_a_proj_with_mqa"),
            128,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_zero_tensor(
            &format!("{p}.self_attn.kv_a_layernorm.weight"),
            "BF16",
            &[64],
            2,
        );
        sb.add_affine_3d(
            &format!("{p}.self_attn.embed_q"),
            heads,
            64,
            64,
            QuantBits::Q4,
        );
        sb.add_affine_3d(
            &format!("{p}.self_attn.unembed_out"),
            heads,
            64,
            64,
            QuantBits::Q4,
        );
        sb.add_affine_2d_sb(
            &format!("{p}.self_attn.linear_gate"),
            heads * 64,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_affine_2d_sb(
            &format!("{p}.self_attn.o_proj"),
            64,
            heads * 64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_zero_tensor(
            &format!("{p}.self_attn.post_proj_norm.weight"),
            "BF16",
            &[64],
            2,
        );
        sb.add_zero_tensor(
            &format!("{p}.self_attn.learnable_sink_param"),
            "F32",
            &[heads],
            4,
        );

        if !is_swa {
            let idx_p = format!("{p}.self_attn.compressed_indexer");
            sb.add_affine_2d_sb(
                &format!("{idx_p}.query_projection"),
                128,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_2d_sb(
                &format!("{idx_p}.head_weight_projection"),
                2,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_2d_sb(
                &format!("{idx_p}.token_key_projection"),
                64,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_zero_tensor(&format!("{idx_p}.token_key_norm.weight"), "BF16", &[64], 2);
            // F32 scales & biases matching real Hy4 checkpoint!
            sb.add_affine_2d_sb(
                &format!("{idx_p}.key_gate_projection"),
                64,
                64,
                QuantBits::Q4,
                "F32",
            );
            sb.add_affine_2d_sb(
                &format!("{idx_p}.key_value_projection"),
                64,
                64,
                QuantBits::Q4,
                "F32",
            );
            sb.add_zero_tensor(&format!("{idx_p}.key_norm.weight"), "BF16", &[64], 2);
            sb.add_zero_tensor(&format!("{idx_p}.intra_group_ape"), "F32", &[4, 64], 4);
        }

        if l == 0 {
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.gate_proj"),
                128,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_2d_sb(&format!("{p}.mlp.up_proj"), 128, 64, QuantBits::Q4, "BF16");
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.down_proj"),
                64,
                128,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_zero_tensor(&format!("{p}.mlp.post_fc2_norm.weight"), "BF16", &[64], 2);
        } else {
            sb.add_zero_tensor(&format!("{p}.mlp.gate.weight"), "BF16", &[4, 64], 2);
            sb.add_zero_tensor(
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                "F32",
                &[4],
                4,
            );
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.routed_expert_down_proj"),
                64,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.routed_expert_up_proj"),
                64,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_3d(
                &format!("{p}.mlp.switch_mlp.gate_up_proj"),
                4,
                128,
                64,
                QuantBits::Q4,
            );
            sb.add_affine_3d(
                &format!("{p}.mlp.switch_mlp.down_proj"),
                4,
                64,
                64,
                QuantBits::Q4,
            );
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.shared_experts.gate_proj"),
                64,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.shared_experts.up_proj"),
                64,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_affine_2d_sb(
                &format!("{p}.mlp.shared_experts.down_proj"),
                64,
                64,
                QuantBits::Q4,
                "BF16",
            );
            sb.add_zero_tensor(
                &format!("{p}.mlp.combine_output_norm.weight"),
                "BF16",
                &[64],
                2,
            );
        }
    }

    #[test]
    fn maps_sharded_hy4_checkpoint_with_vision_engram_and_byte_accounting() {
        let (cfg_str, cfg) = mini_hy4_config();
        let dir = std::env::temp_dir().join(format!("genie-hy4-weights-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("engrams")).unwrap();
        std::fs::write(dir.join("config.json"), &cfg_str).unwrap();
        // External 1 MiB Engram table must NOT be counted in total_weight_bytes / non_expert_weight_bytes.
        let engram_manifest = json!({
            "version": 1,
            "source_root": "engrams",
            "cache_rows": 0,
            "tables": [{
                "layer": 1,
                "dim": 96,
                "weight": {"file": "table1.safetensors", "offset": 0, "dtype": "BF16", "shape": [1024, 96]}
            }]
        });
        std::fs::write(dir.join("engram-store.json"), engram_manifest.to_string()).unwrap();
        std::fs::write(
            dir.join("engrams/table1.safetensors"),
            vec![0u8; 1024 * 96 * 2],
        )
        .unwrap();

        let mut s1 = SyntheticShardBuilder::new();
        s1.add_affine_2d_sb(
            "language_model.model.embed_tokens",
            128,
            64,
            QuantBits::Q4,
            "BF16",
        );
        s1.add_zero_tensor("language_model.model.norm.weight", "BF16", &[64], 2);
        s1.add_affine_2d_sb("language_model.lm_head", 128, 64, QuantBits::Q4, "BF16");
        s1.add_zero_tensor("language_model.model.hc_head.hc_head_base", "F32", &[4], 4);
        s1.add_zero_tensor(
            "language_model.model.hc_head.hc_head_fn",
            "F32",
            &[4, 256],
            4,
        );
        s1.add_zero_tensor("language_model.model.hc_head.hc_head_scale", "F32", &[1], 4);
        s1.add_bytes(
            "language_model.model.engram_lookup_table",
            "I32",
            &[4],
            &[0i32, 1, 2, 3]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        populate_layer(&mut s1, 0, &cfg);
        populate_layer(&mut s1, 1, &cfg);
        // Engram layer placed at 0-indexed layer 1 when config says engram_layer_ids=[2].
        let ep = "language_model.model.layers.1.engram_layer";
        for h in 0..4 {
            s1.add_affine_2d_sb(
                &format!("{ep}.key_projs.{h}"),
                64,
                128,
                QuantBits::Q4,
                "BF16",
            );
            s1.add_zero_tensor(&format!("{ep}.norm_key.{h}.weight"), "BF16", &[64], 2);
            s1.add_zero_tensor(&format!("{ep}.norm_query.{h}.weight"), "BF16", &[64], 2);
            s1.add_zero_tensor(&format!("{ep}.unified_per_hc_scales.{h}"), "BF16", &[64], 2);
        }
        s1.add_affine_2d_sb(&format!("{ep}.value_proj"), 64, 128, QuantBits::Q4, "BF16");
        for head in 0..8 {
            s1.add_zero_tensor(
                &format!("{ep}.lookup_per_head_norms.{head}.weight"),
                "BF16",
                &[16],
                2,
            );
        }
        s1.add_zero_tensor(&format!("{ep}.unified_pre_gamma"), "BF16", &[64], 2);
        s1.write(&dir.join("model-00001-of-00002.safetensors"));

        let mut s2 = SyntheticShardBuilder::new();
        populate_layer(&mut s2, 2, &cfg);
        s2.add_zero_tensor(
            "vision_tower.embeddings.patch_embedding.weight",
            "BF16",
            &[64, 16, 16, 3],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.embeddings.patch_embedding.bias",
            "BF16",
            &[64],
            2,
        );
        s2.add_affine_2d_sb(
            "vision_tower.embeddings.position_embedding",
            16,
            64,
            QuantBits::Q8,
            "BF16",
        );
        s2.add_zero_tensor(
            "vision_tower.layers.0.input_layernorm.weight",
            "BF16",
            &[64],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.layers.0.input_layernorm.bias",
            "BF16",
            &[64],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.layers.0.post_attention_layernorm.weight",
            "BF16",
            &[64],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.layers.0.post_attention_layernorm.bias",
            "BF16",
            &[64],
            2,
        );
        for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            s2.add_affine_2d_sb(
                &format!("vision_tower.layers.0.self_attn.{p}"),
                64,
                64,
                QuantBits::Q8,
                "BF16",
            );
            s2.add_zero_tensor(
                &format!("vision_tower.layers.0.self_attn.{p}.bias"),
                "BF16",
                &[64],
                2,
            );
        }
        s2.add_affine_2d_sb(
            "vision_tower.layers.0.mlp.dense_h_to_4h",
            100,
            64,
            QuantBits::Q8,
            "BF16",
        );
        s2.add_zero_tensor(
            "vision_tower.layers.0.mlp.dense_h_to_4h.bias",
            "BF16",
            &[100],
            2,
        );
        // Non-64-aligned down-proj stays BF16!
        s2.add_zero_tensor(
            "vision_tower.layers.0.mlp.dense_4h_to_h.weight",
            "BF16",
            &[64, 100],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.layers.0.mlp.dense_4h_to_h.bias",
            "BF16",
            &[64],
            2,
        );
        s2.add_zero_tensor("vision_tower.perceive.norm.weight", "BF16", &[64], 2);
        s2.add_zero_tensor(
            "vision_tower.perceive.proj.layers.0.weight",
            "BF16",
            &[256, 2, 2, 64],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.perceive.proj.layers.0.bias",
            "BF16",
            &[256],
            2,
        );
        s2.add_zero_tensor(
            "vision_tower.perceive.proj.layers.2.weight",
            "BF16",
            &[64, 1, 1, 256],
            2,
        );
        s2.add_zero_tensor("vision_tower.perceive.proj.layers.2.bias", "BF16", &[64], 2);
        s2.add_zero_tensor("vision_tower.perceive.image_newline", "BF16", &[64], 2);
        s2.write(&dir.join("model-00002-of-00002.safetensors"));

        let weights =
            Hy4Weights::open(&dir).expect("sharded Hy4 checkpoint opens without index json");
        let mapped = weights
            .map_architecture(&cfg)
            .expect("full architecture maps");
        assert_eq!(mapped.layers.len(), 3);
        assert!(mapped.layers[0].self_attn.compressed_indexer.is_some());
        assert!(mapped.layers[2].self_attn.compressed_indexer.is_none());
        assert!(mapped.layers[1].engram.is_some());
        assert_eq!(
            weights
                .read_i32(mapped.engram_lookup_table.as_ref().unwrap())
                .unwrap(),
            vec![0, 1, 2, 3]
        );
        assert!(mapped.vision.is_some());

        // Zero-copy mmap verification.
        let shards = weights.map_shards();
        assert_eq!(shards.len(), 2);
        assert!(shards
            .iter()
            .all(|s| s.as_ref().is_some_and(|m| !m.as_slice().is_empty())));

        // Byte accounting strictly separates routed experts, vision, and NVMe engram tables.
        let idx = weights.build_expert_disk_index(&cfg).unwrap();
        assert!(idx.layers[0].is_none());
        assert!(idx.layers[1].is_some());
        assert!(idx.layers[2].is_some());
        let routed = weights.total_routed_expert_bytes(&cfg).unwrap();
        let non_expert = weights.non_expert_weight_bytes(&cfg).unwrap();
        let vision = weights.vision_weight_bytes();
        let engram_disk = weights.engram_disk_bytes().unwrap();
        assert_eq!(routed + non_expert, weights.total_weight_bytes());
        assert!(vision > 0 && vision < non_expert);
        assert_eq!(engram_disk, 1024 * 96 * 2);
        // Check expert span bounds and OOB rejection.
        let l1 = idx.layers[1].as_ref().unwrap();
        assert!(l1.expert_w13(0).is_ok());
        assert!(l1.expert_w2(3).is_ok());
        assert!(matches!(
            l1.expert_w13(4),
            Err(WeightsError::IndexOutOfBounds { .. })
        ));

        // Verify F32 scales/biases dequantization works cleanly.
        let key_gate = &mapped.layers[0]
            .self_attn
            .compressed_indexer
            .as_ref()
            .unwrap()
            .key_gate_projection;
        assert_eq!(weights.read_linear_2d_f32(key_gate).unwrap().len(), 64 * 64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn maps_dfly2_weights_with_optional_confidence_head() {
        let dfly_cfg = Dfly2Config::from_json(
            &json!({
                "block_size": 6,
                "enable_hidden_correction": true,
                "hidden_size": 64,
                "index_compress_ratio": 4,
                "index_group_topk": 16,
                "index_head_dim": 64,
                "index_num_heads": 2,
                "intermediate_size": 128,
                "kv_lora_rank": 64,
                "mask_token_id": 120009,
                "model_type": "hy_v4_flash_dfly",
                "mrope_interleaved": true,
                "mrope_section": [12, 10, 10],
                "mtp_fusion": "slot0",
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "num_target_layers": 4,
                "q_lora_rank": 64,
                "qk_nope_head_dim": 64,
                "qk_rope_head_dim": 64,
                "quantization_config": {"group_size": 64},
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000000.0,
                "target_index_layer": [3],
                "target_index_topk": 16,
                "target_kv_layers": [3],
                "target_layer_ids": [2, 4],
                "text_config": {"v_head_dim": 64, "vocab_size": 128}
            })
            .to_string(),
        )
        .unwrap();

        let dir = std::env::temp_dir().join(format!("genie-hy4-dfly-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"quantization_config":{"group_size":64}}"#,
        )
        .unwrap();

        let mut sb = SyntheticShardBuilder::new();
        sb.add_affine_2d_sb("mtp_fusion.eh_proj", 64, 128, QuantBits::Q4, "BF16");
        sb.add_zero_tensor("mtp_fusion.enorm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("mtp_fusion.hnorm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("mtp_fusion.gate", "BF16", &[64], 2);
        sb.add_zero_tensor("hidden_correction.embed_norm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("hidden_correction.hidden_norm.weight", "BF16", &[64], 2);
        sb.add_affine_2d_sb(
            "hidden_correction.gate_proj",
            64,
            128,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_affine_2d_sb("hidden_correction.up_proj", 64, 128, QuantBits::Q4, "BF16");
        sb.add_affine_2d_sb("hidden_correction.down_proj", 64, 64, QuantBits::Q4, "BF16");
        sb.add_zero_tensor("final_norm.weight", "BF16", &[64], 2);

        sb.add_zero_tensor("layers.0.input_layernorm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("layers.0.post_attention_layernorm.weight", "BF16", &[64], 2);
        sb.add_affine_2d_sb("layers.0.self_attn.q_a_proj", 64, 64, QuantBits::Q4, "BF16");
        sb.add_zero_tensor("layers.0.self_attn.q_a_layernorm.weight", "BF16", &[64], 2);
        sb.add_affine_2d_sb(
            "layers.0.self_attn.q_b_proj",
            256,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_affine_2d_sb(
            "layers.0.self_attn.kv_a_proj_with_mqa",
            128,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_zero_tensor("layers.0.self_attn.kv_a_layernorm.weight", "BF16", &[64], 2);
        sb.add_affine_3d("layers.0.self_attn.embed_q", 2, 64, 64, QuantBits::Q4);
        sb.add_affine_3d("layers.0.self_attn.unembed_out", 2, 64, 64, QuantBits::Q4);
        sb.add_affine_2d_sb(
            "layers.0.self_attn.linear_gate",
            128,
            64,
            QuantBits::Q4,
            "BF16",
        );
        sb.add_affine_2d_sb("layers.0.self_attn.o_proj", 64, 128, QuantBits::Q4, "BF16");
        sb.add_zero_tensor("layers.0.self_attn.post_proj_norm.weight", "BF16", &[64], 2);
        sb.add_zero_tensor("layers.0.self_attn.learnable_sink_param", "BF16", &[2], 2);
        sb.add_affine_2d_sb("layers.0.mlp.gate_proj", 128, 64, QuantBits::Q4, "BF16");
        sb.add_affine_2d_sb("layers.0.mlp.up_proj", 128, 64, QuantBits::Q4, "BF16");
        sb.add_affine_2d_sb("layers.0.mlp.down_proj", 64, 128, QuantBits::Q4, "BF16");
        sb.write(&dir.join("model.safetensors"));

        let dfly = Dfly2Weights::open(&dir).expect("dfly opens");
        let mapped = dfly.map_architecture(&dfly_cfg).expect("dfly maps");
        assert!(mapped.confidence_head.is_none());
        assert_eq!(mapped.layers.len(), 1);
        assert!(dfly.total_weight_bytes() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dequantizes_q4_bf16_and_q8_f32_and_rejects_corrupt_modules() {
        // 1. Numerical dequantization parity: value = q * scale + bias.
        // Q4G64: 64 codes = 32 bytes (8 U32 words); code 0x5 = 5 everywhere.
        let packed_q4 = vec![0x55u8; 32];
        let bf16_scale = 0x3F00u16.to_le_bytes(); // 0.5 in BF16
        let bf16_bias = 0x4000u16.to_le_bytes(); // 2.0 in BF16
        let vals_q4 = dequantize_affine_block(
            QuantBits::Q4,
            Dtype::Bf16,
            &packed_q4,
            &bf16_scale,
            &bf16_bias,
            1,
            64,
        )
        .unwrap();
        assert_eq!(vals_q4.len(), 64);
        assert!(vals_q4.iter().all(|&v| (v - 4.5).abs() < 1e-6));

        // Q8G64 with F32 scales/biases (used by compressed_indexer.key_{gate,value}_projection).
        let packed_q8 = vec![10u8; 64];
        let f32_scale = 0.25f32.to_le_bytes();
        let f32_bias = (-1.5f32).to_le_bytes();
        let vals_q8 = dequantize_affine_block(
            QuantBits::Q8,
            Dtype::F32,
            &packed_q8,
            &f32_scale,
            &f32_bias,
            1,
            64,
        )
        .unwrap();
        assert!(vals_q8.iter().all(|&v| (v - 1.0).abs() < 1e-6));

        // 2. Reject missing scales (`IncompleteModule`) and missing tensors (`MissingTensor`).
        let dir = std::env::temp_dir().join(format!("genie-hy4-bad-mod-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut sb = SyntheticShardBuilder::new();
        sb.add_zero_tensor(
            "language_model.model.embed_tokens.weight",
            "U32",
            &[128, 8],
            4,
        );
        sb.write(&dir.join("model.safetensors"));
        let w = Hy4Weights::open(&dir).unwrap();
        let (_, cfg) = mini_hy4_config();
        assert!(matches!(
            w.map_architecture(&cfg),
            Err(WeightsError::IncompleteModule { missing, .. }) if missing == "scales"
        ));
        let _ = std::fs::remove_dir_all(&dir);

        // 3. Reject overlapping tensor data_offsets inside a shard.
        let overlap_dir =
            std::env::temp_dir().join(format!("genie-hy4-overlap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&overlap_dir);
        std::fs::create_dir_all(&overlap_dir).unwrap();
        let header = serde_json::json!({
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}
        })
        .to_string();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&[0u8; 24]);
        std::fs::write(overlap_dir.join("model.safetensors"), raw).unwrap();
        assert!(matches!(
            Hy4Weights::open(&overlap_dir),
            Err(WeightsError::CorruptSpan { .. })
        ));
        let _ = std::fs::remove_dir_all(&overlap_dir);
    }
}
