//! Model-agnostic GPU slot residency pools, shared split-expert staging,
//! double-buffered wave scratch, and `MTLSharedEvent` epoch fences for
//! streamed Mixture-of-Experts execution.

use mtl::prelude::{ProtocolObject, Retained};
use mtl::MTLSharedEvent;

use crate::io::IoWaitFence;
use crate::nn::loop_ops::MoeExpertWeights;
pub use crate::nn::loop_ops::{
    MOE_INTERLEAVE_W13_SLOTS_KERNEL, MOE_SCATTER_WAVE_Y_BF16_KERNEL, MOE_SCATTER_WAVE_Y_F32_KERNEL,
};
use crate::nn::{Buffer, Device, Encoder, GpuError};

/// Sentinel slot ID marking an out-of-wave or non-resident MoE assignment.
pub const SLOT_ABSENT: u32 = u32::MAX;

/// Per-expert byte-stride layout and storage format for one MoE layer's slot pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeSlotPrecision {
    /// Group-64 affine quantized experts (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`).
    Affine {
        bits: u32,
        w13_packed_stride: usize,
        w13_sb_stride: usize,
        w2_packed_stride: usize,
        w2_sb_stride: usize,
    },
    /// Dense `BF16` experts.
    Bf16 { w13_stride: usize, w2_stride: usize },
    /// Dense `FP32` experts.
    F32 { w13_stride: usize, w2_stride: usize },
}

impl MoeSlotPrecision {
    /// Compute [`MoeSlotPrecision::Affine`] strides from `(bits, hidden_size, intermediate_size)`.
    pub fn from_affine_geometry(
        bits: u32,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, GpuError> {
        if hidden_size == 0
            || intermediate_size == 0
            || !hidden_size.is_multiple_of(64)
            || !intermediate_size.is_multiple_of(64)
        {
            return Err(GpuError::Encode(format!(
                "affine MoE slot geometry requires non-zero 64-aligned hidden_size ({hidden_size}) and intermediate_size ({intermediate_size})"
            )));
        }
        let group_bytes = match bits {
            4 => 32usize,
            5 => 40usize,
            6 => 48usize,
            8 => 64usize,
            _ => {
                return Err(GpuError::Encode(format!(
                    "unsupported affine MoE bit width {bits}"
                )))
            }
        };
        let overflow = || GpuError::Encode("affine MoE slot stride overflow".into());
        let w13_rows = intermediate_size.checked_mul(2).ok_or_else(overflow)?;
        let w13_groups = hidden_size / 64;
        let w2_groups = intermediate_size / 64;
        let w13_packed_stride = w13_rows
            .checked_mul(w13_groups)
            .and_then(|n| n.checked_mul(group_bytes))
            .ok_or_else(overflow)?;
        let w13_sb_stride = w13_rows
            .checked_mul(w13_groups)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        let w2_packed_stride = hidden_size
            .checked_mul(w2_groups)
            .and_then(|n| n.checked_mul(group_bytes))
            .ok_or_else(overflow)?;
        let w2_sb_stride = hidden_size
            .checked_mul(w2_groups)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        Ok(Self::Affine {
            bits,
            w13_packed_stride,
            w13_sb_stride,
            w2_packed_stride,
            w2_sb_stride,
        })
    }

    /// Compute [`MoeSlotPrecision::Bf16`] strides from `(hidden_size, intermediate_size)`.
    pub fn from_bf16_geometry(
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, GpuError> {
        if hidden_size == 0 || intermediate_size == 0 {
            return Err(GpuError::Encode(
                "BF16 MoE slot geometry requires non-zero dimensions".into(),
            ));
        }
        let overflow = || GpuError::Encode("BF16 MoE slot stride overflow".into());
        let w2_stride = hidden_size
            .checked_mul(intermediate_size)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(overflow)?;
        let w13_stride = w2_stride.checked_mul(2).ok_or_else(overflow)?;
        Ok(Self::Bf16 {
            w13_stride,
            w2_stride,
        })
    }

    /// Compute [`MoeSlotPrecision::F32`] strides from `(hidden_size, intermediate_size)`.
    pub fn from_f32_geometry(
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, GpuError> {
        if hidden_size == 0 || intermediate_size == 0 {
            return Err(GpuError::Encode(
                "FP32 MoE slot geometry requires non-zero dimensions".into(),
            ));
        }
        let overflow = || GpuError::Encode("FP32 MoE slot stride overflow".into());
        let w2_stride = hidden_size
            .checked_mul(intermediate_size)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;
        let w13_stride = w2_stride.checked_mul(2).ok_or_else(overflow)?;
        Ok(Self::F32 {
            w13_stride,
            w2_stride,
        })
    }

    /// Total resident GPU bytes occupied by one routed expert (`w13 + w2`).
    pub fn bytes_per_expert(&self) -> Result<usize, GpuError> {
        self.validate()?;
        let overflow = || GpuError::Encode("MoE bytes_per_expert overflow".into());
        match *self {
            Self::Affine {
                w13_packed_stride,
                w13_sb_stride,
                w2_packed_stride,
                w2_sb_stride,
                ..
            } => w13_sb_stride
                .checked_mul(2)
                .and_then(|s| s.checked_add(w13_packed_stride))
                .and_then(|w13| {
                    w2_sb_stride
                        .checked_mul(2)
                        .and_then(|s2| s2.checked_add(w2_packed_stride))
                        .and_then(|w2| w13.checked_add(w2))
                })
                .ok_or_else(overflow),
            Self::Bf16 {
                w13_stride,
                w2_stride,
            }
            | Self::F32 {
                w13_stride,
                w2_stride,
            } => w13_stride.checked_add(w2_stride).ok_or_else(overflow),
        }
    }

    /// Validate bit width and 2-byte alignment of all expert strides.
    pub fn validate(&self) -> Result<(), GpuError> {
        match *self {
            Self::Affine {
                bits,
                w13_packed_stride,
                w13_sb_stride,
                w2_packed_stride,
                w2_sb_stride,
            } => {
                if !matches!(bits, 4 | 5 | 6 | 8) {
                    return Err(GpuError::Encode(format!(
                        "unsupported affine MoE bit width {bits}"
                    )));
                }
                if w13_packed_stride == 0
                    || w13_sb_stride == 0
                    || w2_packed_stride == 0
                    || w2_sb_stride == 0
                    || !w13_packed_stride.is_multiple_of(4)
                    || !w2_packed_stride.is_multiple_of(4)
                    || !w13_sb_stride.is_multiple_of(2)
                    || !w2_sb_stride.is_multiple_of(2)
                {
                    return Err(GpuError::Encode(
                        "invalid or misaligned affine MoE slot strides".into(),
                    ));
                }
            }
            Self::Bf16 {
                w13_stride,
                w2_stride,
            } => {
                if w13_stride == 0
                    || w2_stride == 0
                    || !w13_stride.is_multiple_of(2)
                    || !w2_stride.is_multiple_of(2)
                {
                    return Err(GpuError::Encode(
                        "invalid or misaligned BF16 MoE slot strides".into(),
                    ));
                }
            }
            Self::F32 {
                w13_stride,
                w2_stride,
            } => {
                if w13_stride == 0
                    || w2_stride == 0
                    || !w13_stride.is_multiple_of(4)
                    || !w2_stride.is_multiple_of(4)
                {
                    return Err(GpuError::Encode(
                        "invalid or misaligned FP32 MoE slot strides".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Byte offsets and lengths of a single slot inside one [`MoeLayerSlotPool`] projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeSlotOffsets {
    /// Affine quantized slot byte offsets (`packed`, `scales`, `biases`).
    Affine {
        packed_offset: usize,
        packed_bytes: usize,
        scales_offset: usize,
        scales_bytes: usize,
        biases_offset: usize,
        biases_bytes: usize,
    },
    /// Dense (`BF16` or `FP32`) slot byte offset (`weight`).
    Dense {
        weight_offset: usize,
        weight_bytes: usize,
    },
}

/// Borrowed destination [`Buffer`]s and byte offsets for DMA into one slot of a [`MoeLayerSlotPool`].
#[derive(Clone, Copy)]
pub enum MoeSlotWriteTarget<'a> {
    /// Affine quantized destination buffers and slot byte offsets.
    Affine {
        bits: u32,
        packed: &'a Buffer,
        packed_offset: usize,
        packed_bytes: usize,
        scales: &'a Buffer,
        scales_offset: usize,
        scales_bytes: usize,
        biases: &'a Buffer,
        biases_offset: usize,
        biases_bytes: usize,
    },
    /// Dense (`BF16` or `FP32`) destination buffer and slot byte offset.
    Dense {
        weight: &'a Buffer,
        weight_offset: usize,
        weight_bytes: usize,
    },
}

enum MoePoolStorage {
    Affine {
        bits: u32,
        w13_packed: Buffer,
        w13_scales: Buffer,
        w13_biases: Buffer,
        w2_packed: Buffer,
        w2_scales: Buffer,
        w2_biases: Buffer,
    },
    Bf16 {
        w13_weight: Buffer,
        w2_weight: Buffer,
    },
    F32 {
        w13_weight: Buffer,
        w2_weight: Buffer,
    },
}

/// Persistent bounded GPU slot buffers (`[slot_count, ...]`) for one MoE layer's `w13` and `w2`.
///
/// Allocated with [`Device::buffer`] so resident keep-alive tracks persistent slot-pool base
/// buffers. Imposes no 256-expert cap on `slot_count`.
pub struct MoeLayerSlotPool {
    slot_count: usize,
    precision: MoeSlotPrecision,
    resident_bytes: usize,
    storage: MoePoolStorage,
}

impl MoeLayerSlotPool {
    /// Allocate persistent `[slot_count, ...]` `w13` and `w2` buffers on `device`.
    pub fn allocate(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
    ) -> Result<Self, GpuError> {
        if slot_count == 0 || matches!(u32::try_from(slot_count), Err(_) | Ok(SLOT_ABSENT)) {
            return Err(GpuError::Encode(format!(
                "MoeLayerSlotPool slot_count ({slot_count}) must be in 1..{}",
                SLOT_ABSENT
            )));
        }
        let per_expert = precision.bytes_per_expert()?;
        let overflow = || GpuError::Encode("MoeLayerSlotPool byte size overflow".into());
        let resident_bytes = slot_count.checked_mul(per_expert).ok_or_else(overflow)?;
        let storage = match precision {
            MoeSlotPrecision::Affine {
                bits,
                w13_packed_stride,
                w13_sb_stride,
                w2_packed_stride,
                w2_sb_stride,
            } => MoePoolStorage::Affine {
                bits,
                w13_packed: device.buffer(
                    slot_count
                        .checked_mul(w13_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w13_scales: device
                    .buffer(slot_count.checked_mul(w13_sb_stride).ok_or_else(overflow)?)?,
                w13_biases: device
                    .buffer(slot_count.checked_mul(w13_sb_stride).ok_or_else(overflow)?)?,
                w2_packed: device.buffer(
                    slot_count
                        .checked_mul(w2_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_scales: device
                    .buffer(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
                w2_biases: device
                    .buffer(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
            },
            MoeSlotPrecision::Bf16 {
                w13_stride,
                w2_stride,
            } => MoePoolStorage::Bf16 {
                w13_weight: device
                    .buffer(slot_count.checked_mul(w13_stride).ok_or_else(overflow)?)?,
                w2_weight: device
                    .buffer(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
            },
            MoeSlotPrecision::F32 {
                w13_stride,
                w2_stride,
            } => MoePoolStorage::F32 {
                w13_weight: device
                    .buffer(slot_count.checked_mul(w13_stride).ok_or_else(overflow)?)?,
                w2_weight: device
                    .buffer(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
            },
        };
        Ok(Self {
            slot_count,
            precision,
            resident_bytes,
            storage,
        })
    }

    /// Number of expert slots in this layer pool.
    pub const fn slot_count(&self) -> usize {
        self.slot_count
    }

    /// Slot storage format and per-expert byte strides.
    pub const fn precision(&self) -> MoeSlotPrecision {
        self.precision
    }

    /// Total GPU memory allocated across all `w13` and `w2` slot buffers in bytes.
    pub const fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Borrow stacked `[slot_count, ...]` `w13` expert weights for MoE GEMV/GEMM dispatch.
    pub fn w13_view(&self) -> MoeExpertWeights<'_> {
        match &self.storage {
            MoePoolStorage::Affine {
                bits,
                w13_packed,
                w13_scales,
                w13_biases,
                ..
            } => MoeExpertWeights::Affine {
                bits: *bits,
                packed: w13_packed,
                scales: w13_scales,
                biases: w13_biases,
            },
            MoePoolStorage::Bf16 { w13_weight, .. } => {
                MoeExpertWeights::Bf16 { weight: w13_weight }
            }
            MoePoolStorage::F32 { w13_weight, .. } => MoeExpertWeights::F32 { weight: w13_weight },
        }
    }

    /// Borrow stacked `[slot_count, ...]` `w2` expert weights for MoE GEMV/GEMM dispatch.
    pub fn w2_view(&self) -> MoeExpertWeights<'_> {
        match &self.storage {
            MoePoolStorage::Affine {
                bits,
                w2_packed,
                w2_scales,
                w2_biases,
                ..
            } => MoeExpertWeights::Affine {
                bits: *bits,
                packed: w2_packed,
                scales: w2_scales,
                biases: w2_biases,
            },
            MoePoolStorage::Bf16 { w2_weight, .. } => MoeExpertWeights::Bf16 { weight: w2_weight },
            MoePoolStorage::F32 { w2_weight, .. } => MoeExpertWeights::F32 { weight: w2_weight },
        }
    }

    /// Byte offsets for `slot` inside `w13`.
    pub fn w13_slot_offsets(&self, slot: usize) -> Result<MoeSlotOffsets, GpuError> {
        if slot >= self.slot_count {
            return Err(GpuError::Encode(format!(
                "w13 slot {slot} out of bounds for slot_count {}",
                self.slot_count
            )));
        }
        match self.precision {
            MoeSlotPrecision::Affine {
                w13_packed_stride,
                w13_sb_stride,
                ..
            } => Ok(MoeSlotOffsets::Affine {
                packed_offset: slot * w13_packed_stride,
                packed_bytes: w13_packed_stride,
                scales_offset: slot * w13_sb_stride,
                scales_bytes: w13_sb_stride,
                biases_offset: slot * w13_sb_stride,
                biases_bytes: w13_sb_stride,
            }),
            MoeSlotPrecision::Bf16 { w13_stride, .. }
            | MoeSlotPrecision::F32 { w13_stride, .. } => Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * w13_stride,
                weight_bytes: w13_stride,
            }),
        }
    }

    /// Byte offsets for `slot` inside `w2`.
    pub fn w2_slot_offsets(&self, slot: usize) -> Result<MoeSlotOffsets, GpuError> {
        if slot >= self.slot_count {
            return Err(GpuError::Encode(format!(
                "w2 slot {slot} out of bounds for slot_count {}",
                self.slot_count
            )));
        }
        match self.precision {
            MoeSlotPrecision::Affine {
                w2_packed_stride,
                w2_sb_stride,
                ..
            } => Ok(MoeSlotOffsets::Affine {
                packed_offset: slot * w2_packed_stride,
                packed_bytes: w2_packed_stride,
                scales_offset: slot * w2_sb_stride,
                scales_bytes: w2_sb_stride,
                biases_offset: slot * w2_sb_stride,
                biases_bytes: w2_sb_stride,
            }),
            MoeSlotPrecision::Bf16 { w2_stride, .. } | MoeSlotPrecision::F32 { w2_stride, .. } => {
                Ok(MoeSlotOffsets::Dense {
                    weight_offset: slot * w2_stride,
                    weight_bytes: w2_stride,
                })
            }
        }
    }

    /// Borrowed destination [`Buffer`]s and byte offsets for DMA into `w13[slot]`.
    pub fn w13_slot_target(&self, slot: usize) -> Result<MoeSlotWriteTarget<'_>, GpuError> {
        let offsets = self.w13_slot_offsets(slot)?;
        match (&self.storage, offsets) {
            (
                MoePoolStorage::Affine {
                    bits,
                    w13_packed,
                    w13_scales,
                    w13_biases,
                    ..
                },
                MoeSlotOffsets::Affine {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                    biases_offset,
                    biases_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Affine {
                bits: *bits,
                packed: w13_packed,
                packed_offset,
                packed_bytes,
                scales: w13_scales,
                scales_offset,
                scales_bytes,
                biases: w13_biases,
                biases_offset,
                biases_bytes,
            }),
            (
                MoePoolStorage::Bf16 { w13_weight, .. } | MoePoolStorage::F32 { w13_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Dense {
                weight: w13_weight,
                weight_offset,
                weight_bytes,
            }),
            _ => unreachable!("precision matches storage"),
        }
    }

    /// Borrowed destination [`Buffer`]s and byte offsets for DMA into `w2[slot]`.
    pub fn w2_slot_target(&self, slot: usize) -> Result<MoeSlotWriteTarget<'_>, GpuError> {
        let offsets = self.w2_slot_offsets(slot)?;
        match (&self.storage, offsets) {
            (
                MoePoolStorage::Affine {
                    bits,
                    w2_packed,
                    w2_scales,
                    w2_biases,
                    ..
                },
                MoeSlotOffsets::Affine {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                    biases_offset,
                    biases_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Affine {
                bits: *bits,
                packed: w2_packed,
                packed_offset,
                packed_bytes,
                scales: w2_scales,
                scales_offset,
                scales_bytes,
                biases: w2_biases,
                biases_offset,
                biases_bytes,
            }),
            (
                MoePoolStorage::Bf16 { w2_weight, .. } | MoePoolStorage::F32 { w2_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Dense {
                weight: w2_weight,
                weight_offset,
                weight_bytes,
            }),
            _ => unreachable!("precision matches storage"),
        }
    }

    /// Underlying `w13` packed buffer when affine.
    pub fn w13_packed_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w13_packed, .. } => Some(w13_packed),
            _ => None,
        }
    }

    /// Underlying `w13` scales buffer when affine.
    pub fn w13_scales_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w13_scales, .. } => Some(w13_scales),
            _ => None,
        }
    }

    /// Underlying `w13` biases buffer when affine.
    pub fn w13_biases_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w13_biases, .. } => Some(w13_biases),
            _ => None,
        }
    }

    /// Underlying `w13` dense weight buffer when `Bf16` or `F32`.
    pub fn w13_weight_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Bf16 { w13_weight, .. } | MoePoolStorage::F32 { w13_weight, .. } => {
                Some(w13_weight)
            }
            MoePoolStorage::Affine { .. } => None,
        }
    }

    /// Underlying `w2` packed buffer when affine.
    pub fn w2_packed_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w2_packed, .. } => Some(w2_packed),
            _ => None,
        }
    }

    /// Underlying `w2` scales buffer when affine.
    pub fn w2_scales_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w2_scales, .. } => Some(w2_scales),
            _ => None,
        }
    }

    /// Underlying `w2` biases buffer when affine.
    pub fn w2_biases_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w2_biases, .. } => Some(w2_biases),
            _ => None,
        }
    }

    /// Underlying `w2` dense weight buffer when `Bf16` or `F32`.
    pub fn w2_weight_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Bf16 { w2_weight, .. } | MoePoolStorage::F32 { w2_weight, .. } => {
                Some(w2_weight)
            }
            MoePoolStorage::Affine { .. } => None,
        }
    }

    /// Write fused `w13` bytes into `slot` on host (for tests or host-side fallbacks).
    pub fn write_w13_slot_bytes(
        &mut self,
        slot: usize,
        packed_or_weight: &[u8],
        scales_and_biases: Option<(&[u8], &[u8])>,
    ) -> Result<(), GpuError> {
        let offsets = self.w13_slot_offsets(slot)?;
        match (&mut self.storage, offsets, scales_and_biases) {
            (
                MoePoolStorage::Affine {
                    w13_packed,
                    w13_scales,
                    w13_biases,
                    ..
                },
                MoeSlotOffsets::Affine {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                    biases_offset,
                    biases_bytes,
                },
                Some((scales, biases)),
            ) => {
                if packed_or_weight.len() != packed_bytes
                    || scales.len() != scales_bytes
                    || biases.len() != biases_bytes
                {
                    return Err(GpuError::Encode(
                        "w13 affine slot byte length mismatch".into(),
                    ));
                }
                w13_packed.write_range(packed_offset, packed_or_weight)?;
                w13_scales.write_range(scales_offset, scales)?;
                w13_biases.write_range(biases_offset, biases)
            }
            (
                MoePoolStorage::Bf16 { w13_weight, .. } | MoePoolStorage::F32 { w13_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() != weight_bytes {
                    return Err(GpuError::Encode(
                        "w13 dense slot byte length mismatch".into(),
                    ));
                }
                w13_weight.write_range(weight_offset, packed_or_weight)
            }
            _ => Err(GpuError::Encode(
                "write_w13_slot_bytes format mismatch".into(),
            )),
        }
    }

    /// Write `w2` bytes into `slot` on host (for tests or host-side fallbacks).
    pub fn write_w2_slot_bytes(
        &mut self,
        slot: usize,
        packed_or_weight: &[u8],
        scales_and_biases: Option<(&[u8], &[u8])>,
    ) -> Result<(), GpuError> {
        let offsets = self.w2_slot_offsets(slot)?;
        match (&mut self.storage, offsets, scales_and_biases) {
            (
                MoePoolStorage::Affine {
                    w2_packed,
                    w2_scales,
                    w2_biases,
                    ..
                },
                MoeSlotOffsets::Affine {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                    biases_offset,
                    biases_bytes,
                },
                Some((scales, biases)),
            ) => {
                if packed_or_weight.len() != packed_bytes
                    || scales.len() != scales_bytes
                    || biases.len() != biases_bytes
                {
                    return Err(GpuError::Encode(
                        "w2 affine slot byte length mismatch".into(),
                    ));
                }
                w2_packed.write_range(packed_offset, packed_or_weight)?;
                w2_scales.write_range(scales_offset, scales)?;
                w2_biases.write_range(biases_offset, biases)
            }
            (
                MoePoolStorage::Bf16 { w2_weight, .. } | MoePoolStorage::F32 { w2_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() != weight_bytes {
                    return Err(GpuError::Encode(
                        "w2 dense slot byte length mismatch".into(),
                    ));
                }
                w2_weight.write_range(weight_offset, packed_or_weight)
            }
            _ => Err(GpuError::Encode(
                "write_w2_slot_bytes format mismatch".into(),
            )),
        }
    }
}

/// Byte offsets inside [`MoeSplitStagingBuffer::staging_buffer`] for staging expert `i` of `count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeSplitExpertOffsets {
    /// Affine split `gate` + `up` staging offsets (`packed`, `scales`, `biases`).
    Affine {
        gate_packed_offset: usize,
        up_packed_offset: usize,
        packed_bytes: usize,
        gate_scales_offset: usize,
        up_scales_offset: usize,
        gate_biases_offset: usize,
        up_biases_offset: usize,
        sb_bytes: usize,
    },
    /// Dense (`BF16` or `FP32`) split `gate` + `up` staging offsets (`weight`).
    Dense {
        gate_weight_offset: usize,
        up_weight_offset: usize,
        weight_bytes: usize,
    },
}

/// Shared cross-layer GPU staging buffer (`device.buffer_untracked`) for interleaving up to
/// `capacity_experts` (`K_stage`) split `gate_proj` + `up_proj` experts into `pool.w13`.
pub struct MoeSplitStagingBuffer {
    capacity_experts: usize,
    max_split_expert_bytes: usize,
    staging: Buffer,
    dst_slots: Buffer,
}

impl MoeSplitStagingBuffer {
    /// Total untracked GPU bytes required for `(capacity_experts, max_split_expert_bytes)`
    /// including the `dst_slots` (`[capacity_experts] u32`) index buffer.
    pub fn required_bytes(
        capacity_experts: usize,
        max_split_expert_bytes: usize,
    ) -> Result<usize, GpuError> {
        if capacity_experts == 0
            || max_split_expert_bytes == 0
            || !max_split_expert_bytes.is_multiple_of(2)
        {
            return Err(GpuError::Encode(
                "MoeSplitStagingBuffer requires non-zero capacity_experts and even max_split_expert_bytes".into(),
            ));
        }
        let overflow = || GpuError::Encode("MoeSplitStagingBuffer byte overflow".into());
        let payload = capacity_experts
            .checked_mul(max_split_expert_bytes)
            .ok_or_else(overflow)?;
        let slots = capacity_experts.checked_mul(4).ok_or_else(overflow)?;
        payload.checked_add(slots).ok_or_else(overflow)
    }

    /// Allocate one shared untracked staging arena from per-expert split byte ceiling.
    pub fn allocate_bytes(
        device: &Device,
        capacity_experts: usize,
        max_split_expert_bytes: usize,
    ) -> Result<Self, GpuError> {
        let _total = Self::required_bytes(capacity_experts, max_split_expert_bytes)?;
        let payload_bytes = capacity_experts * max_split_expert_bytes;
        let slots_bytes = capacity_experts * 4;
        Ok(Self {
            capacity_experts,
            max_split_expert_bytes,
            staging: device.buffer_untracked(payload_bytes)?,
            dst_slots: device.buffer_untracked(slots_bytes)?,
        })
    }

    /// Allocate one shared untracked staging arena from maximum half-expert packed/weight and
    /// scale/bias byte strides (`max_half_sb_stride == 0` for dense `Bf16`/`F32`).
    pub fn allocate(
        device: &Device,
        capacity_experts: usize,
        max_half_packed_stride: usize,
        max_half_sb_stride: usize,
    ) -> Result<Self, GpuError> {
        if max_half_packed_stride == 0
            || !max_half_packed_stride.is_multiple_of(2)
            || !max_half_sb_stride.is_multiple_of(2)
        {
            return Err(GpuError::Encode(
                "invalid MoeSplitStagingBuffer half-expert strides".into(),
            ));
        }
        let overflow = || GpuError::Encode("MoeSplitStagingBuffer stride overflow".into());
        let half_total = max_half_sb_stride
            .checked_mul(2)
            .and_then(|sb| sb.checked_add(max_half_packed_stride))
            .ok_or_else(overflow)?;
        let max_split_expert_bytes = half_total.checked_mul(2).ok_or_else(overflow)?;
        Self::allocate_bytes(device, capacity_experts, max_split_expert_bytes)
    }

    /// Maximum split experts (`K_stage`) this buffer can stage in one batch.
    pub const fn capacity_experts(&self) -> usize {
        self.capacity_experts
    }

    /// Maximum bytes per split expert (`gate + up`) supported by this staging buffer.
    pub const fn max_split_expert_bytes(&self) -> usize {
        self.max_split_expert_bytes
    }

    /// Total GPU footprint in bytes (`staging + dst_slots`).
    pub fn resident_bytes(&self) -> usize {
        self.staging.len() + self.dst_slots.len()
    }

    /// Underlying staging payload [`Buffer`] (`device.buffer_untracked`) for `IoBatchOp` DMA.
    pub fn staging_buffer(&self) -> &Buffer {
        &self.staging
    }

    /// Mutable access to the staging payload [`Buffer`] for host writes in tests or fallbacks.
    pub fn staging_buffer_mut(&mut self) -> &mut Buffer {
        &mut self.staging
    }

    /// Destination slot index [`Buffer`] (`[capacity_experts] u32`).
    pub fn dst_slots_buffer(&self) -> &Buffer {
        &self.dst_slots
    }

    /// Mutable destination slot index [`Buffer`].
    pub fn dst_slots_buffer_mut(&mut self) -> &mut Buffer {
        &mut self.dst_slots
    }

    /// Write `slots` (`len <= capacity_experts`) into `dst_slots`.
    pub fn write_dst_slots(&mut self, slots: &[u32]) -> Result<(), GpuError> {
        if slots.len() > self.capacity_experts {
            return Err(GpuError::Encode(format!(
                "write_dst_slots count ({}) exceeds capacity_experts ({})",
                slots.len(),
                self.capacity_experts
            )));
        }
        self.dst_slots.write_u32(slots)
    }

    /// Compute byte offsets inside [`Self::staging_buffer`] for expert `index` (`0..count`) of a
    /// batch of `count` staged split experts.
    pub fn expert_staging_offsets(
        &self,
        count: usize,
        index: usize,
        half_rows: usize,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    ) -> Result<MoeSplitExpertOffsets, GpuError> {
        if count == 0
            || count > self.capacity_experts
            || index >= count
            || half_rows == 0
            || packed_row_bytes == 0
            || !packed_row_bytes.is_multiple_of(2)
            || !sb_row_bytes.is_multiple_of(2)
        {
            return Err(GpuError::Encode(
                "invalid MoeSplitStagingBuffer::expert_staging_offsets arguments".into(),
            ));
        }
        let overflow = || GpuError::Encode("MoeSplitStagingBuffer offset overflow".into());
        let hp = half_rows
            .checked_mul(packed_row_bytes)
            .ok_or_else(overflow)?;
        let hsb = half_rows.checked_mul(sb_row_bytes).ok_or_else(overflow)?;
        let total_p = count.checked_mul(hp).ok_or_else(overflow)?;
        let total_sb = count.checked_mul(hsb).ok_or_else(overflow)?;
        let total_needed = total_p
            .checked_mul(2)
            .and_then(|p2| total_sb.checked_mul(4).and_then(|s4| p2.checked_add(s4)))
            .ok_or_else(overflow)?;
        if total_needed > self.staging.len() {
            return Err(GpuError::Encode(format!(
                "staged split experts need {total_needed} bytes, staging holds {}",
                self.staging.len()
            )));
        }
        if sb_row_bytes == 0 {
            Ok(MoeSplitExpertOffsets::Dense {
                gate_weight_offset: index * hp,
                up_weight_offset: total_p + index * hp,
                weight_bytes: hp,
            })
        } else {
            let base_sb = 2 * total_p;
            Ok(MoeSplitExpertOffsets::Affine {
                gate_packed_offset: index * hp,
                up_packed_offset: total_p + index * hp,
                packed_bytes: hp,
                gate_scales_offset: base_sb + index * hsb,
                up_scales_offset: base_sb + total_sb + index * hsb,
                gate_biases_offset: base_sb + 2 * total_sb + index * hsb,
                up_biases_offset: base_sb + 3 * total_sb + index * hsb,
                sb_bytes: hsb,
            })
        }
    }

    /// Dispatch `moe_interleave_w13_slots` to interleave `count` staged split experts (`gate` even
    /// rows, `up` odd rows) into `pool.w13` at the slot indices in `dst_slots`.
    pub fn encode_interleave_into_pool(
        &self,
        encoder: &Encoder<'_>,
        pool: &MoeLayerSlotPool,
        count: usize,
        half_rows: usize,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    ) -> Result<(), GpuError> {
        if count == 0 {
            return Ok(());
        }
        if count > self.capacity_experts {
            return Err(GpuError::Encode(format!(
                "encode_interleave_into_pool count ({count}) exceeds capacity_experts ({})",
                self.capacity_experts
            )));
        }
        if half_rows == 0
            || packed_row_bytes == 0
            || !packed_row_bytes.is_multiple_of(2)
            || !sb_row_bytes.is_multiple_of(2)
        {
            return Err(GpuError::Encode(
                "encode_interleave_into_pool requires non-zero half_rows and even row byte widths"
                    .into(),
            ));
        }

        // Verify host-populated destination slots lie within `0..pool.slot_count()`.
        let slot_limit = pool.slot_count();
        let raw_slots = &self.dst_slots.as_bytes()[..count * 4];
        for (idx, chunk) in raw_slots.as_chunks::<4>().0.iter().enumerate() {
            let dst_slot = u32::from_le_bytes(*chunk) as usize;
            if dst_slot >= slot_limit {
                return Err(GpuError::Encode(format!(
                    "dst_slots[{idx}] = {dst_slot} out of bounds for pool slot_count {slot_limit}"
                )));
            }
        }

        let overflow = || GpuError::Encode("encode_interleave_into_pool byte overflow".into());
        let hp = half_rows
            .checked_mul(packed_row_bytes)
            .ok_or_else(overflow)?;
        let hsb = half_rows.checked_mul(sb_row_bytes).ok_or_else(overflow)?;
        let total_p = count.checked_mul(hp).ok_or_else(overflow)?;
        let total_sb = count.checked_mul(hsb).ok_or_else(overflow)?;
        let dst_slots_view = self.dst_slots.byte_slice(0, count * 4)?;

        match (&pool.storage, pool.precision) {
            (
                MoePoolStorage::Affine {
                    w13_packed,
                    w13_scales,
                    w13_biases,
                    ..
                },
                MoeSlotPrecision::Affine {
                    w13_packed_stride,
                    w13_sb_stride,
                    ..
                },
            ) => {
                if sb_row_bytes == 0 || 2 * hp != w13_packed_stride || 2 * hsb != w13_sb_stride {
                    return Err(GpuError::Encode(
                        "split affine row strides do not match pool w13 strides".into(),
                    ));
                }
                let need = total_p
                    .checked_mul(2)
                    .and_then(|p2| total_sb.checked_mul(4).and_then(|s4| p2.checked_add(s4)))
                    .ok_or_else(overflow)?;
                if need > self.staging.len() {
                    return Err(GpuError::Encode(
                        "split affine staging payload exceeds staging buffer".into(),
                    ));
                }
                let gate_p = self.staging.byte_slice(0, total_p)?;
                let up_p = self.staging.byte_slice(total_p, total_p)?;
                let base_sb = 2 * total_p;
                let gate_s = self.staging.byte_slice(base_sb, total_sb)?;
                let up_s = self.staging.byte_slice(base_sb + total_sb, total_sb)?;
                let gate_b = self.staging.byte_slice(base_sb + 2 * total_sb, total_sb)?;
                let up_b = self.staging.byte_slice(base_sb + 3 * total_sb, total_sb)?;

                encode_moe_interleave_w13_slots(
                    encoder,
                    &dst_slots_view,
                    &gate_p,
                    &up_p,
                    w13_packed,
                    count,
                    slot_limit,
                    half_rows,
                    packed_row_bytes,
                )?;
                encode_moe_interleave_w13_slots(
                    encoder,
                    &dst_slots_view,
                    &gate_s,
                    &up_s,
                    w13_scales,
                    count,
                    slot_limit,
                    half_rows,
                    sb_row_bytes,
                )?;
                encode_moe_interleave_w13_slots(
                    encoder,
                    &dst_slots_view,
                    &gate_b,
                    &up_b,
                    w13_biases,
                    count,
                    slot_limit,
                    half_rows,
                    sb_row_bytes,
                )
            }
            (
                MoePoolStorage::Bf16 { w13_weight, .. } | MoePoolStorage::F32 { w13_weight, .. },
                MoeSlotPrecision::Bf16 { w13_stride, .. }
                | MoeSlotPrecision::F32 { w13_stride, .. },
            ) => {
                if sb_row_bytes != 0 || 2 * hp != w13_stride {
                    return Err(GpuError::Encode(
                        "split dense row stride does not match pool w13 stride".into(),
                    ));
                }
                let need = total_p.checked_mul(2).ok_or_else(overflow)?;
                if need > self.staging.len() {
                    return Err(GpuError::Encode(
                        "split dense staging payload exceeds staging buffer".into(),
                    ));
                }
                let gate_w = self.staging.byte_slice(0, total_p)?;
                let up_w = self.staging.byte_slice(total_p, total_p)?;
                encode_moe_interleave_w13_slots(
                    encoder,
                    &dst_slots_view,
                    &gate_w,
                    &up_w,
                    w13_weight,
                    count,
                    slot_limit,
                    half_rows,
                    packed_row_bytes,
                )
            }
            _ => unreachable!("precision matches storage"),
        }
    }
}

/// Double-buffered `wave_topk_ids`, canonical `[max_assign, hidden_size]` `wave_expert_y`,
/// and pre-populated `identity_assign_to_grouped` for streamed multi-wave MoE execution.
pub struct MoeStreamWorkspace {
    max_tokens: usize,
    top_k: usize,
    hidden_size: usize,
    max_assign: usize,
    pub wave_topk_ids: [Buffer; 2],
    pub wave_expert_y: Buffer,
    pub identity_assign_to_grouped: Buffer,
}

impl MoeStreamWorkspace {
    /// Allocate untracked streamed MoE scratch buffers for up to `max_tokens * top_k` assignments.
    pub fn allocate(
        device: &Device,
        max_tokens: usize,
        top_k: usize,
        hidden_size: usize,
    ) -> Result<Self, GpuError> {
        if max_tokens == 0 || top_k == 0 || hidden_size == 0 {
            return Err(GpuError::Encode(
                "MoeStreamWorkspace requires non-zero max_tokens, top_k, and hidden_size".into(),
            ));
        }
        let overflow = || GpuError::Encode("MoeStreamWorkspace byte size overflow".into());
        let max_assign = max_tokens.checked_mul(top_k).ok_or_else(overflow)?;
        let max_assign_u32 = u32::try_from(max_assign)
            .map_err(|_| GpuError::Encode("MoeStreamWorkspace max_assign exceeds u32".into()))?;
        let assign_bytes = max_assign.checked_mul(4).ok_or_else(overflow)?;
        let wave_y_bytes = max_assign
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(overflow)?;

        let wave_topk_ids = [
            device.buffer_untracked(assign_bytes)?,
            device.buffer_untracked(assign_bytes)?,
        ];
        let wave_expert_y = device.buffer_untracked(wave_y_bytes)?;
        let mut identity_assign_to_grouped = device.buffer_untracked(assign_bytes)?;
        let identity: Vec<u32> = (0..max_assign_u32).collect();
        identity_assign_to_grouped.write_u32(&identity)?;

        Ok(Self {
            max_tokens,
            top_k,
            hidden_size,
            max_assign,
            wave_topk_ids,
            wave_expert_y,
            identity_assign_to_grouped,
        })
    }

    /// Maximum token batch capacity.
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Routed `top_k` capacity per token.
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    /// Model `hidden_size` capacity.
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Maximum assignment count (`max_tokens * top_k`).
    pub const fn max_assign(&self) -> usize {
        self.max_assign
    }

    /// Total GPU bytes held by this workspace.
    pub fn resident_bytes(&self) -> usize {
        self.wave_topk_ids[0].len()
            + self.wave_topk_ids[1].len()
            + self.wave_expert_y.len()
            + self.identity_assign_to_grouped.len()
    }

    /// Select double-buffered `wave_topk_ids[wave_index & 1]`.
    pub fn wave_topk_buffer(&self, wave_index: usize) -> &Buffer {
        &self.wave_topk_ids[wave_index & 1]
    }

    /// Mutable access to double-buffered `wave_topk_ids[wave_index & 1]`.
    pub fn wave_topk_buffer_mut(&mut self, wave_index: usize) -> &mut Buffer {
        &mut self.wave_topk_ids[wave_index & 1]
    }

    /// Write remapped slot IDs (`0..slot_count` or [`SLOT_ABSENT`]) into `wave_topk_ids[wave_index & 1]`.
    pub fn write_wave_topk_ids(
        &mut self,
        wave_index: usize,
        wave_slot_ids: &[u32],
    ) -> Result<(), GpuError> {
        self.wave_topk_ids[wave_index & 1].write_u32(wave_slot_ids)
    }

    /// Scatter active assignments (`wave_slot_ids[a] != SLOT_ABSENT`) from `src_expert_y`
    /// (`[wave_assign, hidden_size]`) into `self.wave_expert_y` (`[total_assign, hidden_size]`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_scatter_wave_y(
        &self,
        encoder: &Encoder<'_>,
        wave_slot_ids: &Buffer,
        assign_to_grouped: &Buffer,
        src_expert_y: &Buffer,
        total_assign: usize,
        hidden_size: usize,
        expert_y_bf16: bool,
    ) -> Result<(), GpuError> {
        if total_assign > self.max_assign || hidden_size > self.hidden_size {
            return Err(GpuError::Encode(
                "encode_scatter_wave_y exceeds MoeStreamWorkspace capacity".into(),
            ));
        }
        encode_moe_scatter_wave_y(
            encoder,
            wave_slot_ids,
            assign_to_grouped,
            src_expert_y,
            &self.wave_expert_y,
            total_assign,
            hidden_size,
            expert_y_bf16,
        )
    }
}

/// Monotonic `MTLSharedEvent` completion fence coordinating GPU slot reads with NVMe DMA slot writes.
pub struct MoeStreamFence {
    gpu_done_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    next_epoch: u64,
}

impl MoeStreamFence {
    /// Create a new shared-event completion fence initialized at epoch `0`.
    pub fn new(device: &Device) -> Result<Self, GpuError> {
        let gpu_done_event = device.new_shared_event()?;
        Ok(Self {
            gpu_done_event,
            next_epoch: 1,
        })
    }

    /// Allocate the next monotonic GPU completion epoch (`>= 1`).
    pub fn next_epoch(&mut self) -> u64 {
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        epoch
    }

    /// Latest epoch confirmed completed by the GPU.
    pub fn completed_epoch(&self) -> u64 {
        self.gpu_done_event.signaled_value()
    }

    /// Split and commit the open GPU command buffer on `encoder`, signaling `epoch` once all
    /// preceding GPU waves complete.
    pub fn signal_gpu_epoch(&self, encoder: &Encoder<'_>, epoch: u64) -> Result<(), GpuError> {
        encoder.signal_event(&self.gpu_done_event, epoch)
    }

    /// Encode a GPU-side wait for `epoch` on `encoder` if not yet signaled.
    pub fn wait_gpu_epoch(&self, encoder: &Encoder<'_>, epoch: u64) -> Result<(), GpuError> {
        if epoch > 0 && self.completed_epoch() < epoch {
            encoder.wait_event(&self.gpu_done_event, epoch)?;
        }
        Ok(())
    }

    /// Build an [`IoWaitFence`] for `ExpertIoTransport::submit_batch` when `required_epoch` has
    /// not yet completed on GPU (`None` if `required_epoch == 0` or already signaled).
    pub fn io_wait_fence(&self, required_epoch: u64) -> Option<IoWaitFence<'_>> {
        (required_epoch > 0 && self.completed_epoch() < required_epoch).then_some(IoWaitFence {
            event: &self.gpu_done_event,
            value: required_epoch,
        })
    }

    /// Underlying `MTLSharedEvent` handle.
    pub fn raw_event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.gpu_done_event
    }
}

/// Multi-layer GPU slot pool bundle pairing per-layer [`MoeLayerSlotPool`]s, optional shared
/// [`MoeSplitStagingBuffer`], and a monotonic [`MoeStreamFence`].
pub struct MoeSlotPool {
    layers: Vec<MoeLayerSlotPool>,
    staging: Option<MoeSplitStagingBuffer>,
    fence: MoeStreamFence,
}

impl MoeSlotPool {
    /// Assemble a multi-layer slot pool bundle with a fresh [`MoeStreamFence`].
    pub fn new(
        device: &Device,
        layers: Vec<MoeLayerSlotPool>,
        staging: Option<MoeSplitStagingBuffer>,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            layers,
            staging,
            fence: MoeStreamFence::new(device)?,
        })
    }

    /// Number of MoE layers managed by this pool.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Borrow layer `index`'s slot pool.
    pub fn layer(&self, index: usize) -> Option<&MoeLayerSlotPool> {
        self.layers.get(index)
    }

    /// Mutable borrow of layer `index`'s slot pool.
    pub fn layer_mut(&mut self, index: usize) -> Option<&mut MoeLayerSlotPool> {
        self.layers.get_mut(index)
    }

    /// Slice of all per-layer slot pools.
    pub fn layers(&self) -> &[MoeLayerSlotPool] {
        &self.layers
    }

    /// Optional shared split-expert staging buffer.
    pub fn staging(&self) -> Option<&MoeSplitStagingBuffer> {
        self.staging.as_ref()
    }

    /// Mutable optional shared split-expert staging buffer.
    pub fn staging_mut(&mut self) -> Option<&mut MoeSplitStagingBuffer> {
        self.staging.as_mut()
    }

    /// Borrow the GPU/IO completion fence.
    pub fn fence(&self) -> &MoeStreamFence {
        &self.fence
    }

    /// Mutable borrow of the GPU/IO completion fence.
    pub fn fence_mut(&mut self) -> &mut MoeStreamFence {
        &mut self.fence
    }

    /// Sum of resident slot-pool bytes across all layers (excluding shared staging).
    pub fn pool_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(MoeLayerSlotPool::resident_bytes)
            .sum()
    }

    /// Shared split-expert staging bytes (`0` when fused `w13` needs no staging).
    pub fn staging_bytes(&self) -> usize {
        self.staging
            .as_ref()
            .map_or(0, MoeSplitStagingBuffer::resident_bytes)
    }

    /// Total GPU memory allocated across all layer slot pools plus shared staging.
    pub fn resident_bytes(&self) -> usize {
        self.pool_bytes() + self.staging_bytes()
    }

    /// Total expert slots across all layers.
    pub fn total_slots(&self) -> usize {
        self.layers.iter().map(MoeLayerSlotPool::slot_count).sum()
    }
}

/// Standalone bounds-checked wrapper for `moe_scatter_wave_y_f32` / `moe_scatter_wave_y_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_scatter_wave_y(
    encoder: &Encoder<'_>,
    wave_slot_ids: &Buffer,
    assign_to_grouped: &Buffer,
    src_expert_y: &Buffer,
    dst_wave_expert_y: &Buffer,
    total_assign: usize,
    hidden_size: usize,
    expert_y_bf16: bool,
) -> Result<(), GpuError> {
    if total_assign == 0 {
        return Ok(());
    }
    if hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_moe_scatter_wave_y requires non-zero hidden_size".into(),
        ));
    }
    let total_assign_u32 = u32::try_from(total_assign)
        .map_err(|_| GpuError::Encode("scatter total_assign exceeds u32".into()))?;
    let hidden_u32 = u32::try_from(hidden_size)
        .map_err(|_| GpuError::Encode("scatter hidden_size exceeds u32".into()))?;
    let elem_bytes = if expert_y_bf16 { 2usize } else { 4usize };
    let overflow = || GpuError::Encode("encode_moe_scatter_wave_y byte overflow".into());
    let assign_bytes = total_assign.checked_mul(4).ok_or_else(overflow)?;
    let row_bytes = hidden_size.checked_mul(elem_bytes).ok_or_else(overflow)?;
    let dst_bytes = total_assign.checked_mul(row_bytes).ok_or_else(overflow)?;
    if wave_slot_ids.len() < assign_bytes
        || assign_to_grouped.len() < assign_bytes
        || src_expert_y.len() < row_bytes
        || dst_wave_expert_y.len() < dst_bytes
    {
        return Err(GpuError::Encode(
            "encode_moe_scatter_wave_y buffer too small for shape".into(),
        ));
    }

    let src_rows = (src_expert_y.len() / row_bytes).min(u32::MAX as usize) as u32;
    let params = MoeScatterWaveParams {
        total_assign: total_assign_u32,
        hidden_size: hidden_u32,
        src_rows,
        pad1: 0,
    };

    encoder.bind(0, wave_slot_ids);
    encoder.bind(1, assign_to_grouped);
    encoder.bind(2, src_expert_y);
    encoder.bind(3, dst_wave_expert_y);
    encoder.set_bytes(4, params.as_bytes());
    let kernel = if expert_y_bf16 {
        MOE_SCATTER_WAVE_Y_BF16_KERNEL
    } else {
        MOE_SCATTER_WAVE_Y_F32_KERNEL
    };
    encoder.dispatch(kernel, hidden_size.div_ceil(4), total_assign, 1)
}

metal_params! {
    /// Mirrors `struct MoeScatterWaveParams` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct MoeScatterWaveParams {
        total_assign: u32,
        hidden_size: u32,
        src_rows: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct MoeInterleaveW13Params` in `crates/metal/kernels/nn_moe_grouped.metal`.
    struct MoeInterleaveW13Params {
        count: u32,
        half_rows: u32,
        row_u16s: u32,
        slot_count: u32,
    }
}

/// Standalone bounds-checked wrapper for `moe_interleave_w13_slots`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_interleave_w13_slots(
    encoder: &Encoder<'_>,
    dst_slots: &Buffer,
    src_gate: &Buffer,
    src_up: &Buffer,
    dst_w13: &Buffer,
    count: usize,
    slot_count: usize,
    half_rows: usize,
    row_bytes: usize,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    if slot_count == 0 || half_rows == 0 || row_bytes == 0 || !row_bytes.is_multiple_of(2) {
        return Err(GpuError::Encode(
            "encode_moe_interleave_w13_slots requires non-zero slot_count, half_rows, and even row_bytes".into(),
        ));
    }
    let row_u16s = row_bytes / 2;
    let count_u32 = u32::try_from(count)
        .map_err(|_| GpuError::Encode("interleave count exceeds u32".into()))?;
    let half_rows_u32 = u32::try_from(half_rows)
        .map_err(|_| GpuError::Encode("interleave half_rows exceeds u32".into()))?;
    let row_u16s_u32 = u32::try_from(row_u16s)
        .map_err(|_| GpuError::Encode("interleave row_u16s exceeds u32".into()))?;
    let slot_count_u32 = u32::try_from(slot_count)
        .map_err(|_| GpuError::Encode("interleave slot_count exceeds u32".into()))?;

    let overflow = || GpuError::Encode("encode_moe_interleave_w13_slots byte overflow".into());
    let slots_bytes = count.checked_mul(4).ok_or_else(overflow)?;
    let src_bytes = count
        .checked_mul(half_rows)
        .and_then(|r| r.checked_mul(row_bytes))
        .ok_or_else(overflow)?;
    let dst_bytes = slot_count
        .checked_mul(2)
        .and_then(|r| r.checked_mul(half_rows))
        .and_then(|r| r.checked_mul(row_bytes))
        .ok_or_else(overflow)?;
    if dst_slots.len() < slots_bytes
        || src_gate.len() < src_bytes
        || src_up.len() < src_bytes
        || dst_w13.len() < dst_bytes
    {
        return Err(GpuError::Encode(
            "encode_moe_interleave_w13_slots buffer too small for shape".into(),
        ));
    }

    let params = MoeInterleaveW13Params {
        count: count_u32,
        half_rows: half_rows_u32,
        row_u16s: row_u16s_u32,
        slot_count: slot_count_u32,
    };

    encoder.bind(0, dst_slots);
    encoder.bind(1, src_gate);
    encoder.bind(2, src_up);
    encoder.bind(3, dst_w13);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch(
        MOE_INTERLEAVE_W13_SLOTS_KERNEL,
        row_u16s.div_ceil(4),
        half_rows,
        count,
    )
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;
    use crate::nn::activation::RawF16Act;
    use crate::nn::encode_f32_to_f16;
    use crate::nn::loop_ops::{
        encode_moe_route_topk, required_loop_ops_kernels, MoeActivationKind, MoeGroupedWorkspace,
        MoeScoringKind, ShortConvLaneSlice,
    };
    use crate::nn::moe::{
        encode_moe_bucketed_gemm_tensor_w4a8_wave,
        encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue,
        encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue,
        encode_moe_bucketed_gemm_tensor_with_x_half_act_wave, encode_moe_bucketed_gemm_wave,
        encode_moe_bucketed_gemm_with_epilogue, encode_moe_combine_canonical,
        encode_moe_combine_rows, encode_moe_combine_rows_canonical, encode_moe_indirect_gemv_wave,
        encode_moe_indirect_gemv_with_epilogue, MoeCombineEpilogue,
    };
    use crate::nn::relpos_prefill::MoeTensorPrefillScratch;

    const TOLERANCE_ABS: f32 = 1.0e-4;

    fn open_device() -> Device {
        Device::open(&required_loop_ops_kernels()).expect("open Metal device with MoE kernels")
    }

    fn f32_to_bf16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let rounding = 0x7FFF + ((bits >> 16) & 1);
        ((bits.wrapping_add(rounding)) >> 16) as u16
    }

    fn bf16_to_f64(bits: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(bits) << 16))
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u16_bytes(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn prng_f32(count: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn prng_bytes(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    fn situ_f64(gate: f64, up: f64, beta: f64, lb: f64) -> f64 {
        let sig = 1.0 / (1.0 + (-gate).exp());
        let gt = (gate / beta).clamp(-15.0, 15.0).tanh();
        let ut = (up / lb).clamp(-15.0, 15.0).tanh();
        (beta * gt * sig) * (lb * ut)
    }

    fn interleave_3d_bytes_cpu(
        gate: &[u8],
        up: &[u8],
        count: usize,
        half_rows: usize,
        row_bytes: usize,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(gate.len() + up.len());
        let exp_bytes = half_rows * row_bytes;
        for i in 0..count {
            let g_exp = &gate[i * exp_bytes..(i + 1) * exp_bytes];
            let u_exp = &up[i * exp_bytes..(i + 1) * exp_bytes];
            for r in 0..half_rows {
                let start = r * row_bytes;
                let end = start + row_bytes;
                out.extend_from_slice(&g_exp[start..end]);
                out.extend_from_slice(&u_exp[start..end]);
            }
        }
        out
    }

    fn pack_affine_codes(codes: &[u8], bits: u32) -> Vec<u8> {
        match bits {
            4 => {
                let mut out = Vec::with_capacity(codes.len() / 2);
                for &[c0, c1] in codes.as_chunks::<2>().0 {
                    out.push((c0 & 0x0F) | ((c1 & 0x0F) << 4));
                }
                out
            }
            5 => {
                let mut out = Vec::with_capacity(codes.len() * 5 / 8);
                for &[c0, c1, c2, c3, c4, c5, c6, c7] in codes.as_chunks::<8>().0 {
                    out.push(c0 | ((c1 & 0x07) << 5));
                    out.push((c1 >> 3) | (c2 << 2) | ((c3 & 0x01) << 7));
                    out.push((c3 >> 1) | ((c4 & 0x0F) << 4));
                    out.push((c4 >> 4) | (c5 << 1) | ((c6 & 0x03) << 6));
                    out.push((c6 >> 2) | (c7 << 3));
                }
                out
            }
            6 => {
                let mut out = Vec::with_capacity(codes.len() * 3 / 4);
                for &[c0, c1, c2, c3] in codes.as_chunks::<4>().0 {
                    out.push(c0 | ((c1 & 0x03) << 6));
                    out.push((c1 >> 2) | ((c2 & 0x0F) << 4));
                    out.push((c2 >> 4) | (c3 << 2));
                }
                out
            }
            8 => codes.to_vec(),
            _ => unreachable!(),
        }
    }

    struct RawAffineMatrix {
        packed_bytes: Vec<u8>,
        scales_bytes: Vec<u8>,
        biases_bytes: Vec<u8>,
        dequant_f32: Vec<f32>,
        packed_row_bytes: usize,
        sb_row_bytes: usize,
    }

    impl RawAffineMatrix {
        fn generate(bits: u32, num_experts: usize, rows: usize, cols: usize, seed: u64) -> Self {
            assert_eq!(cols % 64, 0);
            let groups = cols / 64;
            let qmax = (1u32 << bits) - 1;
            let total_rows = num_experts * rows;
            let group_bytes = match bits {
                4 => 32usize,
                5 => 40usize,
                6 => 48usize,
                8 => 64usize,
                _ => unreachable!(),
            };
            let mut state = seed | 1;
            let mut next_u32 = || -> u32 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 32) as u32
            };

            let mut packed_bytes = Vec::with_capacity(total_rows * groups * group_bytes);
            let mut scales_u16 = Vec::with_capacity(total_rows * groups);
            let mut biases_u16 = Vec::with_capacity(total_rows * groups);
            let mut dequant_f32 = Vec::with_capacity(total_rows * cols);
            let w_scale = 1.0 / (cols as f32).sqrt();

            for _r in 0..total_rows {
                let mut row_codes = Vec::with_capacity(cols);
                for _g in 0..groups {
                    let s_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                    let b_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                    let sc = f32_to_bf16_rne((0.4 + s_u * 1.2) * w_scale / (qmax as f32 * 0.5));
                    let bi = f32_to_bf16_rne((b_u * 2.0 - 1.0) * 0.35 * w_scale);
                    scales_u16.push(sc);
                    biases_u16.push(bi);
                    let sc_f = bf16_to_f64(sc);
                    let bi_f = bf16_to_f64(bi);
                    for _k in 0..64 {
                        let q = ((next_u32() >> 16) & qmax) as u8;
                        row_codes.push(q);
                        dequant_f32.push((f64::from(q) * sc_f + bi_f) as f32);
                    }
                }
                packed_bytes.extend_from_slice(&pack_affine_codes(&row_codes, bits));
            }

            Self {
                packed_bytes,
                scales_bytes: u16_bytes(&scales_u16),
                biases_bytes: u16_bytes(&biases_u16),
                dequant_f32,
                packed_row_bytes: groups * group_bytes,
                sb_row_bytes: groups * 2,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_moe_oracle_f64(
        x: &[f32],
        topk_ids: &[u32],
        topk_weights: &[f32],
        w13: &[f32],
        w2: &[f32],
        num_tokens: usize,
        top_k: usize,
        d: usize,
        inter: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; num_tokens * d];
        let w13_stride = 2 * inter * d;
        let w2_stride = d * inter;
        for t in 0..num_tokens {
            let xt = &x[t * d..(t + 1) * d];
            let mut accum = vec![0.0f64; d];
            for k in 0..top_k {
                let eid = topk_ids[t * top_k + k] as usize;
                let rw = f64::from(topk_weights[t * top_k + k]);
                let w13_e = &w13[eid * w13_stride..(eid + 1) * w13_stride];
                let w2_e = &w2[eid * w2_stride..(eid + 1) * w2_stride];
                let mut act = vec![0.0f64; inter];
                for j in 0..inter {
                    let g: f64 = w13_e[2 * j * d..(2 * j + 1) * d]
                        .iter()
                        .zip(xt.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    let u: f64 = w13_e[(2 * j + 1) * d..(2 * j + 2) * d]
                        .iter()
                        .zip(xt.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    act[j] = situ_f64(g, u, 4.0, 25.0);
                }
                for col in 0..d {
                    let y: f64 = w2_e[col * inter..(col + 1) * inter]
                        .iter()
                        .zip(act.iter())
                        .map(|(&w, &av)| f64::from(w) * av)
                        .sum();
                    accum[col] += rw * y;
                }
            }
            for col in 0..d {
                out[t * d + col] = accum[col] as f32;
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn interleave_w13_slots_matches_cpu_bit_for_bit_across_all_precisions_and_rejects_bad_bounds() {
        let device = open_device();
        // D = 192 -> 3 groups of 64 -> sb_row_bytes = 6 (row_u16s = 3, exercising non-multiple-of-4 tail!)
        let d = 192usize;
        let inter = 64usize;
        let slot_count = 7usize;
        let stage_cap = 4usize;
        let dst_slots = [5u32, 1, 3];
        let count = dst_slots.len();

        for bits in [4u32, 5, 6, 8] {
            let prec = MoeSlotPrecision::from_affine_geometry(bits, d, inter).unwrap();
            let mut pool = MoeLayerSlotPool::allocate(&device, slot_count, prec).unwrap();
            let gate = RawAffineMatrix::generate(bits, count, inter, d, 0x100 + u64::from(bits));
            let up = RawAffineMatrix::generate(bits, count, inter, d, 0x200 + u64::from(bits));

            // Fill untouched slots with deterministic sentinel 0xA5 so we verify out-of-batch slots stay untouched.
            let sentinel_p = vec![0xA5u8; inter * 2 * gate.packed_row_bytes];
            let sentinel_sb = vec![0x5Au8; inter * 2 * gate.sb_row_bytes];
            for s in 0..slot_count {
                pool.write_w13_slot_bytes(s, &sentinel_p, Some((&sentinel_sb, &sentinel_sb)))
                    .unwrap();
            }

            let mut staging = MoeSplitStagingBuffer::allocate(
                &device,
                stage_cap,
                inter * gate.packed_row_bytes,
                inter * gate.sb_row_bytes,
            )
            .unwrap();
            staging.write_dst_slots(&dst_slots).unwrap();

            let hp = inter * gate.packed_row_bytes;
            let hsb = inter * gate.sb_row_bytes;
            for i in 0..count {
                let offs = staging
                    .expert_staging_offsets(
                        count,
                        i,
                        inter,
                        gate.packed_row_bytes,
                        gate.sb_row_bytes,
                    )
                    .unwrap();
                let MoeSplitExpertOffsets::Affine {
                    gate_packed_offset,
                    up_packed_offset,
                    gate_scales_offset,
                    up_scales_offset,
                    gate_biases_offset,
                    up_biases_offset,
                    ..
                } = offs
                else {
                    panic!("expected affine staging offsets");
                };
                let sb = staging.staging_buffer_mut();
                sb.write_range(gate_packed_offset, &gate.packed_bytes[i * hp..(i + 1) * hp])
                    .unwrap();
                sb.write_range(up_packed_offset, &up.packed_bytes[i * hp..(i + 1) * hp])
                    .unwrap();
                sb.write_range(
                    gate_scales_offset,
                    &gate.scales_bytes[i * hsb..(i + 1) * hsb],
                )
                .unwrap();
                sb.write_range(up_scales_offset, &up.scales_bytes[i * hsb..(i + 1) * hsb])
                    .unwrap();
                sb.write_range(
                    gate_biases_offset,
                    &gate.biases_bytes[i * hsb..(i + 1) * hsb],
                )
                .unwrap();
                sb.write_range(up_biases_offset, &up.biases_bytes[i * hsb..(i + 1) * hsb])
                    .unwrap();
            }

            let enc = device.encode().unwrap();
            staging
                .encode_interleave_into_pool(
                    &enc,
                    &pool,
                    count,
                    inter,
                    gate.packed_row_bytes,
                    gate.sb_row_bytes,
                )
                .unwrap();
            enc.finish().unwrap();

            let want_p = interleave_3d_bytes_cpu(
                &gate.packed_bytes,
                &up.packed_bytes,
                count,
                inter,
                gate.packed_row_bytes,
            );
            let want_s = interleave_3d_bytes_cpu(
                &gate.scales_bytes,
                &up.scales_bytes,
                count,
                inter,
                gate.sb_row_bytes,
            );
            let want_b = interleave_3d_bytes_cpu(
                &gate.biases_bytes,
                &up.biases_bytes,
                count,
                inter,
                gate.sb_row_bytes,
            );

            let got_p = pool.w13_packed_buffer().unwrap().read_bytes();
            let got_s = pool.w13_scales_buffer().unwrap().read_bytes();
            let got_b = pool.w13_biases_buffer().unwrap().read_bytes();
            let p_stride = 2 * hp;
            let sb_stride = 2 * hsb;

            // Negative control: flipping 1 byte of expected interleaved output must be detected.
            let mut corrupted_p = want_p[..p_stride].to_vec();
            corrupted_p[0] ^= 0x01;
            let slot0_idx = dst_slots[0] as usize;
            assert_ne!(
                &got_p[slot0_idx * p_stride..(slot0_idx + 1) * p_stride],
                corrupted_p.as_slice()
            );

            for s in 0..slot_count {
                if let Some(pos) = dst_slots.iter().position(|&ds| ds as usize == s) {
                    assert_eq!(
                        &got_p[s * p_stride..(s + 1) * p_stride],
                        &want_p[pos * p_stride..(pos + 1) * p_stride],
                        "Q{bits}G64 packed slot {s} mismatch"
                    );
                    assert_eq!(
                        &got_s[s * sb_stride..(s + 1) * sb_stride],
                        &want_s[pos * sb_stride..(pos + 1) * sb_stride],
                        "Q{bits}G64 scales slot {s} mismatch"
                    );
                    assert_eq!(
                        &got_b[s * sb_stride..(s + 1) * sb_stride],
                        &want_b[pos * sb_stride..(pos + 1) * sb_stride],
                        "Q{bits}G64 biases slot {s} mismatch"
                    );
                } else {
                    assert_eq!(
                        &got_p[s * p_stride..(s + 1) * p_stride],
                        sentinel_p.as_slice(),
                        "Q{bits}G64 untouched packed slot {s} clobbered"
                    );
                    assert_eq!(
                        &got_s[s * sb_stride..(s + 1) * sb_stride],
                        sentinel_sb.as_slice(),
                        "Q{bits}G64 untouched scales slot {s} clobbered"
                    );
                }
            }
        }

        // Dense BF16 (unaligned D = 66 -> row_u16s = 66, 66 % 4 == 2) & Dense F32 + >256 slots check (300 slots!)
        for (is_bf16, d_dense, slots_n) in [(true, 66usize, 300usize), (false, 64usize, 6usize)] {
            let elem_bytes = if is_bf16 { 2usize } else { 4usize };
            let row_bytes = d_dense * elem_bytes;
            let half_rows = 19usize;
            let prec = if is_bf16 {
                MoeSlotPrecision::from_bf16_geometry(d_dense, half_rows).unwrap()
            } else {
                MoeSlotPrecision::from_f32_geometry(d_dense, half_rows).unwrap()
            };
            let pool = MoeLayerSlotPool::allocate(&device, slots_n, prec).unwrap();
            assert_eq!(pool.slot_count(), slots_n);
            let mut staging =
                MoeSplitStagingBuffer::allocate(&device, 3, half_rows * row_bytes, 0).unwrap();
            let target_slots = if slots_n > 256 {
                [299u32, 0, 257]
            } else {
                [4u32, 1, 2]
            };
            staging.write_dst_slots(&target_slots).unwrap();

            let hw = half_rows * row_bytes;
            let gate_raw = prng_bytes(3 * hw, 0x700 + elem_bytes as u64);
            let up_raw = prng_bytes(3 * hw, 0x800 + elem_bytes as u64);
            for i in 0..3 {
                let MoeSplitExpertOffsets::Dense {
                    gate_weight_offset,
                    up_weight_offset,
                    ..
                } = staging
                    .expert_staging_offsets(3, i, half_rows, row_bytes, 0)
                    .unwrap()
                else {
                    panic!("expected dense offsets");
                };
                staging
                    .staging_buffer_mut()
                    .write_range(gate_weight_offset, &gate_raw[i * hw..(i + 1) * hw])
                    .unwrap();
                staging
                    .staging_buffer_mut()
                    .write_range(up_weight_offset, &up_raw[i * hw..(i + 1) * hw])
                    .unwrap();
            }

            let enc = device.encode().unwrap();
            staging
                .encode_interleave_into_pool(&enc, &pool, 3, half_rows, row_bytes, 0)
                .unwrap();
            enc.finish().unwrap();

            let want = interleave_3d_bytes_cpu(&gate_raw, &up_raw, 3, half_rows, row_bytes);
            let got = pool.w13_weight_buffer().unwrap().read_bytes();
            let stride = 2 * hw;
            for (i, &ds) in target_slots.iter().enumerate() {
                let s = ds as usize;
                assert_eq!(
                    &got[s * stride..(s + 1) * stride],
                    &want[i * stride..(i + 1) * stride],
                    "dense is_bf16={is_bf16} slot {s} mismatch"
                );
            }

            // Negative controls: perturbed byte fails comparison; bad slot index & wrong row count rejected.
            let mut perturbed = got
                [target_slots[0] as usize * stride..(target_slots[0] as usize + 1) * stride]
                .to_vec();
            perturbed[3] ^= 0xFF;
            assert_ne!(perturbed.as_slice(), &want[..stride]);

            let enc_bad = device.encode().unwrap();
            // Wrong half_rows must fail validation:
            assert!(staging
                .encode_interleave_into_pool(&enc_bad, &pool, 3, half_rows + 1, row_bytes, 0)
                .is_err());
            // Count exceeding capacity_experts must fail validation:
            assert!(staging
                .encode_interleave_into_pool(&enc_bad, &pool, 4, half_rows, row_bytes, 0)
                .is_err());
            let _ = enc_bad.finish();

            // Out-of-range dst_slot == slots_n must fail validation:
            staging.write_dst_slots(&[slots_n as u32]).unwrap();
            let enc_oob = device.encode().unwrap();
            assert!(staging
                .encode_interleave_into_pool(&enc_oob, &pool, 1, half_rows, row_bytes, 0)
                .is_err());
            let _ = enc_oob.finish();
        }
    }

    #[test]
    fn scatter_wave_y_f32_and_bf16_predicate_slot_absent_and_preserve_untouched_rows() {
        let device = open_device();
        for &hidden_size in &[128usize, 19usize] {
            let max_tokens = 5usize;
            let top_k = 4usize;
            let total_assign = max_tokens * top_k; // 20 assignments
            let mut stream_ws =
                MoeStreamWorkspace::allocate(&device, max_tokens, top_k, hidden_size).unwrap();

            // Verify pre-filled identity_assign_to_grouped:
            let id_map = stream_ws.identity_assign_to_grouped.read_u32().unwrap();
            assert_eq!(id_map, (0..total_assign as u32).collect::<Vec<_>>());

            // 1. FP32 scatter across two partial waves + untouched SLOT_ABSENT rows:
            let sentinel_f32: Vec<f32> = (0..total_assign * hidden_size)
                .map(|i| -777.0 - (i as f32) * 0.25)
                .collect();
            stream_ws.wave_expert_y.write_f32(&sentinel_f32).unwrap();

            // Wave 0 activates assignments {1, 4, 9, 15}; Wave 1 activates {0, 7, 12, 19}; others remain SLOT_ABSENT!
            let wave0_active = [1usize, 4, 9, 15];
            let wave1_active = [0usize, 7, 12, 19];
            let mut wave0_slots = vec![SLOT_ABSENT; total_assign];
            let mut wave0_a2g = vec![0xDEAD_BEEFu32; total_assign]; // poison out-of-wave entries!
            for (gp, &a) in wave0_active.iter().rev().enumerate() {
                wave0_slots[a] = (gp % 3) as u32;
                wave0_a2g[a] = gp as u32;
            }
            let mut wave1_slots = vec![SLOT_ABSENT; total_assign];
            let mut wave1_a2g = vec![0xCAFE_BABEu32; total_assign]; // poison out-of-wave entries!
            for (gp, &a) in wave1_active.iter().enumerate() {
                wave1_slots[a] = (gp % 2) as u32;
                wave1_a2g[a] = gp as u32;
            }

            let src0_f32 = prng_f32(
                wave0_active.len() * hidden_size,
                0x5100 + hidden_size as u64,
                3.0,
            );
            let src1_f32 = prng_f32(
                wave1_active.len() * hidden_size,
                0x5200 + hidden_size as u64,
                3.0,
            );
            let src0_buf = device.buffer_from_bytes(&f32_bytes(&src0_f32)).unwrap();
            let src1_buf = device.buffer_from_bytes(&f32_bytes(&src1_f32)).unwrap();
            let a2g0_buf = device
                .buffer_from_bytes(
                    &wave0_a2g
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let a2g1_buf = device
                .buffer_from_bytes(
                    &wave1_a2g
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();

            stream_ws.write_wave_topk_ids(0, &wave0_slots).unwrap();
            stream_ws.write_wave_topk_ids(1, &wave1_slots).unwrap();

            let enc = device.encode().unwrap();
            stream_ws
                .encode_scatter_wave_y(
                    &enc,
                    stream_ws.wave_topk_buffer(0),
                    &a2g0_buf,
                    &src0_buf,
                    total_assign,
                    hidden_size,
                    false,
                )
                .unwrap();
            stream_ws
                .encode_scatter_wave_y(
                    &enc,
                    stream_ws.wave_topk_buffer(1),
                    &a2g1_buf,
                    &src1_buf,
                    total_assign,
                    hidden_size,
                    false,
                )
                .unwrap();
            enc.finish().unwrap();

            let got_f32 = stream_ws.wave_expert_y.read_f32().unwrap();
            let mut want_f32 = sentinel_f32.clone();
            for &a in &wave0_active {
                let gp = wave0_a2g[a] as usize;
                want_f32[a * hidden_size..(a + 1) * hidden_size]
                    .copy_from_slice(&src0_f32[gp * hidden_size..(gp + 1) * hidden_size]);
            }
            for &a in &wave1_active {
                let gp = wave1_a2g[a] as usize;
                want_f32[a * hidden_size..(a + 1) * hidden_size]
                    .copy_from_slice(&src1_f32[gp * hidden_size..(gp + 1) * hidden_size]);
            }
            assert_eq!(
                got_f32, want_f32,
                "f32 scatter mismatch for D={hidden_size}"
            );

            // 2. BF16 scatter across the same poisoned wave maps:
            let sentinel_bf16: Vec<u16> = (0..total_assign * hidden_size)
                .map(|i| 0x7000u16.wrapping_add(i as u16))
                .collect();
            stream_ws
                .wave_expert_y
                .write_range(0, &u16_bytes(&sentinel_bf16))
                .unwrap();

            let src0_bf16: Vec<u16> = src0_f32.iter().copied().map(f32_to_bf16_rne).collect();
            let src1_bf16: Vec<u16> = src1_f32.iter().copied().map(f32_to_bf16_rne).collect();
            let src0_b16_buf = device.buffer_from_bytes(&u16_bytes(&src0_bf16)).unwrap();
            let src1_b16_buf = device.buffer_from_bytes(&u16_bytes(&src1_bf16)).unwrap();

            let enc = device.encode().unwrap();
            stream_ws
                .encode_scatter_wave_y(
                    &enc,
                    stream_ws.wave_topk_buffer(0),
                    &a2g0_buf,
                    &src0_b16_buf,
                    total_assign,
                    hidden_size,
                    true,
                )
                .unwrap();
            stream_ws
                .encode_scatter_wave_y(
                    &enc,
                    stream_ws.wave_topk_buffer(1),
                    &a2g1_buf,
                    &src1_b16_buf,
                    total_assign,
                    hidden_size,
                    true,
                )
                .unwrap();
            enc.finish().unwrap();

            let got_bf16_raw = stream_ws
                .wave_expert_y
                .read_range(0, total_assign * hidden_size * 2)
                .unwrap();
            let got_bf16: Vec<u16> = got_bf16_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            let mut want_bf16 = sentinel_bf16.clone();
            for &a in &wave0_active {
                let gp = wave0_a2g[a] as usize;
                want_bf16[a * hidden_size..(a + 1) * hidden_size]
                    .copy_from_slice(&src0_bf16[gp * hidden_size..(gp + 1) * hidden_size]);
            }
            for &a in &wave1_active {
                let gp = wave1_a2g[a] as usize;
                want_bf16[a * hidden_size..(a + 1) * hidden_size]
                    .copy_from_slice(&src1_bf16[gp * hidden_size..(gp + 1) * hidden_size]);
            }
            assert_eq!(
                got_bf16, want_bf16,
                "bf16 scatter mismatch for D={hidden_size}"
            );

            // Negative controls: perturbed value detected; undersized buffers rejected.
            let mut bad_f32 = got_f32.clone();
            bad_f32[hidden_size + 2] += 1.0;
            assert!(max_abs_diff(&bad_f32, &want_f32) > 0.5);

            let tiny = device.buffer(8).unwrap();
            let enc_bad = device.encode().unwrap();
            assert!(encode_moe_scatter_wave_y(
                &enc_bad,
                &tiny,
                &a2g0_buf,
                &src0_buf,
                &stream_ws.wave_expert_y,
                total_assign,
                hidden_size,
                false,
            )
            .is_err());
            let _ = enc_bad.finish();
        }
    }

    #[test]
    fn multi_wave_slot_pool_matches_full_resident_and_fp64_oracle_across_all_precisions() {
        let device = open_device();
        let num_experts = 16usize;
        let top_k = 4usize;
        let slot_count = 4usize; // extreme `slot_count == top_k` 4-wave prefill stress!
        let d = 128usize;
        let inter = 64usize;
        let max_tokens = 24usize;
        let situ = MoeActivationKind::Situ {
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };

        let ws_full =
            MoeGroupedWorkspace::allocate(&device, max_tokens, num_experts, top_k, d, inter)
                .unwrap();
        let mut ws_stream =
            MoeGroupedWorkspace::allocate(&device, max_tokens, num_experts, top_k, d, inter)
                .unwrap();
        let scratch_full =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_tokens, top_k, d, inter)
                .unwrap();
        let scratch_stream =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_tokens, top_k, d, inter)
                .unwrap();
        let mut stream_ws = MoeStreamWorkspace::allocate(&device, max_tokens, top_k, d).unwrap();
        let mut fence = MoeStreamFence::new(&device).unwrap();

        let x_all = prng_f32(max_tokens * d, 0x9001, 1.25);
        // Ensure all 16 experts activate across the 24-token prefill batch!
        let mut logits_all = prng_f32(max_tokens * num_experts, 0x9002, 1.1);
        for t in 0..max_tokens {
            for k in 0..top_k {
                let fav = (t * 3 + k * 5) % num_experts;
                logits_all[t * num_experts + fav] += 5.0;
            }
        }
        let x_buf = device.buffer_from_bytes(&f32_bytes(&x_all)).unwrap();
        // `encode_f32_to_f16` zero-pads activation rows up to a 64/128-row tensor tile boundary.
        let x_half_buf = device.buffer((max_tokens + 128) * d * 2).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_f32_to_f16(&enc, &x_buf, &x_half_buf, max_tokens, d).unwrap();
            enc.finish().unwrap();
        }
        let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits_all)).unwrap();

        #[derive(Debug, Clone, Copy)]
        enum TestPrec {
            Affine(u32),
            Bf16,
            F32,
        }

        for prec_case in [
            TestPrec::Affine(4),
            TestPrec::Affine(5),
            TestPrec::Affine(6),
            TestPrec::Affine(8),
            TestPrec::Bf16,
            TestPrec::F32,
        ] {
            // Build split gate + up and w2 fixtures so streamed waves exercise real GPU split-interleave too!
            let (
                slot_prec,
                gate_p,
                up_p,
                gate_s,
                up_s,
                gate_b,
                up_b,
                w2_p,
                w2_s,
                w2_b,
                p_row_bytes,
                sb_row_bytes,
                w13_dequant,
                w2_dequant,
            ) = match prec_case {
                TestPrec::Affine(bits) => {
                    let sp = MoeSlotPrecision::from_affine_geometry(bits, d, inter).unwrap();
                    let g = RawAffineMatrix::generate(
                        bits,
                        num_experts,
                        inter,
                        d,
                        0xA000 + u64::from(bits),
                    );
                    let u = RawAffineMatrix::generate(
                        bits,
                        num_experts,
                        inter,
                        d,
                        0xB000 + u64::from(bits),
                    );
                    let w2 = RawAffineMatrix::generate(
                        bits,
                        num_experts,
                        d,
                        inter,
                        0xC000 + u64::from(bits),
                    );
                    let mut w13_dq = Vec::with_capacity(num_experts * 2 * inter * d);
                    for e in 0..num_experts {
                        for r in 0..inter {
                            let goff = (e * inter + r) * d;
                            w13_dq.extend_from_slice(&g.dequant_f32[goff..goff + d]);
                            w13_dq.extend_from_slice(&u.dequant_f32[goff..goff + d]);
                        }
                    }
                    (
                        sp,
                        g.packed_bytes,
                        u.packed_bytes,
                        g.scales_bytes,
                        u.scales_bytes,
                        g.biases_bytes,
                        u.biases_bytes,
                        w2.packed_bytes,
                        w2.scales_bytes,
                        w2.biases_bytes,
                        g.packed_row_bytes,
                        g.sb_row_bytes,
                        w13_dq,
                        w2.dequant_f32,
                    )
                }
                TestPrec::Bf16 => {
                    let sp = MoeSlotPrecision::from_bf16_geometry(d, inter).unwrap();
                    let gf = prng_f32(num_experts * inter * d, 0xD001, 0.12);
                    let uf = prng_f32(num_experts * inter * d, 0xD002, 0.12);
                    let w2f = prng_f32(num_experts * d * inter, 0xD003, 0.12);
                    let gu16: Vec<u16> = gf.into_iter().map(f32_to_bf16_rne).collect();
                    let uu16: Vec<u16> = uf.into_iter().map(f32_to_bf16_rne).collect();
                    let w2u16: Vec<u16> = w2f.into_iter().map(f32_to_bf16_rne).collect();
                    let mut w13_dq = Vec::with_capacity(num_experts * 2 * inter * d);
                    for e in 0..num_experts {
                        for r in 0..inter {
                            let off = (e * inter + r) * d;
                            for k in 0..d {
                                w13_dq.push(bf16_to_f64(gu16[off + k]) as f32);
                            }
                            for k in 0..d {
                                w13_dq.push(bf16_to_f64(uu16[off + k]) as f32);
                            }
                        }
                    }
                    let w2_dq: Vec<f32> = w2u16.iter().map(|&b| bf16_to_f64(b) as f32).collect();
                    (
                        sp,
                        u16_bytes(&gu16),
                        u16_bytes(&uu16),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        u16_bytes(&w2u16),
                        Vec::new(),
                        Vec::new(),
                        d * 2,
                        0usize,
                        w13_dq,
                        w2_dq,
                    )
                }
                TestPrec::F32 => {
                    let sp = MoeSlotPrecision::from_f32_geometry(d, inter).unwrap();
                    let gf = prng_f32(num_experts * inter * d, 0xE001, 0.12);
                    let uf = prng_f32(num_experts * inter * d, 0xE002, 0.12);
                    let w2f = prng_f32(num_experts * d * inter, 0xE003, 0.12);
                    let mut w13_dq = Vec::with_capacity(num_experts * 2 * inter * d);
                    for e in 0..num_experts {
                        for r in 0..inter {
                            let off = (e * inter + r) * d;
                            w13_dq.extend_from_slice(&gf[off..off + d]);
                            w13_dq.extend_from_slice(&uf[off..off + d]);
                        }
                    }
                    (
                        sp,
                        f32_bytes(&gf),
                        f32_bytes(&uf),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        f32_bytes(&w2f),
                        Vec::new(),
                        Vec::new(),
                        d * 4,
                        0usize,
                        w13_dq,
                        w2f,
                    )
                }
            };

            // Build FullResident buffers via CPU interleave_3d_bytes:
            let w13_full_p_bytes =
                interleave_3d_bytes_cpu(&gate_p, &up_p, num_experts, inter, p_row_bytes);
            let w13_full_p_buf = device.buffer_from_bytes(&w13_full_p_bytes).unwrap();
            let w2_full_p_buf = device.buffer_from_bytes(&w2_p).unwrap();
            let (w13_full_s_buf, w13_full_b_buf, w2_full_s_buf, w2_full_b_buf) = if sb_row_bytes > 0
            {
                let fs = interleave_3d_bytes_cpu(&gate_s, &up_s, num_experts, inter, sb_row_bytes);
                let fb = interleave_3d_bytes_cpu(&gate_b, &up_b, num_experts, inter, sb_row_bytes);
                (
                    Some(device.buffer_from_bytes(&fs).unwrap()),
                    Some(device.buffer_from_bytes(&fb).unwrap()),
                    Some(device.buffer_from_bytes(&w2_s).unwrap()),
                    Some(device.buffer_from_bytes(&w2_b).unwrap()),
                )
            } else {
                (None, None, None, None)
            };

            let full_w13_view = match prec_case {
                TestPrec::Affine(bits) => MoeExpertWeights::Affine {
                    bits,
                    packed: &w13_full_p_buf,
                    scales: w13_full_s_buf.as_ref().unwrap(),
                    biases: w13_full_b_buf.as_ref().unwrap(),
                },
                TestPrec::Bf16 => MoeExpertWeights::Bf16 {
                    weight: &w13_full_p_buf,
                },
                TestPrec::F32 => MoeExpertWeights::F32 {
                    weight: &w13_full_p_buf,
                },
            };
            let full_w2_view = match prec_case {
                TestPrec::Affine(bits) => MoeExpertWeights::Affine {
                    bits,
                    packed: &w2_full_p_buf,
                    scales: w2_full_s_buf.as_ref().unwrap(),
                    biases: w2_full_b_buf.as_ref().unwrap(),
                },
                TestPrec::Bf16 => MoeExpertWeights::Bf16 {
                    weight: &w2_full_p_buf,
                },
                TestPrec::F32 => MoeExpertWeights::F32 {
                    weight: &w2_full_p_buf,
                },
            };

            let mut pool = MoeLayerSlotPool::allocate(&device, slot_count, slot_prec).unwrap();
            let mut staging = MoeSplitStagingBuffer::allocate(
                &device,
                slot_count,
                inter * p_row_bytes,
                inter * sb_row_bytes,
            )
            .unwrap();

            // Helper to load `(expert_id, dst_slot)` pairs into `pool` via `MoeSplitStagingBuffer` + `w2` slot writes:
            let load_experts = |pool: &mut MoeLayerSlotPool,
                                staging: &mut MoeSplitStagingBuffer,
                                pairs: &[(u32, u32)]| {
                if pairs.is_empty() {
                    return;
                }
                let n = pairs.len();
                let slots: Vec<u32> = pairs.iter().map(|&(_, s)| s).collect();
                staging.write_dst_slots(&slots).unwrap();
                let hp = inter * p_row_bytes;
                let hsb = inter * sb_row_bytes;
                let w2_p_stride = w2_p.len() / num_experts;
                let w2_sb_stride = if sb_row_bytes > 0 {
                    w2_s.len() / num_experts
                } else {
                    0
                };

                for (i, &(eid_u32, dst_slot_u32)) in pairs.iter().enumerate() {
                    let e = eid_u32 as usize;
                    let dst_s = dst_slot_u32 as usize;
                    let offs = staging
                        .expert_staging_offsets(n, i, inter, p_row_bytes, sb_row_bytes)
                        .unwrap();
                    match offs {
                        MoeSplitExpertOffsets::Affine {
                            gate_packed_offset,
                            up_packed_offset,
                            gate_scales_offset,
                            up_scales_offset,
                            gate_biases_offset,
                            up_biases_offset,
                            ..
                        } => {
                            let sb = staging.staging_buffer_mut();
                            sb.write_range(gate_packed_offset, &gate_p[e * hp..(e + 1) * hp])
                                .unwrap();
                            sb.write_range(up_packed_offset, &up_p[e * hp..(e + 1) * hp])
                                .unwrap();
                            sb.write_range(gate_scales_offset, &gate_s[e * hsb..(e + 1) * hsb])
                                .unwrap();
                            sb.write_range(up_scales_offset, &up_s[e * hsb..(e + 1) * hsb])
                                .unwrap();
                            sb.write_range(gate_biases_offset, &gate_b[e * hsb..(e + 1) * hsb])
                                .unwrap();
                            sb.write_range(up_biases_offset, &up_b[e * hsb..(e + 1) * hsb])
                                .unwrap();
                            pool.write_w2_slot_bytes(
                                dst_s,
                                &w2_p[e * w2_p_stride..(e + 1) * w2_p_stride],
                                Some((
                                    &w2_s[e * w2_sb_stride..(e + 1) * w2_sb_stride],
                                    &w2_b[e * w2_sb_stride..(e + 1) * w2_sb_stride],
                                )),
                            )
                            .unwrap();
                        }
                        MoeSplitExpertOffsets::Dense {
                            gate_weight_offset,
                            up_weight_offset,
                            ..
                        } => {
                            let sb = staging.staging_buffer_mut();
                            sb.write_range(gate_weight_offset, &gate_p[e * hp..(e + 1) * hp])
                                .unwrap();
                            sb.write_range(up_weight_offset, &up_p[e * hp..(e + 1) * hp])
                                .unwrap();
                            pool.write_w2_slot_bytes(
                                dst_s,
                                &w2_p[e * w2_p_stride..(e + 1) * w2_p_stride],
                                None,
                            )
                            .unwrap();
                        }
                    }
                }
                let enc = device.encode().unwrap();
                staging
                    .encode_interleave_into_pool(&enc, pool, n, inter, p_row_bytes, sb_row_bytes)
                    .unwrap();
                enc.finish().unwrap();
            };

            let remap_wave = |topk_ids: &[u32], active: &[(u32, u32)]| -> (Vec<u32>, usize) {
                let mut map = vec![SLOT_ABSENT; num_experts];
                for &(e, s) in active {
                    map[e as usize] = s;
                }
                let mut out = Vec::with_capacity(topk_ids.len());
                let mut count = 0usize;
                for &e in topk_ids {
                    let s = map[e as usize];
                    if s != SLOT_ABSENT {
                        count += 1;
                    }
                    out.push(s);
                }
                (out, count)
            };

            // -----------------------------------------------------------------------
            // Case A (M = 1 Decode): 0-hit Wave 0 + 100%-miss Wave 1, AND 100%-hit warm step!
            // -----------------------------------------------------------------------
            {
                let m = 1usize;
                let total_assign = m * top_k;
                let out_full = device.buffer(m * d * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    None,
                    &ws_full.topk_ids,
                    &ws_full.topk_weights,
                    m,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                encode_moe_indirect_gemv_with_epilogue(
                    &enc,
                    &x_buf,
                    full_w13_view,
                    full_w2_view,
                    &ws_full,
                    m,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    situ,
                    MoeCombineEpilogue::PlainOut(&out_full),
                )
                .unwrap();
                // Mirror route into ws_stream:
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    None,
                    &ws_stream.topk_ids,
                    &ws_stream.topk_weights,
                    m,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                enc.finish().unwrap();

                let ids = ws_stream.topk_ids.read_u32().unwrap()[..total_assign].to_vec();
                let wts = ws_stream.topk_weights.read_f32().unwrap()[..total_assign].to_vec();
                let oracle = cpu_moe_oracle_f64(
                    &x_all[..m * d],
                    &ids,
                    &wts,
                    &w13_dequant,
                    &w2_dequant,
                    m,
                    top_k,
                    d,
                    inter,
                );
                let ref_out = out_full.read_f32().unwrap();
                let m1_diff = max_abs_diff(&ref_out, &oracle);
                let m1_tol = if matches!(prec_case, TestPrec::Affine(4)) {
                    2.0e-2
                } else {
                    TOLERANCE_ABS
                };
                assert!(
                    m1_diff <= m1_tol,
                    "FullResident M=1 vs oracle failed for {prec_case:?}: max_abs_diff={m1_diff} > {m1_tol}"
                );
                // Negative control: perturbing output by 0.05 must violate oracle tolerance.
                assert!((ref_out[0] + 0.05 - oracle[0]).abs() > m1_tol);

                // Wave 0: 0-hit wave (`wave_assign == 0`), Wave 1: load all `top_k == 4` missing experts!
                let (w0_slots, w0_assign) = remap_wave(&ids, &[]);
                assert_eq!(w0_assign, 0);
                let miss_pairs: Vec<(u32, u32)> = ids
                    .iter()
                    .enumerate()
                    .map(|(slot_idx, &eid)| (eid, slot_idx as u32))
                    .collect();
                load_experts(&mut pool, &mut staging, &miss_pairs);
                let (w1_slots, w1_assign) = remap_wave(&ids, &miss_pairs);
                assert_eq!(w1_assign, total_assign);

                stream_ws.write_wave_topk_ids(0, &w0_slots).unwrap();
                stream_ws.write_wave_topk_ids(1, &w1_slots).unwrap();

                let out_zero_hit = device.buffer(m * d * 4).unwrap();
                let enc = device.encode().unwrap();
                let bf16_0 = encode_moe_indirect_gemv_wave(
                    &enc,
                    stream_ws.wave_topk_buffer(0),
                    &x_buf,
                    pool.w13_view(),
                    pool.w2_view(),
                    &ws_stream,
                    m,
                    slot_count,
                    top_k,
                    w0_assign,
                    d,
                    inter,
                    situ,
                )
                .unwrap();
                let bf16_1 = encode_moe_indirect_gemv_wave(
                    &enc,
                    stream_ws.wave_topk_buffer(1),
                    &x_buf,
                    pool.w13_view(),
                    pool.w2_view(),
                    &ws_stream,
                    m,
                    slot_count,
                    top_k,
                    w1_assign,
                    d,
                    inter,
                    situ,
                )
                .unwrap();
                assert_eq!(bf16_0, bf16_1);
                stream_ws
                    .encode_scatter_wave_y(
                        &enc,
                        stream_ws.wave_topk_buffer(1),
                        &ws_stream.assign_to_grouped,
                        &ws_stream.expert_y,
                        total_assign,
                        d,
                        bf16_1,
                    )
                    .unwrap();
                encode_moe_combine_canonical(
                    &enc,
                    &stream_ws.wave_expert_y,
                    &stream_ws.identity_assign_to_grouped,
                    m,
                    d,
                    top_k,
                    bf16_1,
                    MoeCombineEpilogue::PlainOut(&out_zero_hit),
                )
                .unwrap();
                enc.finish().unwrap();

                let got_zero_hit = out_zero_hit.read_f32().unwrap();
                assert_eq!(
                    got_zero_hit, ref_out,
                    "0-hit + miss wave must match FullResident bit-for-bit"
                );

                // 100%-hit warm step directly on `pool.w13_view()` / `pool.w2_view()` (zero scatter!):
                ws_stream.topk_ids.write_u32(&w1_slots).unwrap();
                let out_all_hit = device.buffer(m * d * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_indirect_gemv_with_epilogue(
                    &enc,
                    &x_buf,
                    pool.w13_view(),
                    pool.w2_view(),
                    &ws_stream,
                    m,
                    slot_count,
                    top_k,
                    d,
                    inter,
                    situ,
                    MoeCombineEpilogue::PlainOut(&out_all_hit),
                )
                .unwrap();
                enc.finish().unwrap();
                assert_eq!(
                    out_all_hit.read_f32().unwrap(),
                    ref_out,
                    "100%-hit direct slot pool pass must match FullResident bit-for-bit"
                );
            }

            // -----------------------------------------------------------------------
            // Case B (M = 4 Multi-Token GEMV + FusedShortConv + combine_rows_canonical):
            // 2-wave hit + miss with MTLSharedEvent epoch fence!
            // -----------------------------------------------------------------------
            {
                let m = 4usize;
                let total_assign = m * top_k;
                let k_sc = 4usize;
                let ring_slots = 8usize;
                let static_w = prng_f32(d * k_sc, 0x9900, 0.4);
                let residual = prng_f32(m * d, 0x9901, 0.5);
                let ring_init = prng_f32(ring_slots * d, 0x9902, 0.3);
                let sw_buf = device.buffer_from_bytes(&f32_bytes(&static_w)).unwrap();
                let res_buf = device.buffer_from_bytes(&f32_bytes(&residual)).unwrap();
                let ring_full = device.buffer_from_bytes(&f32_bytes(&ring_init)).unwrap();
                let ring_stream = device.buffer_from_bytes(&f32_bytes(&ring_init)).unwrap();
                let out_full = device.buffer(m * d * 4).unwrap();
                let out_stream = device.buffer(m * d * 4).unwrap();
                let rows_full = device.buffer(2 * d * 4).unwrap();
                let rows_stream = device.buffer(2 * d * 4).unwrap();

                let full_lanes = [ShortConvLaneSlice {
                    row_offset: 0,
                    rows: m,
                    ring_slots,
                    step_offset: 3,
                    ring: &ring_full,
                }];
                let enc = device.encode().unwrap();
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    None,
                    &ws_full.topk_ids,
                    &ws_full.topk_weights,
                    m,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                let full_bf16 = matches!(prec_case, TestPrec::Affine(4));
                encode_moe_indirect_gemv_with_epilogue(
                    &enc,
                    &x_buf,
                    full_w13_view,
                    full_w2_view,
                    &ws_full,
                    m,
                    num_experts,
                    top_k,
                    d,
                    inter,
                    situ,
                    MoeCombineEpilogue::FusedShortConv {
                        static_weights: &sw_buf,
                        kernel_size: k_sc,
                        plain_scale: false,
                        residual: Some(&res_buf),
                        out: &out_full,
                        lanes: &full_lanes,
                        tree_slots: None,
                    },
                )
                .unwrap();
                encode_moe_combine_rows(&enc, &ws_full, 1, 2, d, top_k, full_bf16, &rows_full)
                    .unwrap();
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    None,
                    &ws_stream.topk_ids,
                    &ws_stream.topk_weights,
                    m,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                enc.finish().unwrap();

                let ids = ws_stream.topk_ids.read_u32().unwrap()[..total_assign].to_vec();
                let mut unique = ids.clone();
                unique.sort_unstable();
                unique.dedup();
                assert!(unique.len() > slot_count, "Case B must span multiple waves");

                let chunks: Vec<&[u32]> = unique.chunks(slot_count).collect();
                let mut bf16_last = false;
                for (wave_idx, chunk) in chunks.iter().enumerate() {
                    let wave_pairs: Vec<(u32, u32)> = chunk
                        .iter()
                        .enumerate()
                        .map(|(s, &e)| (e, s as u32))
                        .collect();
                    load_experts(&mut pool, &mut staging, &wave_pairs);
                    let (w_slots, w_assign) = remap_wave(&ids, &wave_pairs);
                    stream_ws.write_wave_topk_ids(wave_idx, &w_slots).unwrap();

                    let epoch = fence.next_epoch();
                    let enc_w = device.encode().unwrap();
                    let bf16_w = encode_moe_indirect_gemv_wave(
                        &enc_w,
                        stream_ws.wave_topk_buffer(wave_idx),
                        &x_buf,
                        pool.w13_view(),
                        pool.w2_view(),
                        &ws_stream,
                        m,
                        slot_count,
                        top_k,
                        w_assign,
                        d,
                        inter,
                        situ,
                    )
                    .unwrap();
                    if wave_idx > 0 {
                        assert_eq!(bf16_w, bf16_last);
                    }
                    bf16_last = bf16_w;
                    if w_assign > 0 {
                        stream_ws
                            .encode_scatter_wave_y(
                                &enc_w,
                                stream_ws.wave_topk_buffer(wave_idx),
                                &ws_stream.assign_to_grouped,
                                &ws_stream.expert_y,
                                total_assign,
                                d,
                                bf16_w,
                            )
                            .unwrap();
                    }
                    fence.signal_gpu_epoch(&enc_w, epoch).unwrap();
                    enc_w.finish().unwrap();
                    assert!(fence.completed_epoch() >= epoch);
                }

                let stream_lanes = [ShortConvLaneSlice {
                    row_offset: 0,
                    rows: m,
                    ring_slots,
                    step_offset: 3,
                    ring: &ring_stream,
                }];
                let enc1 = device.encode().unwrap();
                let bf16_w1 = bf16_last;
                encode_moe_combine_canonical(
                    &enc1,
                    &stream_ws.wave_expert_y,
                    &stream_ws.identity_assign_to_grouped,
                    m,
                    d,
                    top_k,
                    bf16_w1,
                    MoeCombineEpilogue::FusedShortConv {
                        static_weights: &sw_buf,
                        kernel_size: k_sc,
                        plain_scale: false,
                        residual: Some(&res_buf),
                        out: &out_stream,
                        lanes: &stream_lanes,
                        tree_slots: None,
                    },
                )
                .unwrap();
                encode_moe_combine_rows_canonical(
                    &enc1,
                    &stream_ws.wave_expert_y,
                    &stream_ws.identity_assign_to_grouped,
                    1,
                    2,
                    d,
                    top_k,
                    bf16_w1,
                    &rows_stream,
                )
                .unwrap();
                enc1.finish().unwrap();

                assert_eq!(
                    out_stream.read_f32().unwrap(),
                    out_full.read_f32().unwrap(),
                    "2-wave FusedShortConv output mismatch"
                );
                assert_eq!(
                    ring_stream.read_f32().unwrap(),
                    ring_full.read_f32().unwrap(),
                    "2-wave FusedShortConv ring update mismatch"
                );
                assert_eq!(
                    rows_stream.read_f32().unwrap(),
                    rows_full.read_f32().unwrap(),
                    "2-wave combine_rows_canonical mismatch"
                );
            }

            // -----------------------------------------------------------------------
            // Case C (T = 24 Prefill, `slot_count == top_k == 4`, 4 waves of 4 experts):
            // Exercises partial-wave `wave_assign < total_assign` across HMMA/F32 GEMM,
            // FP16 TensorOps (`x_pre_half = None` & `Some`), and W4A8 TensorOps!
            // -----------------------------------------------------------------------
            {
                let t_pre = max_tokens;
                let total_assign = t_pre * top_k;
                let enc_r = device.encode().unwrap();
                encode_moe_route_topk(
                    &enc_r,
                    &logits_buf,
                    None,
                    &ws_full.topk_ids,
                    &ws_full.topk_weights,
                    t_pre,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                encode_moe_route_topk(
                    &enc_r,
                    &logits_buf,
                    None,
                    &ws_stream.topk_ids,
                    &ws_stream.topk_weights,
                    t_pre,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                enc_r.finish().unwrap();
                let ids = ws_stream.topk_ids.read_u32().unwrap()[..total_assign].to_vec();
                let wts = ws_stream.topk_weights.read_f32().unwrap()[..total_assign].to_vec();
                let oracle = cpu_moe_oracle_f64(
                    &x_all,
                    &ids,
                    &wts,
                    &w13_dequant,
                    &w2_dequant,
                    t_pre,
                    top_k,
                    d,
                    inter,
                );

                // Poison `ws_stream.grouped_tokens` and `ws_stream.assign_to_grouped` with huge OOB indices
                // so any partial-wave bug reading `gp >= wave_assign` immediately corrupts or faults!
                let poison = vec![999_999u32; total_assign];

                // C1: `encode_moe_bucketed_gemm_wave` (covers HMMA Q4/Q5/Q6/Q8/BF16 AND `moe_grouped_f32_*`!):
                {
                    let out_full = device.buffer(t_pre * d * 4).unwrap();
                    let enc = device.encode().unwrap();
                    encode_moe_bucketed_gemm_with_epilogue(
                        &enc,
                        &x_buf,
                        full_w13_view,
                        full_w2_view,
                        &ws_full,
                        t_pre,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        situ,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let ref_hmma = out_full.read_f32().unwrap();

                    let mut ey_bf16 = false;
                    for wave_idx in 0..4 {
                        let pairs: Vec<(u32, u32)> = (0..slot_count)
                            .map(|s| ((wave_idx * slot_count + s) as u32, s as u32))
                            .collect();
                        load_experts(&mut pool, &mut staging, &pairs);
                        let (w_slots, w_assign) = remap_wave(&ids, &pairs);
                        assert!(
                            w_assign < total_assign,
                            "4-wave prefill must exercise partial wave_assign < total_assign"
                        );
                        let mut ws_gt = ws_stream.grouped_tokens.clone();
                        let mut ws_a2g = ws_stream.assign_to_grouped.clone();
                        ws_gt.write_u32(&poison).unwrap();
                        ws_a2g.write_u32(&poison).unwrap();
                        stream_ws.write_wave_topk_ids(wave_idx, &w_slots).unwrap();

                        let enc_w = device.encode().unwrap();
                        ey_bf16 = encode_moe_bucketed_gemm_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_buf,
                            pool.w13_view(),
                            pool.w2_view(),
                            &ws_stream,
                            t_pre,
                            slot_count,
                            top_k,
                            w_assign,
                            d,
                            inter,
                            situ,
                        )
                        .unwrap();
                        if w_assign > 0 {
                            stream_ws
                                .encode_scatter_wave_y(
                                    &enc_w,
                                    stream_ws.wave_topk_buffer(wave_idx),
                                    &ws_stream.assign_to_grouped,
                                    &ws_stream.expert_y,
                                    total_assign,
                                    d,
                                    ey_bf16,
                                )
                                .unwrap();
                        }
                        enc_w.finish().unwrap();
                    }
                    let out_stream = device.buffer(t_pre * d * 4).unwrap();
                    let enc_c = device.encode().unwrap();
                    encode_moe_combine_canonical(
                        &enc_c,
                        &stream_ws.wave_expert_y,
                        &stream_ws.identity_assign_to_grouped,
                        t_pre,
                        d,
                        top_k,
                        ey_bf16,
                        MoeCombineEpilogue::PlainOut(&out_stream),
                    )
                    .unwrap();
                    enc_c.finish().unwrap();
                    let got_hmma = out_stream.read_f32().unwrap();
                    assert_eq!(
                        got_hmma, ref_hmma,
                        "4-wave HMMA/F32 prefill must match FullResident bit-for-bit ({prec_case:?})"
                    );
                    if matches!(prec_case, TestPrec::F32) {
                        assert!(
                            max_abs_diff(&got_hmma, &oracle) <= TOLERANCE_ABS,
                            "4-wave F32 prefill vs FP64 oracle exceeded {TOLERANCE_ABS}"
                        );
                    }
                }

                // C2: Apple10 FP16 TensorOps (`x_pre_half = None` and `Some`) + W4A8 TensorOps:
                if !matches!(prec_case, TestPrec::F32) && device.supports_moe_tensor_gemm() {
                    for use_pre_half in [false, true] {
                        let xh_opt = use_pre_half
                            .then(|| RawF16Act::unpadded(x_half_buf.clone(), t_pre, d).unwrap());
                        let out_full = device.buffer(t_pre * d * 4).unwrap();
                        let enc = device.encode().unwrap();
                        encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue(
                            &enc,
                            &x_buf,
                            xh_opt.clone(),
                            full_w13_view,
                            full_w2_view,
                            &ws_full,
                            &scratch_full,
                            t_pre,
                            num_experts,
                            top_k,
                            d,
                            inter,
                            situ,
                            MoeCombineEpilogue::PlainOut(&out_full),
                        )
                        .unwrap();
                        enc.finish().unwrap();
                        let ref_tensor = out_full.read_f32().unwrap();

                        let mut ey_bf16 = false;
                        for wave_idx in 0..4 {
                            let pairs: Vec<(u32, u32)> = (0..slot_count)
                                .map(|s| ((wave_idx * slot_count + s) as u32, s as u32))
                                .collect();
                            load_experts(&mut pool, &mut staging, &pairs);
                            let (w_slots, w_assign) = remap_wave(&ids, &pairs);
                            let mut ws_gt = ws_stream.grouped_tokens.clone();
                            let mut ws_a2g = ws_stream.assign_to_grouped.clone();
                            ws_gt.write_u32(&poison).unwrap();
                            ws_a2g.write_u32(&poison).unwrap();
                            stream_ws.write_wave_topk_ids(wave_idx, &w_slots).unwrap();

                            let enc_w = device.encode().unwrap();
                            ey_bf16 = encode_moe_bucketed_gemm_tensor_with_x_half_act_wave(
                                &enc_w,
                                stream_ws.wave_topk_buffer(wave_idx),
                                &x_buf,
                                xh_opt.clone(),
                                pool.w13_view(),
                                pool.w2_view(),
                                &ws_stream,
                                &scratch_stream,
                                t_pre,
                                slot_count,
                                top_k,
                                w_assign,
                                d,
                                inter,
                                situ,
                            )
                            .unwrap();
                            if w_assign > 0 {
                                stream_ws
                                    .encode_scatter_wave_y(
                                        &enc_w,
                                        stream_ws.wave_topk_buffer(wave_idx),
                                        &ws_stream.assign_to_grouped,
                                        &ws_stream.expert_y,
                                        total_assign,
                                        d,
                                        ey_bf16,
                                    )
                                    .unwrap();
                            }
                            enc_w.finish().unwrap();
                        }
                        let out_stream = device.buffer(t_pre * d * 4).unwrap();
                        let enc_c = device.encode().unwrap();
                        encode_moe_combine_canonical(
                            &enc_c,
                            &stream_ws.wave_expert_y,
                            &stream_ws.identity_assign_to_grouped,
                            t_pre,
                            d,
                            top_k,
                            ey_bf16,
                            MoeCombineEpilogue::PlainOut(&out_stream),
                        )
                        .unwrap();
                        enc_c.finish().unwrap();
                        assert_eq!(
                            out_stream.read_f32().unwrap(),
                            ref_tensor,
                            "4-wave TensorOps prefill (pre_half={use_pre_half}) must match FullResident bit-for-bit ({prec_case:?})"
                        );
                    }
                }

                if matches!(prec_case, TestPrec::Affine(4)) && device.supports_w4a8_tensor_matmul()
                {
                    let out_full = device.buffer(t_pre * d * 4).unwrap();
                    let enc = device.encode().unwrap();
                    encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue(
                        &enc,
                        &x_buf,
                        full_w13_view,
                        full_w2_view,
                        &ws_full,
                        &scratch_full,
                        t_pre,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        situ,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let ref_w4a8 = out_full.read_f32().unwrap();

                    let mut ey_bf16 = false;
                    for wave_idx in 0..4 {
                        let pairs: Vec<(u32, u32)> = (0..slot_count)
                            .map(|s| ((wave_idx * slot_count + s) as u32, s as u32))
                            .collect();
                        load_experts(&mut pool, &mut staging, &pairs);
                        let (w_slots, w_assign) = remap_wave(&ids, &pairs);
                        let mut ws_gt = ws_stream.grouped_tokens.clone();
                        let mut ws_a2g = ws_stream.assign_to_grouped.clone();
                        ws_gt.write_u32(&poison).unwrap();
                        ws_a2g.write_u32(&poison).unwrap();
                        stream_ws.write_wave_topk_ids(wave_idx, &w_slots).unwrap();

                        let enc_w = device.encode().unwrap();
                        ey_bf16 = encode_moe_bucketed_gemm_tensor_w4a8_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_buf,
                            pool.w13_view(),
                            pool.w2_view(),
                            &ws_stream,
                            &scratch_stream,
                            t_pre,
                            slot_count,
                            top_k,
                            w_assign,
                            d,
                            inter,
                            situ,
                        )
                        .unwrap();
                        if w_assign > 0 {
                            stream_ws
                                .encode_scatter_wave_y(
                                    &enc_w,
                                    stream_ws.wave_topk_buffer(wave_idx),
                                    &ws_stream.assign_to_grouped,
                                    &ws_stream.expert_y,
                                    total_assign,
                                    d,
                                    ey_bf16,
                                )
                                .unwrap();
                        }
                        enc_w.finish().unwrap();
                    }
                    let out_stream = device.buffer(t_pre * d * 4).unwrap();
                    let enc_c = device.encode().unwrap();
                    encode_moe_combine_canonical(
                        &enc_c,
                        &stream_ws.wave_expert_y,
                        &stream_ws.identity_assign_to_grouped,
                        t_pre,
                        d,
                        top_k,
                        ey_bf16,
                        MoeCombineEpilogue::PlainOut(&out_stream),
                    )
                    .unwrap();
                    enc_c.finish().unwrap();
                    assert_eq!(
                        out_stream.read_f32().unwrap(),
                        ref_w4a8,
                        "4-wave W4A8 TensorOps prefill must match FullResident bit-for-bit"
                    );
                }
            }
        }
    }

    #[test]
    fn streamed_moe_512_experts_topk16_clamped_swiglu_multi_wave_parity() {
        let device = open_device();
        let num_experts = 512usize;
        let top_k = 16usize;
        let d = 64usize;
        let inter = 64usize;
        let clamped = MoeActivationKind::ClampedSwiGlu { limit: 10.0 };

        let small_bf16_bytes = |count: usize, seed: u64, scale: f32| -> Vec<u8> {
            prng_f32(count, seed, scale)
                .into_iter()
                .flat_map(|v| f32_to_bf16_rne(v).to_le_bytes())
                .collect()
        };
        let remap_wave = |ids: &[u32], pairs: &[(u32, u32)]| -> (Vec<u32>, usize) {
            let mut lut = vec![SLOT_ABSENT; num_experts];
            for &(eid, slot) in pairs {
                lut[eid as usize] = slot;
            }
            let mut out = Vec::with_capacity(ids.len());
            let mut active = 0usize;
            for &eid in ids {
                let s = lut[eid as usize];
                if s != SLOT_ABSENT {
                    active += 1;
                }
                out.push(s);
            }
            (out, active)
        };

        let prec = MoeSlotPrecision::from_affine_geometry(4, d, inter).unwrap();
        let mut full_pool = MoeLayerSlotPool::allocate(&device, num_experts, prec).unwrap();
        let MoeSlotPrecision::Affine {
            w13_packed_stride,
            w13_sb_stride,
            w2_packed_stride,
            w2_sb_stride,
            ..
        } = prec
        else {
            unreachable!()
        };

        let mut raw_w13_p = Vec::with_capacity(num_experts);
        let mut raw_w13_s = Vec::with_capacity(num_experts);
        let mut raw_w13_b = Vec::with_capacity(num_experts);
        let mut raw_w2_p = Vec::with_capacity(num_experts);
        let mut raw_w2_s = Vec::with_capacity(num_experts);
        let mut raw_w2_b = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let p13 = prng_bytes(w13_packed_stride, 0x1000 + e as u64);
            let s13 = small_bf16_bytes(w13_sb_stride / 2, 0x2000 + e as u64, 0.25);
            let b13 = small_bf16_bytes(w13_sb_stride / 2, 0x3000 + e as u64, 0.25);
            let p2 = prng_bytes(w2_packed_stride, 0x4000 + e as u64);
            let s2 = small_bf16_bytes(w2_sb_stride / 2, 0x5000 + e as u64, 0.05);
            let b2 = small_bf16_bytes(w2_sb_stride / 2, 0x6000 + e as u64, 0.05);
            full_pool
                .write_w13_slot_bytes(e, &p13, Some((&s13, &b13)))
                .unwrap();
            full_pool
                .write_w2_slot_bytes(e, &p2, Some((&s2, &b2)))
                .unwrap();
            raw_w13_p.push(p13);
            raw_w13_s.push(s13);
            raw_w13_b.push(b13);
            raw_w2_p.push(p2);
            raw_w2_s.push(s2);
            raw_w2_b.push(b2);
        }

        let load_range = |pool: &mut MoeLayerSlotPool, pairs: &[(u32, u32)]| {
            for &(eid, slot) in pairs {
                let e = eid as usize;
                pool.write_w13_slot_bytes(
                    slot as usize,
                    &raw_w13_p[e],
                    Some((&raw_w13_s[e], &raw_w13_b[e])),
                )
                .unwrap();
                pool.write_w2_slot_bytes(
                    slot as usize,
                    &raw_w2_p[e],
                    Some((&raw_w2_s[e], &raw_w2_b[e])),
                )
                .unwrap();
            }
        };

        // Test both >256 resident slots (300 slots, 2 waves -> exercises *_e512 wave kernels)
        // and <=256 resident slots (128 slots, 4 waves).
        for slot_count in [300usize, 128usize] {
            let mut pool = MoeLayerSlotPool::allocate(&device, slot_count, prec).unwrap();
            let num_waves = num_experts.div_ceil(slot_count);

            for &(tokens, is_prefill) in &[(4usize, false), (20usize, true)] {
                let total_assign = tokens * top_k;
                let mut x_buf = device.buffer(tokens * d * 4).unwrap();
                let mut logits_buf = device.buffer(tokens * num_experts * 4).unwrap();
                x_buf
                    .write_f32(&prng_f32(tokens * d, 0x700 + tokens as u64, 2.0))
                    .unwrap();
                logits_buf
                    .write_f32(&prng_f32(tokens * num_experts, 0x800 + tokens as u64, 2.0))
                    .unwrap();

                let ws_full =
                    MoeGroupedWorkspace::allocate(&device, tokens, num_experts, top_k, d, inter)
                        .unwrap();
                let ws_stream =
                    MoeGroupedWorkspace::allocate(&device, tokens, slot_count, top_k, d, inter)
                        .unwrap();
                let mut stream_ws =
                    MoeStreamWorkspace::allocate(&device, tokens, top_k, d).unwrap();
                let scratch_full =
                    MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, d, inter)
                        .unwrap();
                let scratch_stream =
                    MoeTensorPrefillScratch::allocate_with_inter(&device, tokens, top_k, d, inter)
                        .unwrap();

                let enc_r = device.encode().unwrap();
                encode_moe_route_topk(
                    &enc_r,
                    &logits_buf,
                    None,
                    &ws_full.topk_ids,
                    &ws_full.topk_weights,
                    tokens,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    3.998,
                    true,
                )
                .unwrap();
                enc_r.finish().unwrap();

                let ids = ws_full.topk_ids.read_u32().unwrap();
                let wts = ws_full.topk_weights.read_f32().unwrap();
                let mut stream_wts = ws_stream.topk_weights.clone();
                stream_wts.write_f32(&wts).unwrap();

                let out_full = device.buffer(tokens * d * 4).unwrap();
                let enc_f = device.encode().unwrap();
                if !is_prefill {
                    encode_moe_indirect_gemv_with_epilogue(
                        &enc_f,
                        &x_buf,
                        full_pool.w13_view(),
                        full_pool.w2_view(),
                        &ws_full,
                        tokens,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        clamped,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap();
                } else if device.supports_moe_tensor_gemm() {
                    encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue(
                        &enc_f,
                        &x_buf,
                        None,
                        full_pool.w13_view(),
                        full_pool.w2_view(),
                        &ws_full,
                        &scratch_full,
                        tokens,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        clamped,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap();
                } else {
                    encode_moe_bucketed_gemm_with_epilogue(
                        &enc_f,
                        &x_buf,
                        full_pool.w13_view(),
                        full_pool.w2_view(),
                        &ws_full,
                        tokens,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        clamped,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap();
                }
                enc_f.finish().unwrap();
                let ref_out = out_full.read_f32().unwrap();

                let mut ey_bf16 = false;
                for wave_idx in 0..num_waves {
                    let start = wave_idx * slot_count;
                    let end = (start + slot_count).min(num_experts);
                    let pairs: Vec<(u32, u32)> = (start..end)
                        .enumerate()
                        .map(|(s, eid)| (eid as u32, s as u32))
                        .collect();
                    load_range(&mut pool, &pairs);
                    let (w_slots, w_assign) = remap_wave(&ids, &pairs);
                    stream_ws.write_wave_topk_ids(wave_idx, &w_slots).unwrap();

                    let enc_w = device.encode().unwrap();
                    ey_bf16 = if !is_prefill {
                        encode_moe_indirect_gemv_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_buf,
                            pool.w13_view(),
                            pool.w2_view(),
                            &ws_stream,
                            tokens,
                            slot_count,
                            top_k,
                            w_assign,
                            d,
                            inter,
                            clamped,
                        )
                        .unwrap()
                    } else if device.supports_moe_tensor_gemm() {
                        encode_moe_bucketed_gemm_tensor_with_x_half_act_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_buf,
                            None,
                            pool.w13_view(),
                            pool.w2_view(),
                            &ws_stream,
                            &scratch_stream,
                            tokens,
                            slot_count,
                            top_k,
                            w_assign,
                            d,
                            inter,
                            clamped,
                        )
                        .unwrap()
                    } else {
                        encode_moe_bucketed_gemm_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_buf,
                            pool.w13_view(),
                            pool.w2_view(),
                            &ws_stream,
                            tokens,
                            slot_count,
                            top_k,
                            w_assign,
                            d,
                            inter,
                            clamped,
                        )
                        .unwrap()
                    };
                    if w_assign > 0 {
                        stream_ws
                            .encode_scatter_wave_y(
                                &enc_w,
                                stream_ws.wave_topk_buffer(wave_idx),
                                &ws_stream.assign_to_grouped,
                                &ws_stream.expert_y,
                                total_assign,
                                d,
                                ey_bf16,
                            )
                            .unwrap();
                    }
                    enc_w.finish().unwrap();
                }

                let out_stream = device.buffer(tokens * d * 4).unwrap();
                let enc_c = device.encode().unwrap();
                encode_moe_combine_canonical(
                    &enc_c,
                    &stream_ws.wave_expert_y,
                    &stream_ws.identity_assign_to_grouped,
                    tokens,
                    d,
                    top_k,
                    ey_bf16,
                    MoeCombineEpilogue::PlainOut(&out_stream),
                )
                .unwrap();
                enc_c.finish().unwrap();
                assert_eq!(
                    out_stream.read_f32().unwrap(),
                    ref_out,
                    "512-expert streamed wave (slots={slot_count}, T={tokens}, prefill={is_prefill}) must match FullResident bit-for-bit"
                );
            }
        }
    }
}
