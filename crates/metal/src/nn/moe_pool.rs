//! Model-agnostic GPU slot residency pools, shared split-expert staging,
//! double-buffered wave scratch, and `MTLSharedEvent` epoch fences for
//! streamed Mixture-of-Experts execution.

use mtl::prelude::{ProtocolObject, Retained};
use mtl::MTLSharedEvent;

use crate::darwin_vm;
use crate::io::IoWaitFence;
use crate::nn::loop_ops::MoeExpertWeights;
pub use crate::nn::loop_ops::{
    MOE_INTERLEAVE_W13_SLOTS_KERNEL, MOE_SCATTER_WAVE_Y_BF16_KERNEL, MOE_SCATTER_WAVE_Y_F32_KERNEL,
};
use crate::nn::moe::MoeW13Weights;
use crate::nn::{Buffer, Device, Encoder, GpuError};

/// Sentinel slot ID marking an out-of-wave or non-resident MoE assignment.
pub const SLOT_ABSENT: u32 = u32::MAX;

/// Physical storage layout for per-layer `w13` expert slots in [`MoeLayerSlotPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeW13Layout {
    /// Row-interleaved `[slots, 2 * intermediate_size, hidden_size]`.
    Interleaved,
    /// Separate contiguous `gate` and `up` `[slots, intermediate_size, hidden_size]` buffers
    /// (zero split-interleave staging).
    Split,
    /// Single contiguous `[slots, intermediate_size, hidden_size]` `w1` buffer (`0 B` `w3`,
    /// used with 2-matrix activations such as `ClampedSquaredRelu`).
    Single,
}

/// Per-expert byte-stride layout and storage format for one MoE layer's slot pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeSlotPrecision {
    /// Group-64 affine quantized experts (`Q3G64`, `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`).
    Affine {
        bits: u32,
        w13_packed_stride: usize,
        w13_sb_stride: usize,
        w2_packed_stride: usize,
        w2_sb_stride: usize,
    },
    /// OCP MXFP4 (`E2M1` nibbles + per-32 `UE8M0` `u8` scales, `0 B` biases).
    Mxfp4 {
        w13_packed_stride: usize,
        w13_scale_stride: usize,
        w2_packed_stride: usize,
        w2_scale_stride: usize,
    },
    /// Dense `BF16` experts.
    Bf16 { w13_stride: usize, w2_stride: usize },
    /// Dense `FP32` experts.
    F32 { w13_stride: usize, w2_stride: usize },
    /// Raw byte-addressed split `gate`, `up`, and `down` experts (e.g. block-quantized
    /// GGML `IQ1`/`IQ2` experts whose `gate`, `up`, and `down` tensors live in separate
    /// `[slot_count, ...]` buffers with 16-byte-aligned per-expert slot strides).
    RawSplit {
        gate_stride: usize,
        up_stride: usize,
        down_stride: usize,
    },
}

impl MoeSlotPrecision {
    /// Compute [`MoeSlotPrecision::Affine`] strides for interleaved gate+up
    /// (`2 * intermediate_size`) from `(bits, hidden_size, intermediate_size)`.
    pub fn from_affine_geometry(
        bits: u32,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<Self, GpuError> {
        Self::from_affine_geometry_with_layout(
            bits,
            hidden_size,
            intermediate_size,
            MoeW13Layout::Interleaved,
        )
    }

    /// Compute [`MoeSlotPrecision::Affine`] strides from
    /// `(bits, hidden_size, intermediate_size, w13_layout)`.
    pub fn from_affine_geometry_with_layout(
        bits: u32,
        hidden_size: usize,
        intermediate_size: usize,
        w13_layout: MoeW13Layout,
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
            3 => 6 * core::mem::size_of::<u32>(),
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
        let w13_rows = match w13_layout {
            MoeW13Layout::Single => intermediate_size,
            MoeW13Layout::Interleaved | MoeW13Layout::Split => {
                intermediate_size.checked_mul(2).ok_or_else(overflow)?
            }
        };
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
        let prec = Self::Affine {
            bits,
            w13_packed_stride,
            w13_sb_stride,
            w2_packed_stride,
            w2_sb_stride,
        };
        prec.validate()?;
        Ok(prec)
    }

    /// Compute [`MoeSlotPrecision::Mxfp4`] strides from `(hidden_size, intermediate_size, w13_layout)`.
    ///
    /// Enforces `in_features % 32 == 0` and `out_features * (in_features / 32) % 16 == 0`
    /// for both `w1`/`w13` and `w2` so every slot's `dst_offset % 16 == 0` with zero padding
    /// and `0 B` biases.
    pub fn from_mxfp4_geometry(
        hidden_size: usize,
        intermediate_size: usize,
        w13_layout: MoeW13Layout,
    ) -> Result<Self, GpuError> {
        if w13_layout == MoeW13Layout::Split {
            return Err(GpuError::Encode(
                "MXFP4 MoE slot pools do not support MoeW13Layout::Split".into(),
            ));
        }
        if hidden_size == 0
            || intermediate_size == 0
            || !hidden_size.is_multiple_of(32)
            || !intermediate_size.is_multiple_of(32)
        {
            return Err(GpuError::Encode(format!(
                "MXFP4 MoE slot geometry requires non-zero 32-aligned hidden_size ({hidden_size}) and intermediate_size ({intermediate_size})"
            )));
        }
        let overflow = || GpuError::Encode("MXFP4 MoE slot stride overflow".into());
        let w13_rows = match w13_layout {
            MoeW13Layout::Single => intermediate_size,
            MoeW13Layout::Interleaved | MoeW13Layout::Split => {
                intermediate_size.checked_mul(2).ok_or_else(overflow)?
            }
        };
        let w13_groups = hidden_size / 32;
        let w2_groups = intermediate_size / 32;
        let w13_scale_stride = w13_rows.checked_mul(w13_groups).ok_or_else(overflow)?;
        let w2_scale_stride = hidden_size.checked_mul(w2_groups).ok_or_else(overflow)?;
        if !w13_scale_stride.is_multiple_of(16) || !w2_scale_stride.is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "MXFP4 MoE slot scale stride must satisfy out_features * (in_features / 32) % 16 == 0 for 16-byte slot alignment (w13={w13_scale_stride}, w2={w2_scale_stride})"
            )));
        }
        let w13_packed_stride = w13_scale_stride.checked_mul(16).ok_or_else(overflow)?;
        let w2_packed_stride = w2_scale_stride.checked_mul(16).ok_or_else(overflow)?;
        let prec = Self::Mxfp4 {
            w13_packed_stride,
            w13_scale_stride,
            w2_packed_stride,
            w2_scale_stride,
        };
        prec.validate()?;
        Ok(prec)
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
        let prec = Self::Bf16 {
            w13_stride,
            w2_stride,
        };
        prec.validate()?;
        Ok(prec)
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
        let prec = Self::F32 {
            w13_stride,
            w2_stride,
        };
        prec.validate()?;
        Ok(prec)
    }

    /// Compute [`MoeSlotPrecision::RawSplit`] from per-expert raw byte lengths,
    /// rounding each slot stride up to 16 bytes for hardware DMA alignment.
    pub fn from_raw_split_bytes(
        gate_bytes: usize,
        up_bytes: usize,
        down_bytes: usize,
    ) -> Result<Self, GpuError> {
        if gate_bytes == 0 || up_bytes == 0 || down_bytes == 0 {
            return Err(GpuError::Encode(
                "RawSplit MoE slot geometry requires non-zero gate, up, and down byte lengths"
                    .into(),
            ));
        }
        let align16 = |n: usize| -> Result<usize, GpuError> {
            n.checked_add(15)
                .map(|v| v & !15usize)
                .ok_or_else(|| GpuError::Encode("RawSplit MoE slot stride overflow".into()))
        };
        let prec = Self::RawSplit {
            gate_stride: align16(gate_bytes)?,
            up_stride: align16(up_bytes)?,
            down_stride: align16(down_bytes)?,
        };
        prec.validate()?;
        Ok(prec)
    }

    /// Compute 2-matrix [`MoeSlotPrecision::RawSplit`] (`gate_stride == 0`) from per-expert
    /// raw `up` and `down` byte lengths, rounding each slot stride up to 16 bytes.
    pub fn from_raw_single_bytes(up_bytes: usize, down_bytes: usize) -> Result<Self, GpuError> {
        if up_bytes == 0 || down_bytes == 0 {
            return Err(GpuError::Encode(
                "RawSplit 2-matrix MoE slot geometry requires non-zero up and down byte lengths"
                    .into(),
            ));
        }
        let align16 = |n: usize| -> Result<usize, GpuError> {
            n.checked_add(15)
                .map(|v| v & !15usize)
                .ok_or_else(|| GpuError::Encode("RawSplit MoE slot stride overflow".into()))
        };
        let prec = Self::RawSplit {
            gate_stride: 0,
            up_stride: align16(up_bytes)?,
            down_stride: align16(down_bytes)?,
        };
        prec.validate()?;
        Ok(prec)
    }

    /// Number of raw weight matrices (`Some(2)` for `gate_stride == 0`, `Some(3)` for split raw).
    pub const fn raw_matrix_count(&self) -> Option<usize> {
        match *self {
            Self::RawSplit { gate_stride: 0, .. } => Some(2),
            Self::RawSplit { .. } => Some(3),
            _ => None,
        }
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
            Self::Mxfp4 {
                w13_packed_stride,
                w13_scale_stride,
                w2_packed_stride,
                w2_scale_stride,
            } => w13_packed_stride
                .checked_add(w13_scale_stride)
                .and_then(|w13| {
                    w2_packed_stride
                        .checked_add(w2_scale_stride)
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
            Self::RawSplit {
                gate_stride,
                up_stride,
                down_stride,
            } => gate_stride
                .checked_add(up_stride)
                .and_then(|s| s.checked_add(down_stride))
                .ok_or_else(overflow),
        }
    }

    /// Validate bit width and strict 16-byte alignment of all per-expert slot strides
    /// (without padding, since stacked Metal kernels index `slot * stride` contiguously).
    pub fn validate(&self) -> Result<(), GpuError> {
        const SLOT_STRIDE_ALIGN_BYTES: usize = 16;
        match *self {
            Self::Affine {
                bits,
                w13_packed_stride,
                w13_sb_stride,
                w2_packed_stride,
                w2_sb_stride,
            } => {
                if !matches!(bits, 3 | 4 | 5 | 6 | 8) {
                    return Err(GpuError::Encode(format!(
                        "unsupported affine MoE bit width {bits}"
                    )));
                }
                if w13_packed_stride == 0
                    || w13_sb_stride == 0
                    || w2_packed_stride == 0
                    || w2_sb_stride == 0
                    || !w13_packed_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w2_packed_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w13_sb_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w2_sb_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                {
                    return Err(GpuError::Encode(
                        "invalid or non-16-byte-aligned affine MoE slot strides".into(),
                    ));
                }
            }
            Self::Mxfp4 {
                w13_packed_stride,
                w13_scale_stride,
                w2_packed_stride,
                w2_scale_stride,
            } => {
                if w13_packed_stride == 0
                    || w13_scale_stride == 0
                    || w2_packed_stride == 0
                    || w2_scale_stride == 0
                    || !w13_packed_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w13_scale_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w2_packed_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w2_scale_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                {
                    return Err(GpuError::Encode(
                        "invalid or non-16-byte-aligned MXFP4 MoE slot strides".into(),
                    ));
                }
            }
            Self::Bf16 {
                w13_stride,
                w2_stride,
            } => {
                if w13_stride == 0
                    || w2_stride == 0
                    || !w13_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w2_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                {
                    return Err(GpuError::Encode(
                        "invalid or non-16-byte-aligned BF16 MoE slot strides".into(),
                    ));
                }
            }
            Self::F32 {
                w13_stride,
                w2_stride,
            } => {
                if w13_stride == 0
                    || w2_stride == 0
                    || !w13_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !w2_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                {
                    return Err(GpuError::Encode(
                        "invalid or non-16-byte-aligned FP32 MoE slot strides".into(),
                    ));
                }
            }
            Self::RawSplit {
                gate_stride,
                up_stride,
                down_stride,
            } => {
                if up_stride == 0
                    || down_stride == 0
                    || !gate_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !up_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                    || !down_stride.is_multiple_of(SLOT_STRIDE_ALIGN_BYTES)
                {
                    return Err(GpuError::Encode(
                        "invalid or non-16-byte-aligned RawSplit MoE slot strides".into(),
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
    /// OCP MXFP4 quantized slot byte offsets (`packed`, `scales`; `0 B` biases).
    Mxfp4 {
        packed_offset: usize,
        packed_bytes: usize,
        scales_offset: usize,
        scales_bytes: usize,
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
    /// OCP MXFP4 destination buffers and slot byte offsets (`0 B` biases).
    Mxfp4 {
        packed: &'a Buffer,
        packed_offset: usize,
        packed_bytes: usize,
        scales: &'a Buffer,
        scales_offset: usize,
        scales_bytes: usize,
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
    SplitAffine {
        bits: u32,
        w13_gate_packed: Buffer,
        w13_gate_scales: Buffer,
        w13_gate_biases: Buffer,
        w13_up_packed: Buffer,
        w13_up_scales: Buffer,
        w13_up_biases: Buffer,
        w2_packed: Buffer,
        w2_scales: Buffer,
        w2_biases: Buffer,
    },
    SingleMxfp4 {
        w1_packed: Buffer,
        w1_scales: Buffer,
        w2_packed: Buffer,
        w2_scales: Buffer,
    },
    Mxfp4 {
        w13_packed: Buffer,
        w13_scales: Buffer,
        w2_packed: Buffer,
        w2_scales: Buffer,
    },
    SingleAffine {
        bits: u32,
        w1_packed: Buffer,
        w1_scales: Buffer,
        w1_biases: Buffer,
        w2_packed: Buffer,
        w2_scales: Buffer,
        w2_biases: Buffer,
    },
    SingleBf16 {
        w1_weight: Buffer,
        w2_weight: Buffer,
    },
    SingleF32 {
        w1_weight: Buffer,
        w2_weight: Buffer,
    },
    Bf16 {
        w13_weight: Buffer,
        w2_weight: Buffer,
    },
    SplitBf16 {
        w13_gate_weight: Buffer,
        w13_up_weight: Buffer,
        w2_weight: Buffer,
    },
    F32 {
        w13_weight: Buffer,
        w2_weight: Buffer,
    },
    SplitF32 {
        w13_gate_weight: Buffer,
        w13_up_weight: Buffer,
        w2_weight: Buffer,
    },
    RawSplit {
        gate: Buffer,
        up: Buffer,
        down: Buffer,
    },
    SingleRaw {
        up: Buffer,
        down: Buffer,
    },
}

/// Backing-memory policy for [`MoeLayerSlotPool`] allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoePoolBackingPolicy {
    /// Identity-capacity lazy pool (`slot_count == num_experts`): uses
    /// demand-paged `MAP_ANON` + untracked `newBufferWithBytesNoCopy` for
    /// buffers `<= MAX_DEMAND_PAGED_NOCOPY_PAGES * os_page_size()` (`256 MiB`)
    /// so untouched slots fault `0 B`, automatically falling back to native
    /// untracked `MTLDevice::newBuffer` above that physical page cap.
    DemandPagedIdentity,
    /// Bounded streamed pool (`slot_count < num_experts`): uses native
    /// `MTLDevice::newBuffer(STORAGE_MODE_SHARED | HAZARD_TRACKING_MODE_UNTRACKED)`
    /// (`IOGPUMemory`) to eliminate per-submit `IOGeneralMemoryDescriptor` walks.
    BoundedStreamed,
}

/// Persistent bounded GPU slot buffers (`[slot_count, ...]`) for one MoE layer's `w13` and `w2`.
///
/// Always allocated with `include_in_residency = false` and
/// `HAZARD_TRACKING_MODE_UNTRACKED`, and promoted into keep-alive /
/// `MTLResidencySet` via [`Self::include_in_residency`] once populated. Imposes
/// no 256-expert cap on `slot_count`.
pub struct MoeLayerSlotPool {
    slot_count: usize,
    precision: MoeSlotPrecision,
    w13_layout: MoeW13Layout,
    resident_bytes: usize,
    storage: MoePoolStorage,
}

fn alloc_slot_buffer(
    device: &Device,
    bytes: usize,
    backing: MoePoolBackingPolicy,
) -> Result<Buffer, GpuError> {
    let prefer_demand_paged = matches!(backing, MoePoolBackingPolicy::DemandPagedIdentity);
    let (buf, _, _) = darwin_vm::allocate_readonly_slot_buffer(device, bytes, prefer_demand_paged)?;
    Ok(buf)
}

impl MoeLayerSlotPool {
    /// Allocate demand-paged `[slot_count, ...]` interleaved `w13` and `w2` buffers on `device`.
    pub fn allocate(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
    ) -> Result<Self, GpuError> {
        Self::allocate_with_layout_and_backing(
            device,
            slot_count,
            precision,
            MoeW13Layout::Interleaved,
            MoePoolBackingPolicy::DemandPagedIdentity,
        )
    }

    /// Allocate demand-paged `[slot_count, ...]` native split `gate`/`up` and `w2` buffers on
    /// `device` (`shared_staging_bytes == 0`).
    pub fn allocate_split(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
    ) -> Result<Self, GpuError> {
        Self::allocate_with_layout_and_backing(
            device,
            slot_count,
            precision,
            MoeW13Layout::Split,
            MoePoolBackingPolicy::DemandPagedIdentity,
        )
    }

    /// Allocate `[slot_count, ...]` single-matrix `w1` (`0 B` `w3`, `0 B` staging)
    /// and `w2` buffers on `device` with `include_in_residency = false`.
    pub fn allocate_single(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
    ) -> Result<Self, GpuError> {
        Self::allocate_with_layout_and_backing(
            device,
            slot_count,
            precision,
            MoeW13Layout::Single,
            MoePoolBackingPolicy::DemandPagedIdentity,
        )
    }

    /// Allocate `[slot_count, ...]` single-matrix `w1` and `w2` buffers with an
    /// explicit [`MoePoolBackingPolicy`].
    pub fn allocate_single_with_backing(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
        backing: MoePoolBackingPolicy,
    ) -> Result<Self, GpuError> {
        Self::allocate_with_layout_and_backing(
            device,
            slot_count,
            precision,
            MoeW13Layout::Single,
            backing,
        )
    }

    /// Allocate `[slot_count, ...]` `w13` (`Interleaved`, `Split`, or `Single`)
    /// and `w2` buffers on `device` with `include_in_residency = false`.
    pub fn allocate_with_layout(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
        w13_layout: MoeW13Layout,
    ) -> Result<Self, GpuError> {
        Self::allocate_with_layout_and_backing(
            device,
            slot_count,
            precision,
            w13_layout,
            MoePoolBackingPolicy::DemandPagedIdentity,
        )
    }

    /// Allocate `[slot_count, ...]` `w13` and `w2` buffers with an explicit
    /// [`MoePoolBackingPolicy`].
    pub fn allocate_with_layout_and_backing(
        device: &Device,
        slot_count: usize,
        precision: MoeSlotPrecision,
        w13_layout: MoeW13Layout,
        backing: MoePoolBackingPolicy,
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
        let alloc = |bytes: usize| alloc_slot_buffer(device, bytes, backing);
        let storage = match (precision, w13_layout) {
            (
                MoeSlotPrecision::Affine {
                    bits,
                    w13_packed_stride,
                    w13_sb_stride,
                    w2_packed_stride,
                    w2_sb_stride,
                },
                MoeW13Layout::Interleaved,
            ) => MoePoolStorage::Affine {
                bits,
                w13_packed: alloc(
                    slot_count
                        .checked_mul(w13_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w13_scales: alloc(slot_count.checked_mul(w13_sb_stride).ok_or_else(overflow)?)?,
                w13_biases: alloc(slot_count.checked_mul(w13_sb_stride).ok_or_else(overflow)?)?,
                w2_packed: alloc(
                    slot_count
                        .checked_mul(w2_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_scales: alloc(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
                w2_biases: alloc(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::Affine {
                    bits,
                    w13_packed_stride,
                    w13_sb_stride,
                    w2_packed_stride,
                    w2_sb_stride,
                },
                MoeW13Layout::Split,
            ) => {
                if !w13_packed_stride.is_multiple_of(32) || !w13_sb_stride.is_multiple_of(32) {
                    return Err(GpuError::Encode(
                        "split affine MoE pool requires 16-byte-aligned per-half w13 strides"
                            .into(),
                    ));
                }
                let half_packed = w13_packed_stride / 2;
                let half_sb = w13_sb_stride / 2;
                MoePoolStorage::SplitAffine {
                    bits,
                    w13_gate_packed: alloc(
                        slot_count.checked_mul(half_packed).ok_or_else(overflow)?,
                    )?,
                    w13_gate_scales: alloc(slot_count.checked_mul(half_sb).ok_or_else(overflow)?)?,
                    w13_gate_biases: alloc(slot_count.checked_mul(half_sb).ok_or_else(overflow)?)?,
                    w13_up_packed: alloc(
                        slot_count.checked_mul(half_packed).ok_or_else(overflow)?,
                    )?,
                    w13_up_scales: alloc(slot_count.checked_mul(half_sb).ok_or_else(overflow)?)?,
                    w13_up_biases: alloc(slot_count.checked_mul(half_sb).ok_or_else(overflow)?)?,
                    w2_packed: alloc(
                        slot_count
                            .checked_mul(w2_packed_stride)
                            .ok_or_else(overflow)?,
                    )?,
                    w2_scales: alloc(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
                    w2_biases: alloc(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
                }
            }
            (
                MoeSlotPrecision::Affine {
                    bits,
                    w13_packed_stride,
                    w13_sb_stride,
                    w2_packed_stride,
                    w2_sb_stride,
                },
                MoeW13Layout::Single,
            ) => MoePoolStorage::SingleAffine {
                bits,
                w1_packed: alloc(
                    slot_count
                        .checked_mul(w13_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w1_scales: alloc(slot_count.checked_mul(w13_sb_stride).ok_or_else(overflow)?)?,
                w1_biases: alloc(slot_count.checked_mul(w13_sb_stride).ok_or_else(overflow)?)?,
                w2_packed: alloc(
                    slot_count
                        .checked_mul(w2_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_scales: alloc(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
                w2_biases: alloc(slot_count.checked_mul(w2_sb_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::Mxfp4 {
                    w13_packed_stride,
                    w13_scale_stride,
                    w2_packed_stride,
                    w2_scale_stride,
                },
                MoeW13Layout::Single,
            ) => MoePoolStorage::SingleMxfp4 {
                w1_packed: alloc(
                    slot_count
                        .checked_mul(w13_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w1_scales: alloc(
                    slot_count
                        .checked_mul(w13_scale_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_packed: alloc(
                    slot_count
                        .checked_mul(w2_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_scales: alloc(
                    slot_count
                        .checked_mul(w2_scale_stride)
                        .ok_or_else(overflow)?,
                )?,
            },
            (
                MoeSlotPrecision::Mxfp4 {
                    w13_packed_stride,
                    w13_scale_stride,
                    w2_packed_stride,
                    w2_scale_stride,
                },
                MoeW13Layout::Interleaved,
            ) => MoePoolStorage::Mxfp4 {
                w13_packed: alloc(
                    slot_count
                        .checked_mul(w13_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w13_scales: alloc(
                    slot_count
                        .checked_mul(w13_scale_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_packed: alloc(
                    slot_count
                        .checked_mul(w2_packed_stride)
                        .ok_or_else(overflow)?,
                )?,
                w2_scales: alloc(
                    slot_count
                        .checked_mul(w2_scale_stride)
                        .ok_or_else(overflow)?,
                )?,
            },
            (MoeSlotPrecision::Mxfp4 { .. }, MoeW13Layout::Split) => {
                return Err(GpuError::Encode(
                    "MXFP4 MoE slot pools do not support MoeW13Layout::Split".into(),
                ));
            }
            (
                MoeSlotPrecision::Bf16 {
                    w13_stride,
                    w2_stride,
                },
                MoeW13Layout::Single,
            ) => MoePoolStorage::SingleBf16 {
                w1_weight: alloc(slot_count.checked_mul(w13_stride).ok_or_else(overflow)?)?,
                w2_weight: alloc(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::F32 {
                    w13_stride,
                    w2_stride,
                },
                MoeW13Layout::Single,
            ) => MoePoolStorage::SingleF32 {
                w1_weight: alloc(slot_count.checked_mul(w13_stride).ok_or_else(overflow)?)?,
                w2_weight: alloc(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::Bf16 {
                    w13_stride,
                    w2_stride,
                },
                MoeW13Layout::Interleaved,
            ) => MoePoolStorage::Bf16 {
                w13_weight: alloc(slot_count.checked_mul(w13_stride).ok_or_else(overflow)?)?,
                w2_weight: alloc(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::Bf16 {
                    w13_stride,
                    w2_stride,
                },
                MoeW13Layout::Split,
            ) => {
                if !w13_stride.is_multiple_of(32) {
                    return Err(GpuError::Encode(
                        "split BF16 MoE pool requires 16-byte-aligned per-half w13 stride".into(),
                    ));
                }
                let half_stride = w13_stride / 2;
                MoePoolStorage::SplitBf16 {
                    w13_gate_weight: alloc(
                        slot_count.checked_mul(half_stride).ok_or_else(overflow)?,
                    )?,
                    w13_up_weight: alloc(
                        slot_count.checked_mul(half_stride).ok_or_else(overflow)?,
                    )?,
                    w2_weight: alloc(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
                }
            }
            (
                MoeSlotPrecision::F32 {
                    w13_stride,
                    w2_stride,
                },
                MoeW13Layout::Interleaved,
            ) => MoePoolStorage::F32 {
                w13_weight: alloc(slot_count.checked_mul(w13_stride).ok_or_else(overflow)?)?,
                w2_weight: alloc(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::F32 {
                    w13_stride,
                    w2_stride,
                },
                MoeW13Layout::Split,
            ) => {
                if !w13_stride.is_multiple_of(32) {
                    return Err(GpuError::Encode(
                        "split FP32 MoE pool requires 16-byte-aligned per-half w13 stride".into(),
                    ));
                }
                let half_stride = w13_stride / 2;
                MoePoolStorage::SplitF32 {
                    w13_gate_weight: alloc(
                        slot_count.checked_mul(half_stride).ok_or_else(overflow)?,
                    )?,
                    w13_up_weight: alloc(
                        slot_count.checked_mul(half_stride).ok_or_else(overflow)?,
                    )?,
                    w2_weight: alloc(slot_count.checked_mul(w2_stride).ok_or_else(overflow)?)?,
                }
            }
            (
                MoeSlotPrecision::RawSplit {
                    gate_stride: 0,
                    up_stride,
                    down_stride,
                },
                MoeW13Layout::Single,
            ) => MoePoolStorage::SingleRaw {
                up: alloc(slot_count.checked_mul(up_stride).ok_or_else(overflow)?)?,
                down: alloc(slot_count.checked_mul(down_stride).ok_or_else(overflow)?)?,
            },
            (
                MoeSlotPrecision::RawSplit {
                    gate_stride,
                    up_stride,
                    down_stride,
                },
                MoeW13Layout::Split,
            ) => {
                if gate_stride == 0 {
                    return Err(GpuError::Encode(
                        "2-matrix RawSplit (gate_stride == 0) MoE slot pool requires MoeW13Layout::Single".into(),
                    ));
                }
                MoePoolStorage::RawSplit {
                    gate: alloc(slot_count.checked_mul(gate_stride).ok_or_else(overflow)?)?,
                    up: alloc(slot_count.checked_mul(up_stride).ok_or_else(overflow)?)?,
                    down: alloc(slot_count.checked_mul(down_stride).ok_or_else(overflow)?)?,
                }
            }
            (
                MoeSlotPrecision::RawSplit { gate_stride, .. },
                MoeW13Layout::Interleaved | MoeW13Layout::Single,
            ) => {
                let expected = if gate_stride == 0 {
                    "MoeW13Layout::Single"
                } else {
                    "MoeW13Layout::Split"
                };
                return Err(GpuError::Encode(format!(
                    "RawSplit MoE slot pool requires {expected}"
                )));
            }
        };
        Ok(Self {
            slot_count,
            precision,
            w13_layout,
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

    /// Physical `w13` storage layout (`Interleaved` or `Split`).
    pub const fn w13_layout(&self) -> MoeW13Layout {
        self.w13_layout
    }

    /// Total GPU memory allocated across all `w13` and `w2` slot buffers in bytes.
    pub const fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Re-include all backing buffers of this layer pool in `device`'s keep-alive
    /// heartbeat and active unattached `MTLResidencySet` after verified in-place
    /// `FullResident` promotion.
    pub fn include_in_residency(&self, device: &Device) {
        match &self.storage {
            MoePoolStorage::Affine {
                w13_packed,
                w13_scales,
                w13_biases,
                w2_packed,
                w2_scales,
                w2_biases,
                ..
            } => {
                for buf in [
                    w13_packed, w13_scales, w13_biases, w2_packed, w2_scales, w2_biases,
                ] {
                    device.include_residency_buffer(buf);
                }
            }
            MoePoolStorage::SplitAffine {
                w13_gate_packed,
                w13_gate_scales,
                w13_gate_biases,
                w13_up_packed,
                w13_up_scales,
                w13_up_biases,
                w2_packed,
                w2_scales,
                w2_biases,
                ..
            } => {
                for buf in [
                    w13_gate_packed,
                    w13_gate_scales,
                    w13_gate_biases,
                    w13_up_packed,
                    w13_up_scales,
                    w13_up_biases,
                    w2_packed,
                    w2_scales,
                    w2_biases,
                ] {
                    device.include_residency_buffer(buf);
                }
            }
            MoePoolStorage::SingleAffine {
                w1_packed,
                w1_scales,
                w1_biases,
                w2_packed,
                w2_scales,
                w2_biases,
                ..
            } => {
                for buf in [
                    w1_packed, w1_scales, w1_biases, w2_packed, w2_scales, w2_biases,
                ] {
                    device.include_residency_buffer(buf);
                }
            }
            MoePoolStorage::SingleMxfp4 {
                w1_packed,
                w1_scales,
                w2_packed,
                w2_scales,
            } => {
                for buf in [w1_packed, w1_scales, w2_packed, w2_scales] {
                    device.include_residency_buffer(buf);
                }
            }
            MoePoolStorage::Mxfp4 {
                w13_packed,
                w13_scales,
                w2_packed,
                w2_scales,
            } => {
                for buf in [w13_packed, w13_scales, w2_packed, w2_scales] {
                    device.include_residency_buffer(buf);
                }
            }
            MoePoolStorage::SingleBf16 {
                w1_weight,
                w2_weight,
            }
            | MoePoolStorage::SingleF32 {
                w1_weight,
                w2_weight,
            } => {
                device.include_residency_buffer(w1_weight);
                device.include_residency_buffer(w2_weight);
            }
            MoePoolStorage::Bf16 {
                w13_weight,
                w2_weight,
            }
            | MoePoolStorage::F32 {
                w13_weight,
                w2_weight,
            } => {
                device.include_residency_buffer(w13_weight);
                device.include_residency_buffer(w2_weight);
            }
            MoePoolStorage::SplitBf16 {
                w13_gate_weight,
                w13_up_weight,
                w2_weight,
            }
            | MoePoolStorage::SplitF32 {
                w13_gate_weight,
                w13_up_weight,
                w2_weight,
            } => {
                device.include_residency_buffer(w13_gate_weight);
                device.include_residency_buffer(w13_up_weight);
                device.include_residency_buffer(w2_weight);
            }
            MoePoolStorage::RawSplit { gate, up, down } => {
                device.include_residency_buffer(gate);
                device.include_residency_buffer(up);
                device.include_residency_buffer(down);
            }
            MoePoolStorage::SingleRaw { up, down } => {
                device.include_residency_buffer(up);
                device.include_residency_buffer(down);
            }
        }
    }

    /// Borrow stacked `[slot_count, ...]` `(gate, up, down)` buffers for a [`MoeSlotPrecision::RawSplit`] 3-matrix pool.
    pub fn raw_split_buffers(&self) -> Result<(&Buffer, &Buffer, &Buffer), GpuError> {
        match &self.storage {
            MoePoolStorage::RawSplit { gate, up, down } => Ok((gate, up, down)),
            _ => Err(GpuError::Encode(
                "raw_split_buffers requires 3-matrix MoeSlotPrecision::RawSplit with MoeW13Layout::Split".into(),
            )),
        }
    }

    /// Borrow stacked `[slot_count, ...]` `(up, down)` buffers for a 2-matrix [`MoeSlotPrecision::RawSplit`] (`gate_stride == 0`) pool.
    pub fn raw_single_buffers(&self) -> Result<(&Buffer, &Buffer), GpuError> {
        match &self.storage {
            MoePoolStorage::SingleRaw { up, down } => Ok((up, down)),
            _ => Err(GpuError::Encode(
                "raw_single_buffers requires 2-matrix MoeSlotPrecision::RawSplit (gate_stride == 0) with MoeW13Layout::Single".into(),
            )),
        }
    }

    /// Borrow stacked `[slot_count, ...]` interleaved `w13` expert weights for MoE GEMV/GEMM dispatch.
    ///
    /// Panics if called on a [`MoeW13Layout::Split`] pool; use [`Self::w13_split_view`] or
    /// [`Self::w13_weights_view`] for split pools.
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
            MoePoolStorage::Mxfp4 {
                w13_packed,
                w13_scales,
                ..
            } => MoeExpertWeights::Mxfp4 {
                packed: w13_packed,
                scales: w13_scales,
            },
            MoePoolStorage::Bf16 { w13_weight, .. } => {
                MoeExpertWeights::Bf16 { weight: w13_weight }
            }
            MoePoolStorage::F32 { w13_weight, .. } => MoeExpertWeights::F32 { weight: w13_weight },
            MoePoolStorage::SplitAffine { .. }
            | MoePoolStorage::SplitBf16 { .. }
            | MoePoolStorage::SplitF32 { .. }
            | MoePoolStorage::SingleAffine { .. }
            | MoePoolStorage::SingleMxfp4 { .. }
            | MoePoolStorage::SingleBf16 { .. }
            | MoePoolStorage::SingleF32 { .. }
            | MoePoolStorage::RawSplit { .. }
            | MoePoolStorage::SingleRaw { .. } => {
                panic!("w13_view requires MoeW13Layout::Interleaved; use w13_split_view, w1_view, raw_split_buffers, or raw_single_buffers")
            }
        }
    }

    /// Borrow stacked `[slot_count, ...]` single-matrix `w1` weights (`MoeW13Layout::Single`).
    pub fn w1_view(&self) -> Result<MoeExpertWeights<'_>, GpuError> {
        match &self.storage {
            MoePoolStorage::SingleMxfp4 {
                w1_packed,
                w1_scales,
                ..
            } => Ok(MoeExpertWeights::Mxfp4 {
                packed: w1_packed,
                scales: w1_scales,
            }),
            MoePoolStorage::SingleAffine {
                bits,
                w1_packed,
                w1_scales,
                w1_biases,
                ..
            } => Ok(MoeExpertWeights::Affine {
                bits: *bits,
                packed: w1_packed,
                scales: w1_scales,
                biases: w1_biases,
            }),
            MoePoolStorage::SingleBf16 { w1_weight, .. } => {
                Ok(MoeExpertWeights::Bf16 { weight: w1_weight })
            }
            MoePoolStorage::SingleF32 { w1_weight, .. } => {
                Ok(MoeExpertWeights::F32 { weight: w1_weight })
            }
            _ => Err(GpuError::Encode(
                "w1_view requires MoeW13Layout::Single".into(),
            )),
        }
    }

    /// Borrow stacked `[slot_count, ...]` native split `gate` + `up` [`MoeW13Weights`] view.
    ///
    /// Returns `Err(GpuError::Encode(_))` when this pool uses [`MoeW13Layout::Interleaved`].
    pub fn w13_split_view(&self) -> Result<MoeW13Weights<'_>, GpuError> {
        match &self.storage {
            MoePoolStorage::SplitAffine {
                bits,
                w13_gate_packed,
                w13_gate_scales,
                w13_gate_biases,
                w13_up_packed,
                w13_up_scales,
                w13_up_biases,
                ..
            } => Ok(MoeW13Weights::SplitAffine {
                bits: *bits,
                gate_packed: w13_gate_packed,
                gate_scales: w13_gate_scales,
                gate_biases: w13_gate_biases,
                up_packed: w13_up_packed,
                up_scales: w13_up_scales,
                up_biases: w13_up_biases,
            }),
            MoePoolStorage::SplitBf16 {
                w13_gate_weight,
                w13_up_weight,
                ..
            } => Ok(MoeW13Weights::SplitBf16 {
                gate: w13_gate_weight,
                up: w13_up_weight,
            }),
            MoePoolStorage::SplitF32 {
                w13_gate_weight,
                w13_up_weight,
                ..
            } => Ok(MoeW13Weights::SplitF32 {
                gate: w13_gate_weight,
                up: w13_up_weight,
            }),
            MoePoolStorage::Affine { .. }
            | MoePoolStorage::Bf16 { .. }
            | MoePoolStorage::F32 { .. }
            | MoePoolStorage::Mxfp4 { .. }
            | MoePoolStorage::SingleAffine { .. }
            | MoePoolStorage::SingleMxfp4 { .. }
            | MoePoolStorage::SingleBf16 { .. }
            | MoePoolStorage::SingleF32 { .. }
            | MoePoolStorage::RawSplit { .. }
            | MoePoolStorage::SingleRaw { .. } => Err(GpuError::Encode(
                "w13_split_view requires MoeW13Layout::Split".into(),
            )),
        }
    }

    /// Borrow stacked `[slot_count, ...]` `w13` weights as [`MoeW13Weights`] for any layout.
    pub fn w13_weights_view(&self) -> MoeW13Weights<'_> {
        if let Ok(single) = self.w1_view() {
            return MoeW13Weights::Single(single);
        }
        match self.w13_split_view() {
            Ok(split) => split,
            Err(_) => MoeW13Weights::Interleaved(self.w13_view()),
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
            }
            | MoePoolStorage::SplitAffine {
                bits,
                w2_packed,
                w2_scales,
                w2_biases,
                ..
            }
            | MoePoolStorage::SingleAffine {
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
            MoePoolStorage::SingleMxfp4 {
                w2_packed,
                w2_scales,
                ..
            }
            | MoePoolStorage::Mxfp4 {
                w2_packed,
                w2_scales,
                ..
            } => MoeExpertWeights::Mxfp4 {
                packed: w2_packed,
                scales: w2_scales,
            },
            MoePoolStorage::Bf16 { w2_weight, .. }
            | MoePoolStorage::SplitBf16 { w2_weight, .. }
            | MoePoolStorage::SingleBf16 { w2_weight, .. } => {
                MoeExpertWeights::Bf16 { weight: w2_weight }
            }
            MoePoolStorage::F32 { w2_weight, .. }
            | MoePoolStorage::SplitF32 { w2_weight, .. }
            | MoePoolStorage::SingleF32 { w2_weight, .. } => {
                MoeExpertWeights::F32 { weight: w2_weight }
            }
            MoePoolStorage::RawSplit { .. } | MoePoolStorage::SingleRaw { .. } => {
                panic!("w2_view is not supported for RawSplit/SingleRaw; use raw_split_buffers or raw_single_buffers")
            }
        }
    }

    /// Byte offsets for `slot` inside interleaved `w13`.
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
            MoeSlotPrecision::Mxfp4 {
                w13_packed_stride,
                w13_scale_stride,
                ..
            } => Ok(MoeSlotOffsets::Mxfp4 {
                packed_offset: slot * w13_packed_stride,
                packed_bytes: w13_packed_stride,
                scales_offset: slot * w13_scale_stride,
                scales_bytes: w13_scale_stride,
            }),
            MoeSlotPrecision::Bf16 { w13_stride, .. }
            | MoeSlotPrecision::F32 { w13_stride, .. } => Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * w13_stride,
                weight_bytes: w13_stride,
            }),
            MoeSlotPrecision::RawSplit { .. } => Err(GpuError::Encode(
                "w13_slot_offsets requires interleaved precision; use w13_gate_slot_offsets/w13_up_slot_offsets".into(),
            )),
        }
    }

    /// Byte offsets for `slot` inside `gate` of a [`MoeW13Layout::Split`] pool.
    pub fn w13_gate_slot_offsets(&self, slot: usize) -> Result<MoeSlotOffsets, GpuError> {
        if let MoeSlotPrecision::RawSplit { gate_stride, .. } = self.precision {
            if self.w13_layout != MoeW13Layout::Split || gate_stride == 0 {
                return Err(GpuError::Encode(
                    "w13_gate_slot_offsets requires MoeW13Layout::Split with non-zero gate_stride"
                        .into(),
                ));
            }
            if slot >= self.slot_count {
                return Err(GpuError::Encode(format!(
                    "w13 gate slot {slot} out of bounds for slot_count {}",
                    self.slot_count
                )));
            }
            return Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * gate_stride,
                weight_bytes: gate_stride,
            });
        }
        self.w13_half_slot_offsets(slot)
    }

    /// Byte offsets for `slot` inside `up` of a [`MoeW13Layout::Split`] pool.
    pub fn w13_up_slot_offsets(&self, slot: usize) -> Result<MoeSlotOffsets, GpuError> {
        if let MoeSlotPrecision::RawSplit { up_stride, .. } = self.precision {
            if self.w13_layout != MoeW13Layout::Split {
                return Err(GpuError::Encode(
                    "w13_up_slot_offsets requires MoeW13Layout::Split".into(),
                ));
            }
            if slot >= self.slot_count {
                return Err(GpuError::Encode(format!(
                    "w13 up slot {slot} out of bounds for slot_count {}",
                    self.slot_count
                )));
            }
            return Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * up_stride,
                weight_bytes: up_stride,
            });
        }
        self.w13_half_slot_offsets(slot)
    }

    /// Byte offsets for `slot` inside a [`MoeW13Layout::Single`] `w1` pool (`0 B` `w3`).
    pub fn w1_slot_offsets(&self, slot: usize) -> Result<MoeSlotOffsets, GpuError> {
        if self.w13_layout != MoeW13Layout::Single {
            return Err(GpuError::Encode(
                "w1_slot_offsets requires MoeW13Layout::Single".into(),
            ));
        }
        if let MoeSlotPrecision::RawSplit {
            gate_stride: 0,
            up_stride,
            ..
        } = self.precision
        {
            if slot >= self.slot_count {
                return Err(GpuError::Encode(format!(
                    "w1 slot {slot} out of bounds for slot_count {}",
                    self.slot_count
                )));
            }
            return Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * up_stride,
                weight_bytes: up_stride,
            });
        }
        self.w13_slot_offsets(slot)
    }

    /// Byte offsets for `slot` inside one half (`gate` or `up`) of a [`MoeW13Layout::Split`] pool.
    pub fn w13_half_slot_offsets(&self, slot: usize) -> Result<MoeSlotOffsets, GpuError> {
        if self.w13_layout != MoeW13Layout::Split {
            return Err(GpuError::Encode(
                "w13_half_slot_offsets requires MoeW13Layout::Split".into(),
            ));
        }
        if slot >= self.slot_count {
            return Err(GpuError::Encode(format!(
                "w13 split slot {slot} out of bounds for slot_count {}",
                self.slot_count
            )));
        }
        match self.precision {
            MoeSlotPrecision::Affine {
                w13_packed_stride,
                w13_sb_stride,
                ..
            } => {
                let half_packed = w13_packed_stride / 2;
                let half_sb = w13_sb_stride / 2;
                Ok(MoeSlotOffsets::Affine {
                    packed_offset: slot * half_packed,
                    packed_bytes: half_packed,
                    scales_offset: slot * half_sb,
                    scales_bytes: half_sb,
                    biases_offset: slot * half_sb,
                    biases_bytes: half_sb,
                })
            }
            MoeSlotPrecision::Mxfp4 {
                w13_packed_stride,
                w13_scale_stride,
                ..
            } => {
                let half_packed = w13_packed_stride / 2;
                let half_scales = w13_scale_stride / 2;
                Ok(MoeSlotOffsets::Mxfp4 {
                    packed_offset: slot * half_packed,
                    packed_bytes: half_packed,
                    scales_offset: slot * half_scales,
                    scales_bytes: half_scales,
                })
            }
            MoeSlotPrecision::Bf16 { w13_stride, .. }
            | MoeSlotPrecision::F32 { w13_stride, .. } => {
                let half_stride = w13_stride / 2;
                Ok(MoeSlotOffsets::Dense {
                    weight_offset: slot * half_stride,
                    weight_bytes: half_stride,
                })
            }
            MoeSlotPrecision::RawSplit {
                gate_stride,
                up_stride,
                ..
            } if gate_stride == up_stride => Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * gate_stride,
                weight_bytes: gate_stride,
            }),
            MoeSlotPrecision::RawSplit { .. } => Err(GpuError::Encode(
                "w13_half_slot_offsets is ambiguous when RawSplit gate_stride != up_stride; use w13_gate_slot_offsets/w13_up_slot_offsets".into(),
            )),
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
            MoeSlotPrecision::Mxfp4 {
                w2_packed_stride,
                w2_scale_stride,
                ..
            } => Ok(MoeSlotOffsets::Mxfp4 {
                packed_offset: slot * w2_packed_stride,
                packed_bytes: w2_packed_stride,
                scales_offset: slot * w2_scale_stride,
                scales_bytes: w2_scale_stride,
            }),
            MoeSlotPrecision::Bf16 { w2_stride, .. } | MoeSlotPrecision::F32 { w2_stride, .. } => {
                Ok(MoeSlotOffsets::Dense {
                    weight_offset: slot * w2_stride,
                    weight_bytes: w2_stride,
                })
            }
            MoeSlotPrecision::RawSplit { down_stride, .. } => Ok(MoeSlotOffsets::Dense {
                weight_offset: slot * down_stride,
                weight_bytes: down_stride,
            }),
        }
    }

    /// Borrowed destination [`Buffer`]s and byte offsets for DMA into interleaved `w13[slot]`.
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
                MoePoolStorage::Mxfp4 {
                    w13_packed,
                    w13_scales,
                    ..
                },
                MoeSlotOffsets::Mxfp4 {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Mxfp4 {
                packed: w13_packed,
                packed_offset,
                packed_bytes,
                scales: w13_scales,
                scales_offset,
                scales_bytes,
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
            (
                MoePoolStorage::SplitAffine { .. }
                | MoePoolStorage::SplitBf16 { .. }
                | MoePoolStorage::SplitF32 { .. }
                | MoePoolStorage::SingleAffine { .. }
                | MoePoolStorage::SingleMxfp4 { .. }
                | MoePoolStorage::SingleBf16 { .. }
                | MoePoolStorage::SingleF32 { .. }
                | MoePoolStorage::RawSplit { .. }
                | MoePoolStorage::SingleRaw { .. },
                _,
            ) => Err(GpuError::Encode(
                "w13_slot_target requires MoeW13Layout::Interleaved; use w13_gate_slot_target/w13_up_slot_target or w1_slot_target".into(),
            )),
            _ => unreachable!("precision matches storage"),
        }
    }

    /// Borrowed destination [`Buffer`]s and byte offsets for direct zero-staging DMA into
    /// `w1[slot]` of a [`MoeW13Layout::Single`] pool (`0 B` `w3`, `0 B` staging).
    pub fn w1_slot_target(&self, slot: usize) -> Result<MoeSlotWriteTarget<'_>, GpuError> {
        let offsets = self.w1_slot_offsets(slot)?;
        match (&self.storage, offsets) {
            (
                MoePoolStorage::SingleMxfp4 {
                    w1_packed,
                    w1_scales,
                    ..
                },
                MoeSlotOffsets::Mxfp4 {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Mxfp4 {
                packed: w1_packed,
                packed_offset,
                packed_bytes,
                scales: w1_scales,
                scales_offset,
                scales_bytes,
            }),
            (
                MoePoolStorage::SingleAffine {
                    bits,
                    w1_packed,
                    w1_scales,
                    w1_biases,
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
                packed: w1_packed,
                packed_offset,
                packed_bytes,
                scales: w1_scales,
                scales_offset,
                scales_bytes,
                biases: w1_biases,
                biases_offset,
                biases_bytes,
            }),
            (
                MoePoolStorage::SingleBf16 { w1_weight, .. }
                | MoePoolStorage::SingleF32 { w1_weight, .. }
                | MoePoolStorage::SingleRaw { up: w1_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Dense {
                weight: w1_weight,
                weight_offset,
                weight_bytes,
            }),
            _ => Err(GpuError::Encode(
                "w1_slot_target requires MoeW13Layout::Single".into(),
            )),
        }
    }

    /// Borrowed destination [`Buffer`]s and byte offsets for direct zero-staging DMA into
    /// `w13_gate[slot]` of a [`MoeW13Layout::Split`] pool.
    pub fn w13_gate_slot_target(&self, slot: usize) -> Result<MoeSlotWriteTarget<'_>, GpuError> {
        let offsets = self.w13_gate_slot_offsets(slot)?;
        match (&self.storage, offsets) {
            (
                MoePoolStorage::SplitAffine {
                    bits,
                    w13_gate_packed,
                    w13_gate_scales,
                    w13_gate_biases,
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
                packed: w13_gate_packed,
                packed_offset,
                packed_bytes,
                scales: w13_gate_scales,
                scales_offset,
                scales_bytes,
                biases: w13_gate_biases,
                biases_offset,
                biases_bytes,
            }),
            (
                MoePoolStorage::SplitBf16 {
                    w13_gate_weight, ..
                }
                | MoePoolStorage::SplitF32 {
                    w13_gate_weight, ..
                }
                | MoePoolStorage::RawSplit {
                    gate: w13_gate_weight,
                    ..
                },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Dense {
                weight: w13_gate_weight,
                weight_offset,
                weight_bytes,
            }),
            _ => Err(GpuError::Encode(
                "w13_gate_slot_target requires MoeW13Layout::Split".into(),
            )),
        }
    }

    /// Borrowed destination [`Buffer`]s and byte offsets for direct zero-staging DMA into
    /// `w13_up[slot]` of a [`MoeW13Layout::Split`] pool.
    pub fn w13_up_slot_target(&self, slot: usize) -> Result<MoeSlotWriteTarget<'_>, GpuError> {
        let offsets = self.w13_up_slot_offsets(slot)?;
        match (&self.storage, offsets) {
            (
                MoePoolStorage::SplitAffine {
                    bits,
                    w13_up_packed,
                    w13_up_scales,
                    w13_up_biases,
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
                packed: w13_up_packed,
                packed_offset,
                packed_bytes,
                scales: w13_up_scales,
                scales_offset,
                scales_bytes,
                biases: w13_up_biases,
                biases_offset,
                biases_bytes,
            }),
            (
                MoePoolStorage::SplitBf16 { w13_up_weight, .. }
                | MoePoolStorage::SplitF32 { w13_up_weight, .. }
                | MoePoolStorage::RawSplit {
                    up: w13_up_weight, ..
                },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Dense {
                weight: w13_up_weight,
                weight_offset,
                weight_bytes,
            }),
            _ => Err(GpuError::Encode(
                "w13_up_slot_target requires MoeW13Layout::Split".into(),
            )),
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
                }
                | MoePoolStorage::SplitAffine {
                    bits,
                    w2_packed,
                    w2_scales,
                    w2_biases,
                    ..
                }
                | MoePoolStorage::SingleAffine {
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
                MoePoolStorage::SingleMxfp4 {
                    w2_packed,
                    w2_scales,
                    ..
                }
                | MoePoolStorage::Mxfp4 {
                    w2_packed,
                    w2_scales,
                    ..
                },
                MoeSlotOffsets::Mxfp4 {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                },
            ) => Ok(MoeSlotWriteTarget::Mxfp4 {
                packed: w2_packed,
                packed_offset,
                packed_bytes,
                scales: w2_scales,
                scales_offset,
                scales_bytes,
            }),
            (
                MoePoolStorage::Bf16 { w2_weight, .. }
                | MoePoolStorage::SplitBf16 { w2_weight, .. }
                | MoePoolStorage::SingleBf16 { w2_weight, .. }
                | MoePoolStorage::F32 { w2_weight, .. }
                | MoePoolStorage::SplitF32 { w2_weight, .. }
                | MoePoolStorage::SingleF32 { w2_weight, .. }
                | MoePoolStorage::RawSplit {
                    down: w2_weight, ..
                }
                | MoePoolStorage::SingleRaw {
                    down: w2_weight, ..
                },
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

    /// Underlying `w13` packed buffer when interleaved affine.
    pub fn w13_packed_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w13_packed, .. } => Some(w13_packed),
            _ => None,
        }
    }

    /// Underlying `w13` scales buffer when interleaved affine.
    pub fn w13_scales_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w13_scales, .. } => Some(w13_scales),
            _ => None,
        }
    }

    /// Underlying `w13` biases buffer when interleaved affine.
    pub fn w13_biases_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w13_biases, .. } => Some(w13_biases),
            _ => None,
        }
    }

    /// Underlying `w13` dense weight buffer when interleaved `Bf16` or `F32`.
    pub fn w13_weight_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Bf16 { w13_weight, .. } | MoePoolStorage::F32 { w13_weight, .. } => {
                Some(w13_weight)
            }
            _ => None,
        }
    }

    /// Underlying `w2` packed buffer when affine (`Interleaved` or `Split`).
    pub fn w2_packed_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w2_packed, .. }
            | MoePoolStorage::SplitAffine { w2_packed, .. } => Some(w2_packed),
            _ => None,
        }
    }

    /// Underlying `w2` scales buffer when affine (`Interleaved` or `Split`).
    pub fn w2_scales_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w2_scales, .. }
            | MoePoolStorage::SplitAffine { w2_scales, .. } => Some(w2_scales),
            _ => None,
        }
    }

    /// Underlying `w2` biases buffer when affine (`Interleaved` or `Split`).
    pub fn w2_biases_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Affine { w2_biases, .. }
            | MoePoolStorage::SplitAffine { w2_biases, .. } => Some(w2_biases),
            _ => None,
        }
    }

    /// Underlying `w2` dense weight buffer when `Bf16`, `F32`, or `RawSplit`.
    pub fn w2_weight_buffer(&self) -> Option<&Buffer> {
        match &self.storage {
            MoePoolStorage::Bf16 { w2_weight, .. }
            | MoePoolStorage::SplitBf16 { w2_weight, .. }
            | MoePoolStorage::SingleBf16 { w2_weight, .. }
            | MoePoolStorage::F32 { w2_weight, .. }
            | MoePoolStorage::SplitF32 { w2_weight, .. }
            | MoePoolStorage::SingleF32 { w2_weight, .. }
            | MoePoolStorage::RawSplit {
                down: w2_weight, ..
            }
            | MoePoolStorage::SingleRaw {
                down: w2_weight, ..
            } => Some(w2_weight),
            MoePoolStorage::Affine { .. }
            | MoePoolStorage::SplitAffine { .. }
            | MoePoolStorage::SingleAffine { .. }
            | MoePoolStorage::SingleMxfp4 { .. }
            | MoePoolStorage::Mxfp4 { .. } => None,
        }
    }

    /// Write split `w13_gate` bytes into `slot` on host (for tests or host-side metadata normalization).
    pub fn write_w13_gate_slot_bytes(
        &mut self,
        slot: usize,
        packed_or_weight: &[u8],
        scales_and_biases: Option<(&[u8], &[u8])>,
    ) -> Result<(), GpuError> {
        let offsets = self.w13_gate_slot_offsets(slot)?;
        match (&mut self.storage, offsets, scales_and_biases) {
            (
                MoePoolStorage::SplitAffine {
                    w13_gate_packed,
                    w13_gate_scales,
                    w13_gate_biases,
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
                        "w13_gate affine slot byte length mismatch".into(),
                    ));
                }
                w13_gate_packed.write_range(packed_offset, packed_or_weight)?;
                w13_gate_scales.write_range(scales_offset, scales)?;
                w13_gate_biases.write_range(biases_offset, biases)
            }
            (
                MoePoolStorage::SplitBf16 {
                    w13_gate_weight, ..
                }
                | MoePoolStorage::SplitF32 {
                    w13_gate_weight, ..
                },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() != weight_bytes {
                    return Err(GpuError::Encode(
                        "w13_gate dense slot byte length mismatch".into(),
                    ));
                }
                w13_gate_weight.write_range(weight_offset, packed_or_weight)
            }
            (
                MoePoolStorage::RawSplit { gate, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() > weight_bytes {
                    return Err(GpuError::Encode(
                        "w13_gate RawSplit slot byte length exceeds stride".into(),
                    ));
                }
                gate.write_range(weight_offset, packed_or_weight)
            }
            _ => Err(GpuError::Encode(
                "write_w13_gate_slot_bytes format mismatch".into(),
            )),
        }
    }

    /// Write split `w13_up` bytes into `slot` on host (for tests or host-side metadata normalization).
    pub fn write_w13_up_slot_bytes(
        &mut self,
        slot: usize,
        packed_or_weight: &[u8],
        scales_and_biases: Option<(&[u8], &[u8])>,
    ) -> Result<(), GpuError> {
        let offsets = self.w13_up_slot_offsets(slot)?;
        match (&mut self.storage, offsets, scales_and_biases) {
            (
                MoePoolStorage::SplitAffine {
                    w13_up_packed,
                    w13_up_scales,
                    w13_up_biases,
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
                        "w13_up affine slot byte length mismatch".into(),
                    ));
                }
                w13_up_packed.write_range(packed_offset, packed_or_weight)?;
                w13_up_scales.write_range(scales_offset, scales)?;
                w13_up_biases.write_range(biases_offset, biases)
            }
            (
                MoePoolStorage::SplitBf16 { w13_up_weight, .. }
                | MoePoolStorage::SplitF32 { w13_up_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() != weight_bytes {
                    return Err(GpuError::Encode(
                        "w13_up dense slot byte length mismatch".into(),
                    ));
                }
                w13_up_weight.write_range(weight_offset, packed_or_weight)
            }
            (
                MoePoolStorage::RawSplit { up, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() > weight_bytes {
                    return Err(GpuError::Encode(
                        "w13_up RawSplit slot byte length exceeds stride".into(),
                    ));
                }
                up.write_range(weight_offset, packed_or_weight)
            }
            _ => Err(GpuError::Encode(
                "write_w13_up_slot_bytes format mismatch".into(),
            )),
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
            (
                MoePoolStorage::Mxfp4 {
                    w13_packed,
                    w13_scales,
                    ..
                },
                MoeSlotOffsets::Mxfp4 {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                },
                Some((scales, biases)),
            ) => {
                if packed_or_weight.len() != packed_bytes
                    || scales.len() != scales_bytes
                    || !biases.is_empty()
                {
                    return Err(GpuError::Encode(
                        "w13 mxfp4 slot byte length mismatch".into(),
                    ));
                }
                w13_packed.write_range(packed_offset, packed_or_weight)?;
                w13_scales.write_range(scales_offset, scales)
            }
            _ => Err(GpuError::Encode(
                "write_w13_slot_bytes format mismatch".into(),
            )),
        }
    }

    /// Write single-matrix `w1` bytes into `slot` on host (for tests or host-side fallbacks).
    ///
    /// For `MoeSlotPrecision::Mxfp4`, pass `Some((scales, &[]))` (biases are empty).
    pub fn write_w1_slot_bytes(
        &mut self,
        slot: usize,
        packed_or_weight: &[u8],
        scales_and_biases: Option<(&[u8], &[u8])>,
    ) -> Result<(), GpuError> {
        let offsets = self.w1_slot_offsets(slot)?;
        match (&mut self.storage, offsets, scales_and_biases) {
            (
                MoePoolStorage::SingleMxfp4 {
                    w1_packed,
                    w1_scales,
                    ..
                },
                MoeSlotOffsets::Mxfp4 {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                },
                Some((scales, biases)),
            ) => {
                if packed_or_weight.len() != packed_bytes
                    || scales.len() != scales_bytes
                    || !biases.is_empty()
                {
                    return Err(GpuError::Encode(
                        "w1 mxfp4 slot byte length mismatch".into(),
                    ));
                }
                w1_packed.write_range(packed_offset, packed_or_weight)?;
                w1_scales.write_range(scales_offset, scales)
            }
            (
                MoePoolStorage::SingleAffine {
                    w1_packed,
                    w1_scales,
                    w1_biases,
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
                        "w1 affine slot byte length mismatch".into(),
                    ));
                }
                w1_packed.write_range(packed_offset, packed_or_weight)?;
                w1_scales.write_range(scales_offset, scales)?;
                w1_biases.write_range(biases_offset, biases)
            }
            (
                MoePoolStorage::SingleBf16 { w1_weight, .. }
                | MoePoolStorage::SingleF32 { w1_weight, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() != weight_bytes {
                    return Err(GpuError::Encode(
                        "w1 dense slot byte length mismatch".into(),
                    ));
                }
                w1_weight.write_range(weight_offset, packed_or_weight)
            }
            (
                MoePoolStorage::SingleRaw { up, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() > weight_bytes {
                    return Err(GpuError::Encode(
                        "w1 SingleRaw slot byte length exceeds stride".into(),
                    ));
                }
                up.write_range(weight_offset, packed_or_weight)
            }
            _ => Err(GpuError::Encode(
                "write_w1_slot_bytes format mismatch".into(),
            )),
        }
    }

    /// Write `w2` bytes into `slot` on host (for tests or host-side fallbacks).
    ///
    /// For `MoeSlotPrecision::Mxfp4`, pass `Some((scales, &[]))` (biases are empty).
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
                }
                | MoePoolStorage::SplitAffine {
                    w2_packed,
                    w2_scales,
                    w2_biases,
                    ..
                }
                | MoePoolStorage::SingleAffine {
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
                MoePoolStorage::SingleMxfp4 {
                    w2_packed,
                    w2_scales,
                    ..
                }
                | MoePoolStorage::Mxfp4 {
                    w2_packed,
                    w2_scales,
                    ..
                },
                MoeSlotOffsets::Mxfp4 {
                    packed_offset,
                    packed_bytes,
                    scales_offset,
                    scales_bytes,
                },
                Some((scales, biases)),
            ) => {
                if packed_or_weight.len() != packed_bytes
                    || scales.len() != scales_bytes
                    || !biases.is_empty()
                {
                    return Err(GpuError::Encode(
                        "w2 mxfp4 slot byte length mismatch".into(),
                    ));
                }
                w2_packed.write_range(packed_offset, packed_or_weight)?;
                w2_scales.write_range(scales_offset, scales)
            }
            (
                MoePoolStorage::Bf16 { w2_weight, .. }
                | MoePoolStorage::SplitBf16 { w2_weight, .. }
                | MoePoolStorage::SingleBf16 { w2_weight, .. }
                | MoePoolStorage::F32 { w2_weight, .. }
                | MoePoolStorage::SplitF32 { w2_weight, .. }
                | MoePoolStorage::SingleF32 { w2_weight, .. },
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
            (
                MoePoolStorage::RawSplit { down, .. } | MoePoolStorage::SingleRaw { down, .. },
                MoeSlotOffsets::Dense {
                    weight_offset,
                    weight_bytes,
                },
                None,
            ) => {
                if packed_or_weight.len() > weight_bytes {
                    return Err(GpuError::Encode(
                        "w2 RawSplit slot byte length exceeds stride".into(),
                    ));
                }
                down.write_range(weight_offset, packed_or_weight)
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
            (
                MoePoolStorage::SplitAffine { .. }
                | MoePoolStorage::SplitBf16 { .. }
                | MoePoolStorage::SplitF32 { .. }
                | MoePoolStorage::SingleAffine { .. }
                | MoePoolStorage::SingleMxfp4 { .. }
                | MoePoolStorage::SingleBf16 { .. }
                | MoePoolStorage::SingleF32 { .. }
                | MoePoolStorage::RawSplit { .. }
                | MoePoolStorage::SingleRaw { .. }
                | MoePoolStorage::Mxfp4 { .. },
                _,
            ) => Err(GpuError::Encode(
                "cannot interleave into a MoeW13Layout::Split, Single, or Mxfp4 pool".into(),
            )),
            _ => unreachable!("precision matches storage"),
        }
    }
}

/// Double-buffered `wave_topk_ids`, canonical `[max_assign, hidden_size]` `wave_expert_y`,
/// pre-populated `identity_assign_to_grouped`, and optional untracked lookahead router scratch
/// for streamed multi-wave MoE execution.
pub struct MoeStreamWorkspace {
    max_tokens: usize,
    top_k: usize,
    hidden_size: usize,
    max_assign: usize,
    lookahead_num_experts: usize,
    pub wave_topk_ids: [Buffer; 2],
    pub wave_expert_y: Buffer,
    pub identity_assign_to_grouped: Buffer,
    pub lookahead_logits: Option<Buffer>,
    pub lookahead_topk_ids: Option<Buffer>,
    pub lookahead_topk_weights: Option<Buffer>,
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
            lookahead_num_experts: 0,
            wave_topk_ids,
            wave_expert_y,
            identity_assign_to_grouped,
            lookahead_logits: None,
            lookahead_topk_ids: None,
            lookahead_topk_weights: None,
        })
    }

    /// Lazily allocate or grow untracked `L -> L+1` prefill router lookahead scratch buffers
    /// (`lookahead_logits: [max_tokens, num_experts]`, `lookahead_topk_ids: [max_tokens, top_k]`,
    /// `lookahead_topk_weights: [max_tokens, top_k]`) so Layer `l`'s live `topk_ids`/`topk_weights`
    /// are never clobbered.
    pub fn ensure_lookahead_scratch(
        &mut self,
        device: &Device,
        num_experts: usize,
    ) -> Result<(&Buffer, &Buffer, &Buffer), GpuError> {
        if num_experts == 0 {
            return Err(GpuError::Encode(
                "ensure_lookahead_scratch requires non-zero num_experts".into(),
            ));
        }
        let overflow = || GpuError::Encode("MoeStreamWorkspace lookahead byte overflow".into());
        let logits_bytes = self
            .max_tokens
            .checked_mul(num_experts)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(overflow)?;
        let topk_bytes = self
            .max_assign
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(overflow)?;

        if self.lookahead_logits.is_none() || self.lookahead_num_experts < num_experts {
            self.lookahead_logits = Some(device.buffer_untracked(logits_bytes)?);
            self.lookahead_num_experts = num_experts;
        }
        if self.lookahead_topk_ids.is_none() {
            self.lookahead_topk_ids = Some(device.buffer_untracked(topk_bytes)?);
        }
        if self.lookahead_topk_weights.is_none() {
            self.lookahead_topk_weights = Some(device.buffer_untracked(topk_bytes)?);
        }
        Ok((
            self.lookahead_logits.as_ref().expect("allocated above"),
            self.lookahead_topk_ids.as_ref().expect("allocated above"),
            self.lookahead_topk_weights
                .as_ref()
                .expect("allocated above"),
        ))
    }

    /// Borrow allocated lookahead scratch buffers (`(logits, topk_ids, topk_weights)`), if any.
    pub fn lookahead_buffers(&self) -> Option<(&Buffer, &Buffer, &Buffer)> {
        Some((
            self.lookahead_logits.as_ref()?,
            self.lookahead_topk_ids.as_ref()?,
            self.lookahead_topk_weights.as_ref()?,
        ))
    }

    /// Maximum expert count currently accommodated by `lookahead_logits` (`0` if unallocated).
    pub const fn lookahead_num_experts(&self) -> usize {
        self.lookahead_num_experts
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

    /// Total GPU bytes held by this workspace (including optional lookahead scratch).
    pub fn resident_bytes(&self) -> usize {
        self.wave_topk_ids[0].len()
            + self.wave_topk_ids[1].len()
            + self.wave_expert_y.len()
            + self.identity_assign_to_grouped.len()
            + self.lookahead_logits.as_ref().map_or(0, Buffer::len)
            + self.lookahead_topk_ids.as_ref().map_or(0, Buffer::len)
            + self.lookahead_topk_weights.as_ref().map_or(0, Buffer::len)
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

    /// Re-include every layer pool's backing buffers in `device`'s keep-alive
    /// heartbeat and active unattached `MTLResidencySet`.
    pub fn include_in_residency(&self, device: &Device) {
        for layer in &self.layers {
            layer.include_in_residency(device);
        }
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
        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue,
        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave,
        encode_moe_bucketed_gemm_tensor_w4a8_w13_wave,
        encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue,
        encode_moe_bucketed_gemm_tensor_w4a8_wave,
        encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue,
        encode_moe_bucketed_gemm_tensor_with_x_half_act_epilogue,
        encode_moe_bucketed_gemm_tensor_with_x_half_act_wave, encode_moe_bucketed_gemm_w13_wave,
        encode_moe_bucketed_gemm_w13_with_epilogue, encode_moe_bucketed_gemm_wave,
        encode_moe_bucketed_gemm_with_epilogue, encode_moe_combine_canonical,
        encode_moe_combine_rows, encode_moe_combine_rows_canonical,
        encode_moe_indirect_gemv_w13_wave, encode_moe_indirect_gemv_w13_with_epilogue,
        encode_moe_indirect_gemv_wave, encode_moe_indirect_gemv_with_epilogue,
        encode_moe_preplanned_indirect_gemv_w13_with_shared_r1,
        encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue,
        encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_and_epilogue,
        MoeCombineEpilogue, MoeSharedQ4Weights,
    };
    use crate::nn::relpos_prefill::MoeTensorPrefillScratch;

    const TOLERANCE_ABS: f32 = 1.0e-4;

    fn open_device() -> Device {
        Device::open(&required_loop_ops_kernels()).expect("open Metal device with MoE kernels")
    }

    fn open_split_device() -> Device {
        let mut kernels = required_loop_ops_kernels();
        kernels.extend_from_slice(crate::metallib::MOE_SPLIT_GROUPED_KERNELS);
        kernels.sort_unstable();
        kernels.dedup();
        Device::open(&kernels).expect("open Metal device with split MoE kernels")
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
            3 => {
                assert_eq!(codes.len() % 32, 0);
                let mut out = Vec::with_capacity(codes.len() / 32 * 12);
                for chunk in codes.as_chunks::<32>().0 {
                    let mut u0 = 0u32;
                    for (i, &c) in chunk[0..10].iter().enumerate() {
                        u0 |= u32::from(c & 0x07) << (3 * i);
                    }
                    let c10 = u32::from(chunk[10] & 0x07);
                    u0 |= (c10 & 0x03) << 30;
                    let mut u1 = (c10 >> 2) & 0x01;
                    for (i, &c) in chunk[11..21].iter().enumerate() {
                        u1 |= u32::from(c & 0x07) << (3 * i + 1);
                    }
                    let c21 = u32::from(chunk[21] & 0x07);
                    u1 |= (c21 & 0x01) << 31;
                    let mut u2 = (c21 >> 1) & 0x03;
                    for (i, &c) in chunk[22..32].iter().enumerate() {
                        u2 |= u32::from(c & 0x07) << (3 * i + 2);
                    }
                    out.extend_from_slice(&u0.to_le_bytes());
                    out.extend_from_slice(&u1.to_le_bytes());
                    out.extend_from_slice(&u2.to_le_bytes());
                }
                out
            }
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
                3 => 6 * core::mem::size_of::<u32>(),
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

        // Dense BF16 (unaligned D = 66 -> row_u16s = 66, 66 % 4 == 2, half_rows = 20 -> 16B slot stride) & Dense F32 + >256 slots check (300 slots!)
        for (is_bf16, d_dense, slots_n) in [(true, 66usize, 300usize), (false, 64usize, 6usize)] {
            let elem_bytes = if is_bf16 { 2usize } else { 4usize };
            let row_bytes = d_dense * elem_bytes;
            let half_rows = 20usize;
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

    fn rel_l2_and_cos_sim(got: &[f32], reference: &[f32]) -> (f64, f64) {
        assert_eq!(got.len(), reference.len());
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut dot = 0.0f64;
        let mut norm_g = 0.0f64;
        for (&g, &r) in got.iter().zip(reference.iter()) {
            let gf = f64::from(g);
            let rf = f64::from(r);
            let d = gf - rf;
            num += d * d;
            den += rf * rf;
            dot += gf * rf;
            norm_g += gf * gf;
        }
        let rel_l2 = if den > 0.0 {
            (num / den).sqrt()
        } else {
            num.sqrt()
        };
        let cos_sim = if norm_g > 0.0 && den > 0.0 {
            dot / (norm_g.sqrt() * den.sqrt())
        } else {
            1.0
        };
        (rel_l2, cos_sim)
    }

    #[test]
    fn split_pool_validation_demand_paged_residency_and_lookahead_scratch() {
        let device = open_device();

        // 1. Strict 16-byte per-slot stride validation rejects non-16B-multiple dense shapes without padding.
        assert!(matches!(
            MoeSlotPrecision::from_bf16_geometry(66, 19),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            MoeSlotPrecision::from_f32_geometry(65, 19),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            MoeSlotPrecision::Bf16 {
                w13_stride: 24,
                w2_stride: 12,
            }
            .validate(),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            MoeSlotPrecision::F32 {
                w13_stride: 40,
                w2_stride: 20,
            }
            .validate(),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            MoeSlotPrecision::Affine {
                bits: 4,
                w13_packed_stride: 2048,
                w13_sb_stride: 12,
                w2_packed_stride: 2048,
                w2_sb_stride: 12,
            }
            .validate(),
            Err(GpuError::Encode(_))
        ));

        // 2. Native SplitAffine demand-paged pool (`>= 1 MiB` buffers) starts excluded from
        //    residency (`unattached_residency_allocation_count() == 0`), has `staging_bytes == 0`,
        //    strict 16B slot target alignment, and joins residency on `include_in_residency`.
        let residency_started = device
            .start_unattached_residency_heartbeat()
            .expect("start unattached residency heartbeat");
        assert_eq!(device.unattached_residency_allocation_count(), 0);

        let d = 512usize;
        let inter = 256usize;
        let slot_count = 32usize;
        let prec = MoeSlotPrecision::from_affine_geometry(4, d, inter).unwrap();
        let split_layer = MoeLayerSlotPool::allocate_split(&device, slot_count, prec).unwrap();
        assert_eq!(split_layer.w13_layout(), MoeW13Layout::Split);
        assert!(split_layer.w13_split_view().is_ok());
        assert!(split_layer.w13_slot_target(0).is_err());

        for slot in 0..slot_count {
            for target in [
                split_layer.w13_gate_slot_target(slot).unwrap(),
                split_layer.w13_up_slot_target(slot).unwrap(),
                split_layer.w2_slot_target(slot).unwrap(),
            ] {
                match target {
                    MoeSlotWriteTarget::Affine {
                        packed_offset,
                        scales_offset,
                        biases_offset,
                        ..
                    } => {
                        assert_eq!(packed_offset % 16, 0);
                        assert_eq!(scales_offset % 16, 0);
                        assert_eq!(biases_offset % 16, 0);
                    }
                    MoeSlotWriteTarget::Dense { weight_offset, .. } => {
                        assert_eq!(weight_offset % 16, 0);
                    }
                    MoeSlotWriteTarget::Mxfp4 {
                        packed_offset,
                        scales_offset,
                        ..
                    } => {
                        assert_eq!(packed_offset % 16, 0);
                        assert_eq!(scales_offset % 16, 0);
                    }
                }
            }
        }

        // Interleaved pool rejects `w13_split_view` and `w13_gate_slot_target`.
        let interleaved_layer = MoeLayerSlotPool::allocate(&device, 4, prec).unwrap();
        assert_eq!(interleaved_layer.w13_layout(), MoeW13Layout::Interleaved);
        assert!(interleaved_layer.w13_split_view().is_err());
        assert!(interleaved_layer.w13_gate_slot_target(0).is_err());
        assert!(interleaved_layer.w13_up_slot_target(0).is_err());
        drop(interleaved_layer);

        let pool = MoeSlotPool::new(&device, vec![split_layer], None).unwrap();
        assert_eq!(pool.staging_bytes(), 0);
        assert_eq!(pool.resident_bytes(), pool.pool_bytes());
        assert_eq!(
            device.unattached_residency_allocation_count(),
            0,
            "demand-paged MoeSlotPool must start excluded from residency"
        );

        pool.include_in_residency(&device);
        if residency_started {
            assert!(
                device.unattached_residency_allocation_count() >= 3,
                "include_in_residency must register >= 1 MiB split gate/up/w2 buffers"
            );
        }

        // 3. `MoeStreamWorkspace` lazy lookahead scratch allocation updates `resident_bytes()`.
        let mut sws = MoeStreamWorkspace::allocate(&device, 16, 8, d).unwrap();
        let base_bytes = sws.resident_bytes();
        assert!(sws.lookahead_buffers().is_none());
        assert_eq!(sws.lookahead_num_experts(), 0);

        let (logits_len, ids_len, wts_len) = {
            let (l, i, w) = sws.ensure_lookahead_scratch(&device, 256).unwrap();
            (l.len(), i.len(), w.len())
        };
        assert_eq!(logits_len, 16 * 256 * 4);
        assert_eq!(ids_len, 16 * 8 * 4);
        assert_eq!(wts_len, 16 * 8 * 4);
        assert_eq!(sws.lookahead_num_experts(), 256);
        assert_eq!(
            sws.resident_bytes(),
            base_bytes + logits_len + ids_len + wts_len
        );
        assert!(sws.ensure_lookahead_scratch(&device, 0).is_err());

        drop(pool);
        assert_eq!(device.unattached_residency_allocation_count(), 0);
    }

    #[test]
    fn preplanned_shared_r1_poisoned_workspace_parity_and_negative_controls() {
        let device = open_split_device();
        let d = 256usize;
        let top_k = 8usize;
        let slot_count = 12usize;

        // Exercise both `inter = 128` (`p4_shared_r1`) and `inter = 256` (`hw_p4_shared_r1`,
        // `hw_gx * (top_k + 1) = 16 * 9 = 144 >= 128`).
        for inter in [128usize, 256usize] {
            let prec = MoeSlotPrecision::from_affine_geometry(4, d, inter).unwrap();
            let mut pool = MoeLayerSlotPool::allocate_split(&device, slot_count, prec).unwrap();

            let gate_m = RawAffineMatrix::generate(4, slot_count, inter, d, 0x3100 + inter as u64);
            let up_m = RawAffineMatrix::generate(4, slot_count, inter, d, 0x3200 + inter as u64);
            let w2_m = RawAffineMatrix::generate(4, slot_count, d, inter, 0x3300 + inter as u64);
            let sg_m = RawAffineMatrix::generate(4, 1, inter, d, 0x3400 + inter as u64);
            let su_m = RawAffineMatrix::generate(4, 1, inter, d, 0x3500 + inter as u64);
            let sd_m = RawAffineMatrix::generate(4, 1, d, inter, 0x3600 + inter as u64);

            let hp = inter * gate_m.packed_row_bytes;
            let hsb = inter * gate_m.sb_row_bytes;
            let w2p = d * w2_m.packed_row_bytes;
            let w2sb = d * w2_m.sb_row_bytes;
            for s in 0..slot_count {
                pool.write_w13_gate_slot_bytes(
                    s,
                    &gate_m.packed_bytes[s * hp..(s + 1) * hp],
                    Some((
                        &gate_m.scales_bytes[s * hsb..(s + 1) * hsb],
                        &gate_m.biases_bytes[s * hsb..(s + 1) * hsb],
                    )),
                )
                .unwrap();
                pool.write_w13_up_slot_bytes(
                    s,
                    &up_m.packed_bytes[s * hp..(s + 1) * hp],
                    Some((
                        &up_m.scales_bytes[s * hsb..(s + 1) * hsb],
                        &up_m.biases_bytes[s * hsb..(s + 1) * hsb],
                    )),
                )
                .unwrap();
                pool.write_w2_slot_bytes(
                    s,
                    &w2_m.packed_bytes[s * w2p..(s + 1) * w2p],
                    Some((
                        &w2_m.scales_bytes[s * w2sb..(s + 1) * w2sb],
                        &w2_m.biases_bytes[s * w2sb..(s + 1) * w2sb],
                    )),
                )
                .unwrap();
            }

            let sg_p = device.buffer_from_bytes(&sg_m.packed_bytes).unwrap();
            let sg_s = device.buffer_from_bytes(&sg_m.scales_bytes).unwrap();
            let sg_b = device.buffer_from_bytes(&sg_m.biases_bytes).unwrap();
            let su_p = device.buffer_from_bytes(&su_m.packed_bytes).unwrap();
            let su_s = device.buffer_from_bytes(&su_m.scales_bytes).unwrap();
            let su_b = device.buffer_from_bytes(&su_m.biases_bytes).unwrap();
            let sd_p = device.buffer_from_bytes(&sd_m.packed_bytes).unwrap();
            let sd_s = device.buffer_from_bytes(&sd_m.scales_bytes).unwrap();
            let sd_b = device.buffer_from_bytes(&sd_m.biases_bytes).unwrap();
            let shared = MoeSharedQ4Weights {
                gate_packed: &sg_p,
                gate_scales: &sg_s,
                gate_biases: &sg_b,
                up_packed: &su_p,
                up_scales: &su_s,
                up_biases: &su_b,
                down_packed: &sd_p,
                down_scales: &sd_s,
                down_biases: &sd_b,
            };

            let x_vals = prng_f32(d, 0x3700 + inter as u64, 1.1);
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();

            // Non-identity permuted slot IDs (proving `moe_plan_indirect_gemv` is skipped and
            // CPU-written `slot_ids` are respected verbatim).
            let slot_ids = [7u32, 2, 11, 0, 5, 9, 1, 4];
            let raw_weights = [0.22f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
            let activation = MoeActivationKind::SwiGlu;

            // Need `max_tokens >= 2` so `assign_to_grouped`/`grouped_weights` have `>= top_k + 1` slots.
            let mut ws =
                MoeGroupedWorkspace::allocate(&device, 2, slot_count, top_k, d, inter).unwrap();

            for shared_gate_logit in [Some(0.75f32), None] {
                // Poison every planner word in `ws` with sentinel garbage before dispatch!
                ws.active_experts
                    .write_u32(&vec![0xDEAD_BEEF; ws.active_experts.len() / 4])
                    .unwrap();
                ws.expert_offsets
                    .write_u32(&vec![0xBAD0_CAFE; ws.expert_offsets.len() / 4])
                    .unwrap();
                ws.grouped_tokens
                    .write_u32(&vec![0x1234_5678; ws.grouped_tokens.len() / 4])
                    .unwrap();
                ws.grouped_weights
                    .write_f32(&vec![f32::NAN; ws.grouped_weights.len() / 4])
                    .unwrap();
                ws.assign_to_grouped
                    .write_u32(&vec![0xFFFF_0001; ws.assign_to_grouped.len() / 4])
                    .unwrap();
                ws.indirect_args
                    .write_u32(&vec![0x9999_9999; ws.indirect_args.len() / 4])
                    .unwrap();
                ws.topk_ids
                    .write_u32(&vec![0x8888_8888; ws.topk_ids.len() / 4])
                    .unwrap();
                ws.topk_weights
                    .write_f32(&vec![f32::NAN; ws.topk_weights.len() / 4])
                    .unwrap();

                let out_preplanned = device.buffer(d * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                    &enc,
                    &x_buf,
                    pool.w13_split_view().unwrap(),
                    pool.w2_view(),
                    shared,
                    &mut ws,
                    &slot_ids,
                    &raw_weights,
                    shared_gate_logit,
                    slot_count,
                    top_k,
                    d,
                    inter,
                    activation,
                    Some(MoeCombineEpilogue::PlainOut(&out_preplanned)),
                )
                .unwrap();
                enc.finish().unwrap();
                let got = out_preplanned.read_f32().unwrap();

                // Exact FP64 CPU reference (routed slots + shared expert).
                let mut ref_out = vec![0.0f64; d];
                for (&sid, &rw) in slot_ids.iter().zip(raw_weights.iter()) {
                    let s = sid as usize;
                    let mut act = vec![0.0f64; inter];
                    for (j, act_val) in act.iter_mut().enumerate().take(inter) {
                        let goff = (s * inter + j) * d;
                        let g: f64 = gate_m.dequant_f32[goff..goff + d]
                            .iter()
                            .zip(x_vals.iter())
                            .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                            .sum();
                        let u: f64 = up_m.dequant_f32[goff..goff + d]
                            .iter()
                            .zip(x_vals.iter())
                            .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                            .sum();
                        *act_val = (g / (1.0 + (-g).exp())) * u;
                    }
                    for (col, out_val) in ref_out.iter_mut().enumerate().take(d) {
                        let woff = (s * d + col) * inter;
                        let y: f64 = w2_m.dequant_f32[woff..woff + inter]
                            .iter()
                            .zip(act.iter())
                            .map(|(&w, &av)| f64::from(w) * av)
                            .sum();
                        *out_val += f64::from(rw) * y;
                    }
                }
                let shared_w = match shared_gate_logit {
                    Some(l) => 1.0f64 / (1.0 + (-f64::from(l)).exp()),
                    None => 1.0f64,
                };
                let mut shared_act = vec![0.0f64; inter];
                for (j, act_val) in shared_act.iter_mut().enumerate().take(inter) {
                    let goff = j * d;
                    let g: f64 = sg_m.dequant_f32[goff..goff + d]
                        .iter()
                        .zip(x_vals.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    let u: f64 = su_m.dequant_f32[goff..goff + d]
                        .iter()
                        .zip(x_vals.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    *act_val = (g / (1.0 + (-g).exp())) * u;
                }
                for (col, out_val) in ref_out.iter_mut().enumerate().take(d) {
                    let woff = col * inter;
                    let y: f64 = sd_m.dequant_f32[woff..woff + inter]
                        .iter()
                        .zip(shared_act.iter())
                        .map(|(&w, &av)| f64::from(w) * av)
                        .sum();
                    *out_val += shared_w * y;
                }
                let ref_f32: Vec<f32> = ref_out.iter().map(|&v| v as f32).collect();
                let (rel_l2, cos_sim) = rel_l2_and_cos_sim(&got, &ref_f32);
                assert!(
                    rel_l2 <= 2e-3 && cos_sim >= 0.9999,
                    "preplanned shared r1 (inter={inter}, gated={:?}) failed FP64 parity: rel_l2={rel_l2}, cos_sim={cos_sim}",
                    shared_gate_logit.is_some()
                );

                // Also verify deferred combine (`epilogue = None`) matches `PlainOut` via CPU sum of `ws.expert_y[0..=top_k]`.
                let enc_def = device.encode().unwrap();
                encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                    &enc_def,
                    &x_buf,
                    pool.w13_split_view().unwrap(),
                    pool.w2_view(),
                    shared,
                    &mut ws,
                    &slot_ids,
                    &raw_weights,
                    shared_gate_logit,
                    slot_count,
                    top_k,
                    d,
                    inter,
                    activation,
                    None,
                )
                .unwrap();
                enc_def.finish().unwrap();
                let ey_bytes = ws.expert_y.read_bytes();
                let ey_u16: Vec<u16> = ey_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                let mut cpu_combined = vec![0.0f32; d];
                for s in 0..=top_k {
                    for col in 0..d {
                        cpu_combined[col] += bf16_to_f64(ey_u16[s * d + col]) as f32;
                    }
                }
                assert!(
                    max_abs_diff(&got, &cpu_combined) <= 1e-4,
                    "deferred combine mismatch for inter={inter}, gated={:?}",
                    shared_gate_logit.is_some()
                );

                // Compare bit-exact against fused GPU router + shared path using matching logits.
                let mut logits = vec![-20.0f32; slot_count + 1];
                for (rank, &sid) in slot_ids.iter().enumerate() {
                    logits[sid as usize] = 4.0 - (rank as f32) * 0.25;
                }
                logits[slot_count] = shared_gate_logit.unwrap_or(0.0);
                let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
                let ws_ref =
                    MoeGroupedWorkspace::allocate(&device, 2, slot_count, top_k, d, inter).unwrap();
                let out_ref = device.buffer(d * 4).unwrap();
                let enc_r = device.encode().unwrap();
                if shared_gate_logit.is_some() {
                    encode_moe_route_and_indirect_gemv_w13_with_sigmoid_gated_shared_and_epilogue(
                        &enc_r,
                        &logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &x_buf,
                        pool.w13_split_view().unwrap(),
                        pool.w2_view(),
                        shared,
                        &ws_ref,
                        slot_count,
                        top_k,
                        d,
                        inter,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_ref),
                    )
                    .unwrap();
                } else {
                    encode_moe_route_and_indirect_gemv_w13_with_shared_and_epilogue(
                        &enc_r,
                        &logits_buf,
                        None,
                        MoeScoringKind::Softmax,
                        1.0,
                        true,
                        &x_buf,
                        pool.w13_split_view().unwrap(),
                        pool.w2_view(),
                        shared,
                        &ws_ref,
                        slot_count,
                        top_k,
                        d,
                        inter,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_ref),
                    )
                    .unwrap();
                }
                enc_r.finish().unwrap();
                let ref_ids = ws_ref.topk_ids.read_u32().unwrap();
                let ref_wts = ws_ref.topk_weights.read_f32().unwrap();
                let out_exact = device.buffer(d * 4).unwrap();
                let enc_e = device.encode().unwrap();
                encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                    &enc_e,
                    &x_buf,
                    pool.w13_split_view().unwrap(),
                    pool.w2_view(),
                    shared,
                    &mut ws,
                    &ref_ids[..top_k],
                    &ref_wts[..top_k],
                    shared_gate_logit,
                    slot_count,
                    top_k,
                    d,
                    inter,
                    activation,
                    Some(MoeCombineEpilogue::PlainOut(&out_exact)),
                )
                .unwrap();
                enc_e.finish().unwrap();
                assert_eq!(
                    max_abs_diff(&out_exact.read_f32().unwrap(), &out_ref.read_f32().unwrap()),
                    0.0,
                    "preplanned shared r1 must be bit-exact vs fused GPU router path"
                );
            }

            // Negative controls: OOB slot_id, duplicate slot_id, wrong lengths rejected before encoding.
            let enc_neg = device.encode().unwrap();
            let oob_slots = [7u32, 2, slot_count as u32, 0, 5, 9, 1, 4];
            assert!(encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                &enc_neg,
                &x_buf,
                pool.w13_split_view().unwrap(),
                pool.w2_view(),
                shared,
                &mut ws,
                &oob_slots,
                &raw_weights,
                Some(0.5),
                slot_count,
                top_k,
                d,
                inter,
                activation,
                None,
            )
            .is_err());

            let dup_slots = [7u32, 2, 7, 0, 5, 9, 1, 4];
            assert!(encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                &enc_neg,
                &x_buf,
                pool.w13_split_view().unwrap(),
                pool.w2_view(),
                shared,
                &mut ws,
                &dup_slots,
                &raw_weights,
                None,
                slot_count,
                top_k,
                d,
                inter,
                activation,
                None,
            )
            .is_err());

            assert!(encode_moe_preplanned_indirect_gemv_w13_with_shared_r1(
                &enc_neg,
                &x_buf,
                pool.w13_split_view().unwrap(),
                pool.w2_view(),
                shared,
                &mut ws,
                &slot_ids[..top_k - 1],
                &raw_weights,
                None,
                slot_count,
                top_k,
                d,
                inter,
                activation,
                None,
            )
            .is_err());
            enc_neg.finish().unwrap();
        }
    }

    #[test]
    fn split_w13_wave_single_wave_bit_exact_and_multi_wave_fp64_parity_with_negative_controls() {
        let device = open_split_device();
        let d = 128usize;
        let inter = 64usize;
        let num_experts = 16usize;
        let top_k = 4usize;
        let slot_count_multi = top_k; // 4 waves (`slots == top_k` extreme floor)
        let max_tokens = 64usize;
        let activation = MoeActivationKind::Situ {
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };

        let ws_full =
            MoeGroupedWorkspace::allocate(&device, max_tokens, num_experts, top_k, d, inter)
                .unwrap();
        let ws_stream =
            MoeGroupedWorkspace::allocate(&device, max_tokens, num_experts, top_k, d, inter)
                .unwrap();
        let scratch_full =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_tokens, top_k, d, inter)
                .unwrap();
        let scratch_stream =
            MoeTensorPrefillScratch::allocate_with_inter(&device, max_tokens, top_k, d, inter)
                .unwrap();
        let mut stream_ws = MoeStreamWorkspace::allocate(&device, max_tokens, top_k, d).unwrap();

        let x_all = prng_f32(max_tokens * d, 0x4101, 1.15);
        let mut logits_all = prng_f32(max_tokens * num_experts, 0x4102, 1.0);
        for t in 0..max_tokens {
            for k in 0..top_k {
                let fav = (t * 3 + k * 5) % num_experts;
                logits_all[t * num_experts + fav] += 4.5;
            }
        }
        let x_buf = device.buffer_from_bytes(&f32_bytes(&x_all)).unwrap();
        let x_half_buf = device.buffer((max_tokens + 128) * d * 2).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_f32_to_f16(&enc, &x_buf, &x_half_buf, max_tokens, d).unwrap();
            enc.finish().unwrap();
        }
        let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits_all)).unwrap();

        #[derive(Debug, Clone, Copy)]
        enum SplitPrecCase {
            Affine(u32),
            Bf16,
            F32,
        }

        for prec_case in [
            SplitPrecCase::Affine(4),
            SplitPrecCase::Affine(5),
            SplitPrecCase::Affine(6),
            SplitPrecCase::Affine(8),
            SplitPrecCase::Bf16,
            SplitPrecCase::F32,
        ] {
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
                hp,
                hsb,
                w2p,
                w2sb,
                w13_dequant,
                w2_dequant,
            ) = match prec_case {
                SplitPrecCase::Affine(bits) => {
                    let sp = MoeSlotPrecision::from_affine_geometry(bits, d, inter).unwrap();
                    let g = RawAffineMatrix::generate(
                        bits,
                        num_experts,
                        inter,
                        d,
                        0x5100 + u64::from(bits),
                    );
                    let u = RawAffineMatrix::generate(
                        bits,
                        num_experts,
                        inter,
                        d,
                        0x5200 + u64::from(bits),
                    );
                    let w2 = RawAffineMatrix::generate(
                        bits,
                        num_experts,
                        d,
                        inter,
                        0x5300 + u64::from(bits),
                    );
                    let mut w13_dq = Vec::with_capacity(num_experts * 2 * inter * d);
                    for e in 0..num_experts {
                        for r in 0..inter {
                            let off = (e * inter + r) * d;
                            w13_dq.extend_from_slice(&g.dequant_f32[off..off + d]);
                            w13_dq.extend_from_slice(&u.dequant_f32[off..off + d]);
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
                        inter * g.packed_row_bytes,
                        inter * g.sb_row_bytes,
                        d * w2.packed_row_bytes,
                        d * w2.sb_row_bytes,
                        w13_dq,
                        w2.dequant_f32,
                    )
                }
                SplitPrecCase::Bf16 => {
                    let sp = MoeSlotPrecision::from_bf16_geometry(d, inter).unwrap();
                    let gf = prng_f32(num_experts * inter * d, 0x5401, 0.12);
                    let uf = prng_f32(num_experts * inter * d, 0x5402, 0.12);
                    let w2f = prng_f32(num_experts * d * inter, 0x5403, 0.12);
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
                        inter * d * 2,
                        0usize,
                        d * inter * 2,
                        0usize,
                        w13_dq,
                        w2_dq,
                    )
                }
                SplitPrecCase::F32 => {
                    let sp = MoeSlotPrecision::from_f32_geometry(d, inter).unwrap();
                    let gf = prng_f32(num_experts * inter * d, 0x5501, 0.12);
                    let uf = prng_f32(num_experts * inter * d, 0x5502, 0.12);
                    let w2f = prng_f32(num_experts * d * inter, 0x5503, 0.12);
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
                        inter * d * 4,
                        0usize,
                        d * inter * 4,
                        0usize,
                        w13_dq,
                        w2f,
                    )
                }
            };

            let load_split_experts = |pool: &mut MoeLayerSlotPool, pairs: &[(u32, u32)]| {
                for &(eid, slot) in pairs {
                    let e = eid as usize;
                    let s = slot as usize;
                    let gate_sb = (hsb > 0).then(|| {
                        (
                            &gate_s[e * hsb..(e + 1) * hsb],
                            &gate_b[e * hsb..(e + 1) * hsb],
                        )
                    });
                    let up_sb = (hsb > 0)
                        .then(|| (&up_s[e * hsb..(e + 1) * hsb], &up_b[e * hsb..(e + 1) * hsb]));
                    let w2_sb = (w2sb > 0).then(|| {
                        (
                            &w2_s[e * w2sb..(e + 1) * w2sb],
                            &w2_b[e * w2sb..(e + 1) * w2sb],
                        )
                    });
                    pool.write_w13_gate_slot_bytes(s, &gate_p[e * hp..(e + 1) * hp], gate_sb)
                        .unwrap();
                    pool.write_w13_up_slot_bytes(s, &up_p[e * hp..(e + 1) * hp], up_sb)
                        .unwrap();
                    pool.write_w2_slot_bytes(s, &w2_p[e * w2p..(e + 1) * w2p], w2_sb)
                        .unwrap();
                }
            };

            // Full-resident identity split pool (`0` staging bytes).
            let mut full_split_pool =
                MoeLayerSlotPool::allocate_split(&device, num_experts, slot_prec).unwrap();
            let all_pairs: Vec<(u32, u32)> =
                (0..num_experts).map(|e| (e as u32, e as u32)).collect();
            load_split_experts(&mut full_split_pool, &all_pairs);

            // Multi-wave split pool (`slots == top_k`, `0` staging bytes).
            let mut multi_split_pool =
                MoeLayerSlotPool::allocate_split(&device, slot_count_multi, slot_prec).unwrap();

            #[derive(Debug, Clone, Copy)]
            enum SplitPath {
                IndirectGemv,
                BucketedHmma,
                TensorF16,
                TensorW4A8,
            }

            let cases: Vec<(usize, SplitPath)> = {
                let mut v = vec![
                    (1, SplitPath::IndirectGemv),
                    (2, SplitPath::IndirectGemv),
                    (7, SplitPath::IndirectGemv),
                    (16, SplitPath::IndirectGemv),
                    (16, SplitPath::BucketedHmma),
                    (64, SplitPath::BucketedHmma),
                ];
                if device.supports_moe_tensor_gemm() && !matches!(prec_case, SplitPrecCase::F32) {
                    v.push((16, SplitPath::TensorF16));
                    v.push((64, SplitPath::TensorF16));
                }
                if device.supports_moe_tensor_gemm()
                    && matches!(prec_case, SplitPrecCase::Affine(4))
                {
                    v.push((16, SplitPath::TensorW4A8));
                    v.push((64, SplitPath::TensorW4A8));
                }
                v
            };

            for (tokens, path) in cases {
                let total_assign = tokens * top_k;
                let x_view = x_buf.byte_slice(0, tokens * d * 4).unwrap();
                let xh_view = x_half_buf.byte_slice(0, tokens * d * 2).unwrap();
                let logits_view = logits_buf.byte_slice(0, tokens * num_experts * 4).unwrap();

                // Route once into `ws_full`, copy `topk_weights` to `ws_stream`.
                let enc_r = device.encode().unwrap();
                encode_moe_route_topk(
                    &enc_r,
                    &logits_view,
                    None,
                    &ws_full.topk_ids,
                    &ws_full.topk_weights,
                    tokens,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    1.0,
                    true,
                )
                .unwrap();
                enc_r.finish().unwrap();

                let ids = ws_full.topk_ids.read_u32().unwrap()[..total_assign].to_vec();
                let wts = ws_full.topk_weights.read_f32().unwrap()[..total_assign].to_vec();
                let mut stream_wts = ws_stream.topk_weights.clone();
                stream_wts.write_f32(&wts).unwrap();

                // Reference FullResident split-w13 output.
                let out_full = device.buffer(tokens * d * 4).unwrap();
                let enc_f = device.encode().unwrap();
                match path {
                    SplitPath::IndirectGemv => encode_moe_indirect_gemv_w13_with_epilogue(
                        &enc_f,
                        &x_view,
                        full_split_pool.w13_split_view().unwrap(),
                        full_split_pool.w2_view(),
                        &ws_full,
                        tokens,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap(),
                    SplitPath::BucketedHmma => encode_moe_bucketed_gemm_w13_with_epilogue(
                        &enc_f,
                        &x_view,
                        full_split_pool.w13_split_view().unwrap(),
                        full_split_pool.w2_view(),
                        &ws_full,
                        tokens,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_full),
                    )
                    .unwrap(),
                    SplitPath::TensorF16 => {
                        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                            &enc_f,
                            &x_view,
                            Some(RawF16Act::unpadded(xh_view.clone(), tokens, d).unwrap()),
                            full_split_pool.w13_split_view().unwrap(),
                            full_split_pool.w2_view(),
                            &ws_full,
                            &scratch_full,
                            tokens,
                            num_experts,
                            top_k,
                            d,
                            inter,
                            activation,
                            MoeCombineEpilogue::PlainOut(&out_full),
                        )
                        .unwrap()
                    }
                    SplitPath::TensorW4A8 => {
                        encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                            &enc_f,
                            &x_view,
                            full_split_pool.w13_split_view().unwrap(),
                            full_split_pool.w2_view(),
                            &ws_full,
                            &scratch_full,
                            tokens,
                            num_experts,
                            top_k,
                            d,
                            inter,
                            activation,
                            MoeCombineEpilogue::PlainOut(&out_full),
                        )
                        .unwrap()
                    }
                }
                enc_f.finish().unwrap();
                let full_out = out_full.read_f32().unwrap();

                // 1. Single-wave 100%-hit split-w13 dispatch MUST be bit-exact (`max_abs == 0.0`) vs FullResident.
                stream_ws.write_wave_topk_ids(0, &ids).unwrap();
                let out_single = device.buffer(tokens * d * 4).unwrap();
                let enc_s = device.encode().unwrap();
                let ey_bf16_single = match path {
                    SplitPath::IndirectGemv => encode_moe_indirect_gemv_w13_wave(
                        &enc_s,
                        stream_ws.wave_topk_buffer(0),
                        &x_view,
                        full_split_pool.w13_split_view().unwrap(),
                        full_split_pool.w2_view(),
                        &ws_stream,
                        tokens,
                        num_experts,
                        top_k,
                        total_assign,
                        d,
                        inter,
                        activation,
                    )
                    .unwrap(),
                    SplitPath::BucketedHmma => encode_moe_bucketed_gemm_w13_wave(
                        &enc_s,
                        stream_ws.wave_topk_buffer(0),
                        &x_view,
                        full_split_pool.w13_split_view().unwrap(),
                        full_split_pool.w2_view(),
                        &ws_stream,
                        tokens,
                        num_experts,
                        top_k,
                        total_assign,
                        d,
                        inter,
                        activation,
                    )
                    .unwrap(),
                    SplitPath::TensorF16 => {
                        encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
                            &enc_s,
                            stream_ws.wave_topk_buffer(0),
                            &x_view,
                            Some(RawF16Act::unpadded(xh_view.clone(), tokens, d).unwrap()),
                            full_split_pool.w13_split_view().unwrap(),
                            full_split_pool.w2_view(),
                            &ws_stream,
                            &scratch_stream,
                            tokens,
                            num_experts,
                            top_k,
                            total_assign,
                            d,
                            inter,
                            activation,
                        )
                        .unwrap()
                    }
                    SplitPath::TensorW4A8 => encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
                        &enc_s,
                        stream_ws.wave_topk_buffer(0),
                        &x_view,
                        full_split_pool.w13_split_view().unwrap(),
                        full_split_pool.w2_view(),
                        &ws_stream,
                        &scratch_stream,
                        tokens,
                        num_experts,
                        top_k,
                        total_assign,
                        d,
                        inter,
                        activation,
                    )
                    .unwrap(),
                };
                stream_ws
                    .encode_scatter_wave_y(
                        &enc_s,
                        stream_ws.wave_topk_buffer(0),
                        &ws_stream.assign_to_grouped,
                        &ws_stream.expert_y,
                        total_assign,
                        d,
                        ey_bf16_single,
                    )
                    .unwrap();
                encode_moe_combine_canonical(
                    &enc_s,
                    &stream_ws.wave_expert_y,
                    &stream_ws.identity_assign_to_grouped,
                    tokens,
                    d,
                    top_k,
                    ey_bf16_single,
                    MoeCombineEpilogue::PlainOut(&out_single),
                )
                .unwrap();
                enc_s.finish().unwrap();
                assert_eq!(
                    max_abs_diff(&out_single.read_f32().unwrap(), &full_out),
                    0.0,
                    "single-wave split-w13 ({prec_case:?}, {path:?}, T={tokens}) must be bit-exact vs FullResident"
                );

                // 2. Multi-wave (`4` waves, `slots == top_k`) split-w13 vs FP64 CPU reference AND FullResident.
                let mut ey_bf16_multi = false;
                for wave_idx in 0..(num_experts / slot_count_multi) {
                    let base_e = wave_idx * slot_count_multi;
                    let pairs: Vec<(u32, u32)> = (0..slot_count_multi)
                        .map(|s| {
                            (
                                (base_e + s) as u32,
                                ((s + wave_idx) % slot_count_multi) as u32,
                            )
                        })
                        .collect();
                    load_split_experts(&mut multi_split_pool, &pairs);
                    let mut wave_slots = vec![SLOT_ABSENT; total_assign];
                    let mut wave_assign = 0usize;
                    for (a, &eid) in ids.iter().enumerate() {
                        if let Some(&(_, dst_s)) = pairs.iter().find(|&&(e, _)| e == eid) {
                            wave_slots[a] = dst_s;
                            wave_assign += 1;
                        }
                    }
                    stream_ws
                        .write_wave_topk_ids(wave_idx, &wave_slots)
                        .unwrap();

                    let enc_w = device.encode().unwrap();
                    ey_bf16_multi = match path {
                        SplitPath::IndirectGemv => encode_moe_indirect_gemv_w13_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_view,
                            multi_split_pool.w13_split_view().unwrap(),
                            multi_split_pool.w2_view(),
                            &ws_stream,
                            tokens,
                            slot_count_multi,
                            top_k,
                            wave_assign,
                            d,
                            inter,
                            activation,
                        )
                        .unwrap(),
                        SplitPath::BucketedHmma => encode_moe_bucketed_gemm_w13_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_view,
                            multi_split_pool.w13_split_view().unwrap(),
                            multi_split_pool.w2_view(),
                            &ws_stream,
                            tokens,
                            slot_count_multi,
                            top_k,
                            wave_assign,
                            d,
                            inter,
                            activation,
                        )
                        .unwrap(),
                        SplitPath::TensorF16 => {
                            encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
                                &enc_w,
                                stream_ws.wave_topk_buffer(wave_idx),
                                &x_view,
                                Some(RawF16Act::unpadded(xh_view.clone(), tokens, d).unwrap()),
                                multi_split_pool.w13_split_view().unwrap(),
                                multi_split_pool.w2_view(),
                                &ws_stream,
                                &scratch_stream,
                                tokens,
                                slot_count_multi,
                                top_k,
                                wave_assign,
                                d,
                                inter,
                                activation,
                            )
                            .unwrap()
                        }
                        SplitPath::TensorW4A8 => encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
                            &enc_w,
                            stream_ws.wave_topk_buffer(wave_idx),
                            &x_view,
                            multi_split_pool.w13_split_view().unwrap(),
                            multi_split_pool.w2_view(),
                            &ws_stream,
                            &scratch_stream,
                            tokens,
                            slot_count_multi,
                            top_k,
                            wave_assign,
                            d,
                            inter,
                            activation,
                        )
                        .unwrap(),
                    };
                    if wave_assign > 0 {
                        stream_ws
                            .encode_scatter_wave_y(
                                &enc_w,
                                stream_ws.wave_topk_buffer(wave_idx),
                                &ws_stream.assign_to_grouped,
                                &ws_stream.expert_y,
                                total_assign,
                                d,
                                ey_bf16_multi,
                            )
                            .unwrap();
                    }
                    enc_w.finish().unwrap();
                }

                let out_multi = device.buffer(tokens * d * 4).unwrap();
                let enc_c = device.encode().unwrap();
                encode_moe_combine_canonical(
                    &enc_c,
                    &stream_ws.wave_expert_y,
                    &stream_ws.identity_assign_to_grouped,
                    tokens,
                    d,
                    top_k,
                    ey_bf16_multi,
                    MoeCombineEpilogue::PlainOut(&out_multi),
                )
                .unwrap();
                enc_c.finish().unwrap();
                let multi_out = out_multi.read_f32().unwrap();

                // Bit-exact vs FullResident on every non-W4A8 path (and W4A8 matches FullResident W4A8 bit-exact!).
                assert_eq!(
                    max_abs_diff(&multi_out, &full_out),
                    0.0,
                    "multi-wave split-w13 ({prec_case:?}, {path:?}, T={tokens}) must match FullResident bit-exact"
                );

                // FP64 CPU oracle check.
                let cpu_ref = cpu_moe_oracle_f64(
                    &x_all[..tokens * d],
                    &ids,
                    &wts,
                    &w13_dequant,
                    &w2_dequant,
                    tokens,
                    top_k,
                    d,
                    inter,
                );
                let (rel_l2, cos_sim) = rel_l2_and_cos_sim(&multi_out, &cpu_ref);
                let diff = max_abs_diff(&multi_out, &cpu_ref);
                match path {
                    SplitPath::TensorW4A8 => {
                        assert!(
                            rel_l2 <= 2.5e-2 && cos_sim >= 0.999,
                            "W4A8 split-w13 multi-wave ({prec_case:?}, T={tokens}) FP64 parity failed: rel_l2={rel_l2}, cos_sim={cos_sim}"
                        );
                    }
                    SplitPath::IndirectGemv if !ey_bf16_multi => {
                        assert!(
                            diff <= TOLERANCE_ABS,
                            "FP32-y split-w13 multi-wave ({prec_case:?}, T={tokens}) FP64 parity failed: max_abs={diff}"
                        );
                    }
                    SplitPath::BucketedHmma if matches!(prec_case, SplitPrecCase::F32) => {
                        assert!(
                            diff <= TOLERANCE_ABS,
                            "F32 split-w13 multi-wave (T={tokens}) FP64 parity failed: max_abs={diff}"
                        );
                    }
                    _ => {
                        assert!(
                            rel_l2 <= 1e-3 && cos_sim >= 0.9999,
                            "split-w13 multi-wave ({prec_case:?}, {path:?}, T={tokens}) FP64 parity failed: rel_l2={rel_l2}, cos_sim={cos_sim}, max_abs={diff}"
                        );
                    }
                }
            }
        }

        // 3. Large-batch `M = 513` split-w13 wave parity check (`Q4G64`, `slots == top_k`) + negative controls
        //    on `wave_slot_ids` buffer bounds and `wave_assign > total_assign`.
        let m513 = 513usize;
        let q4_prec = MoeSlotPrecision::from_affine_geometry(4, d, inter).unwrap();
        let mut pool_513 =
            MoeLayerSlotPool::allocate_split(&device, slot_count_multi, q4_prec).unwrap();
        let mut full_513 = MoeLayerSlotPool::allocate_split(&device, num_experts, q4_prec).unwrap();
        let g513 = RawAffineMatrix::generate(4, num_experts, inter, d, 0x6101);
        let u513 = RawAffineMatrix::generate(4, num_experts, inter, d, 0x6102);
        let w2_513 = RawAffineMatrix::generate(4, num_experts, d, inter, 0x6103);
        let hp513 = inter * g513.packed_row_bytes;
        let hsb513 = inter * g513.sb_row_bytes;
        let w2p513 = d * w2_513.packed_row_bytes;
        let w2sb513 = d * w2_513.sb_row_bytes;
        for e in 0..num_experts {
            full_513
                .write_w13_gate_slot_bytes(
                    e,
                    &g513.packed_bytes[e * hp513..(e + 1) * hp513],
                    Some((
                        &g513.scales_bytes[e * hsb513..(e + 1) * hsb513],
                        &g513.biases_bytes[e * hsb513..(e + 1) * hsb513],
                    )),
                )
                .unwrap();
            full_513
                .write_w13_up_slot_bytes(
                    e,
                    &u513.packed_bytes[e * hp513..(e + 1) * hp513],
                    Some((
                        &u513.scales_bytes[e * hsb513..(e + 1) * hsb513],
                        &u513.biases_bytes[e * hsb513..(e + 1) * hsb513],
                    )),
                )
                .unwrap();
            full_513
                .write_w2_slot_bytes(
                    e,
                    &w2_513.packed_bytes[e * w2p513..(e + 1) * w2p513],
                    Some((
                        &w2_513.scales_bytes[e * w2sb513..(e + 1) * w2sb513],
                        &w2_513.biases_bytes[e * w2sb513..(e + 1) * w2sb513],
                    )),
                )
                .unwrap();
        }

        let x513 = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(m513 * d, 0x6201, 1.0)))
            .unwrap();
        let logits513 = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(m513 * num_experts, 0x6202, 1.0)))
            .unwrap();
        let ws513_full =
            MoeGroupedWorkspace::allocate(&device, m513, num_experts, top_k, d, inter).unwrap();
        let ws513_stream =
            MoeGroupedWorkspace::allocate(&device, m513, num_experts, top_k, d, inter).unwrap();
        let scratch513 =
            MoeTensorPrefillScratch::allocate_with_inter(&device, m513, top_k, d, inter).unwrap();
        let mut sws513 = MoeStreamWorkspace::allocate(&device, m513, top_k, d).unwrap();

        let enc_r = device.encode().unwrap();
        encode_moe_route_topk(
            &enc_r,
            &logits513,
            None,
            &ws513_full.topk_ids,
            &ws513_full.topk_weights,
            m513,
            num_experts,
            top_k,
            MoeScoringKind::Sigmoid,
            1.0,
            true,
        )
        .unwrap();
        enc_r.finish().unwrap();
        let ids513 = ws513_full.topk_ids.read_u32().unwrap();
        let wts513 = ws513_full.topk_weights.read_f32().unwrap();
        let mut swts513 = ws513_stream.topk_weights.clone();
        swts513.write_f32(&wts513).unwrap();

        let out513_ref = device.buffer(m513 * d * 4).unwrap();
        let enc_ref = device.encode().unwrap();
        if device.supports_moe_tensor_gemm() {
            encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                &enc_ref,
                &x513,
                None,
                full_513.w13_split_view().unwrap(),
                full_513.w2_view(),
                &ws513_full,
                &scratch513,
                m513,
                num_experts,
                top_k,
                d,
                inter,
                activation,
                MoeCombineEpilogue::PlainOut(&out513_ref),
            )
            .unwrap();
        } else {
            encode_moe_bucketed_gemm_w13_with_epilogue(
                &enc_ref,
                &x513,
                full_513.w13_split_view().unwrap(),
                full_513.w2_view(),
                &ws513_full,
                m513,
                num_experts,
                top_k,
                d,
                inter,
                activation,
                MoeCombineEpilogue::PlainOut(&out513_ref),
            )
            .unwrap();
        }
        enc_ref.finish().unwrap();

        let mut ey_bf16_513 = false;
        let total513 = m513 * top_k;
        for wave_idx in 0..(num_experts / slot_count_multi) {
            let base_e = wave_idx * slot_count_multi;
            for s in 0..slot_count_multi {
                let e = base_e + s;
                pool_513
                    .write_w13_gate_slot_bytes(
                        s,
                        &g513.packed_bytes[e * hp513..(e + 1) * hp513],
                        Some((
                            &g513.scales_bytes[e * hsb513..(e + 1) * hsb513],
                            &g513.biases_bytes[e * hsb513..(e + 1) * hsb513],
                        )),
                    )
                    .unwrap();
                pool_513
                    .write_w13_up_slot_bytes(
                        s,
                        &u513.packed_bytes[e * hp513..(e + 1) * hp513],
                        Some((
                            &u513.scales_bytes[e * hsb513..(e + 1) * hsb513],
                            &u513.biases_bytes[e * hsb513..(e + 1) * hsb513],
                        )),
                    )
                    .unwrap();
                pool_513
                    .write_w2_slot_bytes(
                        s,
                        &w2_513.packed_bytes[e * w2p513..(e + 1) * w2p513],
                        Some((
                            &w2_513.scales_bytes[e * w2sb513..(e + 1) * w2sb513],
                            &w2_513.biases_bytes[e * w2sb513..(e + 1) * w2sb513],
                        )),
                    )
                    .unwrap();
            }
            let mut w_slots = vec![SLOT_ABSENT; total513];
            let mut w_assign = 0usize;
            for (a, &eid) in ids513.iter().enumerate() {
                let eu = eid as usize;
                if eu >= base_e && eu < base_e + slot_count_multi {
                    w_slots[a] = (eu - base_e) as u32;
                    w_assign += 1;
                }
            }
            sws513.write_wave_topk_ids(wave_idx, &w_slots).unwrap();
            let enc_w = device.encode().unwrap();
            ey_bf16_513 = if device.supports_moe_tensor_gemm() {
                encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
                    &enc_w,
                    sws513.wave_topk_buffer(wave_idx),
                    &x513,
                    None,
                    pool_513.w13_split_view().unwrap(),
                    pool_513.w2_view(),
                    &ws513_stream,
                    &scratch513,
                    m513,
                    slot_count_multi,
                    top_k,
                    w_assign,
                    d,
                    inter,
                    activation,
                )
                .unwrap()
            } else {
                encode_moe_bucketed_gemm_w13_wave(
                    &enc_w,
                    sws513.wave_topk_buffer(wave_idx),
                    &x513,
                    pool_513.w13_split_view().unwrap(),
                    pool_513.w2_view(),
                    &ws513_stream,
                    m513,
                    slot_count_multi,
                    top_k,
                    w_assign,
                    d,
                    inter,
                    activation,
                )
                .unwrap()
            };
            if w_assign > 0 {
                sws513
                    .encode_scatter_wave_y(
                        &enc_w,
                        sws513.wave_topk_buffer(wave_idx),
                        &ws513_stream.assign_to_grouped,
                        &ws513_stream.expert_y,
                        total513,
                        d,
                        ey_bf16_513,
                    )
                    .unwrap();
            }
            enc_w.finish().unwrap();
        }
        let out513_stream = device.buffer(m513 * d * 4).unwrap();
        let enc_c = device.encode().unwrap();
        encode_moe_combine_canonical(
            &enc_c,
            &sws513.wave_expert_y,
            &sws513.identity_assign_to_grouped,
            m513,
            d,
            top_k,
            ey_bf16_513,
            MoeCombineEpilogue::PlainOut(&out513_stream),
        )
        .unwrap();
        enc_c.finish().unwrap();
        assert_eq!(
            max_abs_diff(
                &out513_stream.read_f32().unwrap(),
                &out513_ref.read_f32().unwrap()
            ),
            0.0,
            "M=513 multi-wave split-w13 must match FullResident bit-exact"
        );

        // Exercise `TensorW4A8` split-w13 wave at `M = 513` (`BM = 128` bucket + `M > 128` 3-pass planner).
        if device.supports_w4a8_tensor_matmul() {
            let out513_w4a8_ref = device.buffer(m513 * d * 4).unwrap();
            let enc_w4a8_ref = device.encode().unwrap();
            encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                &enc_w4a8_ref,
                &x513,
                full_513.w13_split_view().unwrap(),
                full_513.w2_view(),
                &ws513_full,
                &scratch513,
                m513,
                num_experts,
                top_k,
                d,
                inter,
                activation,
                MoeCombineEpilogue::PlainOut(&out513_w4a8_ref),
            )
            .unwrap();
            enc_w4a8_ref.finish().unwrap();

            let mut ey_bf16_w4a8_513 = false;
            for wave_idx in 0..(num_experts / slot_count_multi) {
                let base_e = wave_idx * slot_count_multi;
                for s in 0..slot_count_multi {
                    let e = base_e + s;
                    pool_513
                        .write_w13_gate_slot_bytes(
                            s,
                            &g513.packed_bytes[e * hp513..(e + 1) * hp513],
                            Some((
                                &g513.scales_bytes[e * hsb513..(e + 1) * hsb513],
                                &g513.biases_bytes[e * hsb513..(e + 1) * hsb513],
                            )),
                        )
                        .unwrap();
                    pool_513
                        .write_w13_up_slot_bytes(
                            s,
                            &u513.packed_bytes[e * hp513..(e + 1) * hp513],
                            Some((
                                &u513.scales_bytes[e * hsb513..(e + 1) * hsb513],
                                &u513.biases_bytes[e * hsb513..(e + 1) * hsb513],
                            )),
                        )
                        .unwrap();
                    pool_513
                        .write_w2_slot_bytes(
                            s,
                            &w2_513.packed_bytes[e * w2p513..(e + 1) * w2p513],
                            Some((
                                &w2_513.scales_bytes[e * w2sb513..(e + 1) * w2sb513],
                                &w2_513.biases_bytes[e * w2sb513..(e + 1) * w2sb513],
                            )),
                        )
                        .unwrap();
                }
                let mut w_slots = vec![SLOT_ABSENT; total513];
                let mut w_assign = 0usize;
                for (a, &eid) in ids513.iter().enumerate() {
                    let eu = eid as usize;
                    if eu >= base_e && eu < base_e + slot_count_multi {
                        w_slots[a] = (eu - base_e) as u32;
                        w_assign += 1;
                    }
                }
                sws513.write_wave_topk_ids(wave_idx, &w_slots).unwrap();
                let enc_w = device.encode().unwrap();
                ey_bf16_w4a8_513 = encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
                    &enc_w,
                    sws513.wave_topk_buffer(wave_idx),
                    &x513,
                    pool_513.w13_split_view().unwrap(),
                    pool_513.w2_view(),
                    &ws513_stream,
                    &scratch513,
                    m513,
                    slot_count_multi,
                    top_k,
                    w_assign,
                    d,
                    inter,
                    activation,
                )
                .unwrap();
                if w_assign > 0 {
                    sws513
                        .encode_scatter_wave_y(
                            &enc_w,
                            sws513.wave_topk_buffer(wave_idx),
                            &ws513_stream.assign_to_grouped,
                            &ws513_stream.expert_y,
                            total513,
                            d,
                            ey_bf16_w4a8_513,
                        )
                        .unwrap();
                }
                enc_w.finish().unwrap();
            }
            let out513_w4a8_stream = device.buffer(m513 * d * 4).unwrap();
            let enc_c = device.encode().unwrap();
            encode_moe_combine_canonical(
                &enc_c,
                &sws513.wave_expert_y,
                &sws513.identity_assign_to_grouped,
                m513,
                d,
                top_k,
                ey_bf16_w4a8_513,
                MoeCombineEpilogue::PlainOut(&out513_w4a8_stream),
            )
            .unwrap();
            enc_c.finish().unwrap();
            assert_eq!(
                max_abs_diff(
                    &out513_w4a8_stream.read_f32().unwrap(),
                    &out513_w4a8_ref.read_f32().unwrap()
                ),
                0.0,
                "M=513 multi-wave TensorW4A8 split-w13 must match FullResident bit-exact"
            );
        }

        // Negative controls on `wave_assign > total_assign` and undersized `wave_slot_ids`.
        let tiny_ids = device.buffer(4).unwrap();
        let x16 = x_buf.byte_slice(0, 16 * d * 4).unwrap();
        let enc_neg = device.encode().unwrap();
        // `wave_assign = 65 > 16 * 4 = 64` rejected on all four `*_w13_wave` entrypoints.
        assert!(encode_moe_indirect_gemv_w13_wave(
            &enc_neg,
            stream_ws.wave_topk_buffer(0),
            &x16,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            16,
            slot_count_multi,
            top_k,
            16 * top_k + 1,
            d,
            inter,
            activation,
        )
        .is_err());
        assert!(encode_moe_bucketed_gemm_w13_wave(
            &enc_neg,
            stream_ws.wave_topk_buffer(0),
            &x16,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            16,
            slot_count_multi,
            top_k,
            16 * top_k + 1,
            d,
            inter,
            activation,
        )
        .is_err());
        assert!(encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
            &enc_neg,
            stream_ws.wave_topk_buffer(0),
            &x16,
            None,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            &scratch_stream,
            16,
            slot_count_multi,
            top_k,
            16 * top_k + 1,
            d,
            inter,
            activation,
        )
        .is_err());
        assert!(encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
            &enc_neg,
            stream_ws.wave_topk_buffer(0),
            &x16,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            &scratch_stream,
            16,
            slot_count_multi,
            top_k,
            16 * top_k + 1,
            d,
            inter,
            activation,
        )
        .is_err());
        // Undersized `wave_slot_ids` buffer (`4 B < 16 * 4 * 4 = 256 B`) rejected on all four.
        assert!(encode_moe_indirect_gemv_w13_wave(
            &enc_neg,
            &tiny_ids,
            &x16,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            16,
            slot_count_multi,
            top_k,
            1,
            d,
            inter,
            activation,
        )
        .is_err());
        assert!(encode_moe_bucketed_gemm_w13_wave(
            &enc_neg,
            &tiny_ids,
            &x16,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            16,
            slot_count_multi,
            top_k,
            1,
            d,
            inter,
            activation,
        )
        .is_err());
        assert!(encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
            &enc_neg,
            &tiny_ids,
            &x16,
            None,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            &scratch_stream,
            16,
            slot_count_multi,
            top_k,
            1,
            d,
            inter,
            activation,
        )
        .is_err());
        assert!(encode_moe_bucketed_gemm_tensor_w4a8_w13_wave(
            &enc_neg,
            &tiny_ids,
            &x16,
            pool_513.w13_split_view().unwrap(),
            pool_513.w2_view(),
            &ws_stream,
            &scratch_stream,
            16,
            slot_count_multi,
            top_k,
            1,
            d,
            inter,
            activation,
        )
        .is_err());
        enc_neg.finish().unwrap();
    }

    #[test]
    fn raw_split_slot_pool_targets_validation_and_bounds() {
        let device = Device::open(&[]).expect("open Metal device");
        // Non-16-byte-aligned raw GGML sizes round up cleanly to 16-byte DMA slot strides.
        let prec = MoeSlotPrecision::from_raw_split_bytes(450, 450, 594).unwrap();
        assert_eq!(
            prec,
            MoeSlotPrecision::RawSplit {
                gate_stride: 464,
                up_stride: 464,
                down_stride: 608,
            }
        );
        assert_eq!(prec.bytes_per_expert().unwrap(), 464 + 464 + 608);

        // Interleaved allocation must be rejected for RawSplit.
        assert!(MoeLayerSlotPool::allocate(&device, 4, prec).is_err());

        // Split allocation succeeds with exact demand-paged sizes and distinct targets.
        let mut pool = MoeLayerSlotPool::allocate_split(&device, 4, prec).unwrap();
        assert_eq!(pool.slot_count(), 4);
        assert_eq!(pool.w13_layout(), MoeW13Layout::Split);
        assert_eq!(pool.resident_bytes(), 4 * (464 + 464 + 608));

        let (g_buf, u_buf, d_buf) = pool.raw_split_buffers().unwrap();
        assert_eq!(g_buf.len(), 4 * 464);
        assert_eq!(u_buf.len(), 4 * 464);
        assert_eq!(d_buf.len(), 4 * 608);

        match pool.w13_gate_slot_target(2).unwrap() {
            MoeSlotWriteTarget::Dense {
                weight_offset,
                weight_bytes,
                ..
            } => {
                assert_eq!(weight_offset, 2 * 464);
                assert_eq!(weight_bytes, 464);
            }
            _ => panic!("expected Dense write target for RawSplit gate"),
        }
        match pool.w2_slot_target(3).unwrap() {
            MoeSlotWriteTarget::Dense {
                weight_offset,
                weight_bytes,
                ..
            } => {
                assert_eq!(weight_offset, 3 * 608);
                assert_eq!(weight_bytes, 608);
            }
            _ => panic!("expected Dense write target for RawSplit down"),
        }
        assert!(pool.w13_slot_target(0).is_err());
        assert!(pool.w13_gate_slot_target(4).is_err());

        // Host write accepts unpadded raw bytes (<= slot_stride) and rejects overflow.
        let raw_gate = vec![0xA5u8; 450];
        let raw_down = vec![0x5Au8; 594];
        pool.write_w13_gate_slot_bytes(1, &raw_gate, None).unwrap();
        pool.write_w13_up_slot_bytes(1, &raw_gate, None).unwrap();
        pool.write_w2_slot_bytes(1, &raw_down, None).unwrap();
        assert!(pool
            .write_w13_gate_slot_bytes(1, &vec![0u8; 465], None)
            .is_err());
        assert!(pool.write_w2_slot_bytes(1, &vec![0u8; 609], None).is_err());

        let (g_buf, _, d_buf) = pool.raw_split_buffers().unwrap();
        assert_eq!(g_buf.read_range(464, 450).unwrap(), raw_gate);
        assert_eq!(d_buf.read_range(608, 594).unwrap(), raw_down);
    }

    #[test]
    fn mxfp4_single_matrix_slot_pool_alignment_zero_overhead_and_residency() {
        // Invalid geometries must be rejected cleanly before touching GPU allocations.
        assert!(
            MoeSlotPrecision::from_mxfp4_geometry(48, 64, MoeW13Layout::Single).is_err(),
            "hidden_size=48 is not a multiple of 32"
        );
        assert!(
            MoeSlotPrecision::from_mxfp4_geometry(64, 48, MoeW13Layout::Single).is_err(),
            "intermediate_size=48 is not a multiple of 32"
        );
        assert!(
            MoeSlotPrecision::from_mxfp4_geometry(32, 32, MoeW13Layout::Single).is_ok(),
            "32 * (32/32) = 32 is 16-byte aligned"
        );
        // Hidden=4096, inter=512 (canonical 512-expert geometry):
        let precision =
            MoeSlotPrecision::from_mxfp4_geometry(4096, 512, MoeW13Layout::Single).unwrap();
        let MoeSlotPrecision::Mxfp4 {
            w13_packed_stride,
            w13_scale_stride,
            w2_packed_stride,
            w2_scale_stride,
        } = precision
        else {
            panic!("expected MoeSlotPrecision::Mxfp4");
        };
        // Single-matrix w1: [512, 4096] -> packed = 512 * 2048 = 1,048,576 B; scales = 512 * 128 = 65,536 B.
        // w2: [4096, 512] -> packed = 4096 * 256 = 1,048,576 B; scales = 4096 * 16 = 65,536 B.
        assert_eq!(w13_packed_stride, 512 * (4096 / 2));
        assert_eq!(w13_scale_stride, 512 * (4096 / 32));
        assert_eq!(w2_packed_stride, 4096 * (512 / 2));
        assert_eq!(w2_scale_stride, 4096 * (512 / 32));
        assert_eq!(w13_scale_stride % 16, 0);
        assert_eq!(w2_scale_stride % 16, 0);

        let Ok(device) = Device::open(&[]) else {
            return;
        };
        let bad_precision = MoeSlotPrecision::Mxfp4 {
            w13_packed_stride: 64,
            w13_scale_stride: 12,
            w2_packed_stride: 64,
            w2_scale_stride: 16,
        };
        assert!(
            MoeLayerSlotPool::allocate_single(&device, 4, bad_precision).is_err(),
            "non-16-byte-aligned w1 scale stride must be rejected"
        );

        let slot_count = 4usize;
        let pool = MoeLayerSlotPool::allocate_single(&device, slot_count, precision).unwrap();
        assert_eq!(pool.w13_layout(), MoeW13Layout::Single);
        assert_eq!(pool.slot_count(), slot_count);
        let expected_bytes = slot_count
            * (w13_packed_stride + w13_scale_stride + w2_packed_stride + w2_scale_stride);
        assert_eq!(
            pool.resident_bytes(),
            expected_bytes,
            "Single MXFP4 pool must allocate 0 B for w3 and 0 B for biases"
        );
        for slot in 0..slot_count {
            let w1_off = pool.w1_slot_offsets(slot).unwrap();
            let w2_off = pool.w2_slot_offsets(slot).unwrap();
            let MoeSlotOffsets::Mxfp4 {
                packed_offset: p1,
                scales_offset: s1,
                ..
            } = w1_off
            else {
                panic!("expected Mxfp4 offsets");
            };
            let MoeSlotOffsets::Mxfp4 {
                packed_offset: p2,
                scales_offset: s2,
                ..
            } = w2_off
            else {
                panic!("expected Mxfp4 offsets");
            };
            assert_eq!(p1 % 16, 0);
            assert_eq!(s1 % 16, 0);
            assert_eq!(p2 % 16, 0);
            assert_eq!(s2 % 16, 0);
            assert!(pool.w1_slot_target(slot).is_ok());
        }
        assert!(pool.w1_view().is_ok());
        assert!(pool.w13_split_view().is_err());
        // In-place FullResident promotion re-includes all 4 backing buffers cleanly.
        pool.include_in_residency(&device);
    }

    #[test]
    fn mxfp4_single_matrix_multi_wave_matches_full_resident_bit_exact() {
        let mut kernels = required_loop_ops_kernels();
        kernels.extend_from_slice(super::super::mxfp4::MXFP4_KERNELS);
        kernels.extend_from_slice(super::super::mxfp4::MXFP4_TENSOR_KERNELS);
        kernels.push(super::super::relpos_prefill::MOE_GATHER_X_HALF_KERNEL);
        kernels.sort_unstable();
        kernels.dedup();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        let num_experts = 12usize;
        let top_k = 4usize;
        let slot_count = top_k; // 3 waves of 4 slots covering 12 experts
        let hidden_size = 128usize;
        let intermediate_size = 64usize;
        let activation = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        };

        let precision = MoeSlotPrecision::from_mxfp4_geometry(
            hidden_size,
            intermediate_size,
            MoeW13Layout::Single,
        )
        .unwrap();
        let w1_packed_per_e = intermediate_size * (hidden_size / 2);
        let w1_scales_per_e = intermediate_size * (hidden_size / 32);
        let w2_packed_per_e = hidden_size * (intermediate_size / 2);
        let w2_scales_per_e = hidden_size * (intermediate_size / 32);

        // Deterministic synthetic OCP MXFP4 weights (no e=255 NaN scales).
        let mut state: u64 = 0x51A7_E501_C0DE_1234;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let w1_packed_all: Vec<u8> = (0..num_experts * w1_packed_per_e)
            .map(|_| next_u8())
            .collect();
        let w1_scales_all: Vec<u8> = (0..num_experts * w1_scales_per_e)
            .map(|_| 121u8 + (next_u8() % 9))
            .collect();
        let w2_packed_all: Vec<u8> = (0..num_experts * w2_packed_per_e)
            .map(|_| next_u8())
            .collect();
        let w2_scales_all: Vec<u8> = (0..num_experts * w2_scales_per_e)
            .map(|_| 121u8 + (next_u8() % 9))
            .collect();

        let mut full_pool =
            MoeLayerSlotPool::allocate_single(&device, num_experts, precision).unwrap();
        for e in 0..num_experts {
            full_pool
                .write_w1_slot_bytes(
                    e,
                    &w1_packed_all[e * w1_packed_per_e..(e + 1) * w1_packed_per_e],
                    Some((
                        &w1_scales_all[e * w1_scales_per_e..(e + 1) * w1_scales_per_e],
                        &[],
                    )),
                )
                .unwrap();
            full_pool
                .write_w2_slot_bytes(
                    e,
                    &w2_packed_all[e * w2_packed_per_e..(e + 1) * w2_packed_per_e],
                    Some((
                        &w2_scales_all[e * w2_scales_per_e..(e + 1) * w2_scales_per_e],
                        &[],
                    )),
                )
                .unwrap();
        }
        let mut wave_pool =
            MoeLayerSlotPool::allocate_single(&device, slot_count, precision).unwrap();

        let test_cases: &[(usize, &str)] = &[(1, "gemv_r1"), (5, "gemv_r8"), (24, "gemm_mma")];
        let max_tokens = 24usize;
        let mut ws_full = MoeGroupedWorkspace::allocate(
            &device,
            max_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .unwrap();
        let mut ws_wave = MoeGroupedWorkspace::allocate(
            &device,
            max_tokens,
            slot_count,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .unwrap();
        let mut sws =
            MoeStreamWorkspace::allocate(&device, max_tokens, top_k, hidden_size).unwrap();
        let scratch_full = MoeTensorPrefillScratch::allocate_with_inter(
            &device,
            max_tokens,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .unwrap();
        let scratch_wave = MoeTensorPrefillScratch::allocate_with_inter(
            &device,
            max_tokens,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .unwrap();

        let mut run_case = |wave_pool: &mut MoeLayerSlotPool,
                            m: usize,
                            mode: &str,
                            use_tensor: bool| {
            let x_vals: Vec<f32> = (0..m * hidden_size)
                .map(|i| (((i * 37 + m * 13) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let mut x_buf = device.buffer(x_vals.len() * 4).unwrap();
            x_buf.write_f32(&x_vals).unwrap();

            let total_assign = m * top_k;
            let mut topk_ids = Vec::with_capacity(total_assign);
            let mut topk_weights = Vec::with_capacity(total_assign);
            for t in 0..m {
                for k in 0..top_k {
                    topk_ids.push(((t * 3 + k * 3 + 1) % num_experts) as u32);
                    topk_weights.push(0.1 + 0.2 * (k as f32 + 1.0));
                }
            }
            ws_full.topk_ids.write_u32(&topk_ids).unwrap();
            ws_full.topk_weights.write_f32(&topk_weights).unwrap();
            ws_wave.topk_weights.write_f32(&topk_weights).unwrap();

            let out_full = device.buffer(m * hidden_size * 4).unwrap();
            let MoeExpertWeights::Mxfp4 {
                packed: fw1p,
                scales: fw1s,
            } = full_pool.w1_view().unwrap()
            else {
                unreachable!();
            };
            let MoeExpertWeights::Mxfp4 {
                packed: fw2p,
                scales: fw2s,
            } = full_pool.w2_view()
            else {
                unreachable!();
            };

            let enc_ref = device.encode().unwrap();
            if use_tensor {
                super::super::mxfp4::encode_moe_mxfp4_single_bucketed_tensor(
                    &enc_ref,
                    &x_buf,
                    fw1p,
                    fw1s,
                    fw2p,
                    fw2s,
                    &ws_full,
                    &scratch_full,
                    &out_full,
                    m,
                    activation,
                )
                .unwrap();
            } else if m <= 16 {
                super::super::mxfp4::encode_moe_mxfp4_single_indirect_gemv(
                    &enc_ref, &x_buf, fw1p, fw1s, fw2p, fw2s, &ws_full, &out_full, m, activation,
                )
                .unwrap();
            } else {
                super::super::mxfp4::encode_moe_mxfp4_single_bucketed_mma(
                    &enc_ref, &x_buf, fw1p, fw1s, fw2p, fw2s, &ws_full, &out_full, m, activation,
                )
                .unwrap();
            }
            enc_ref.finish().unwrap();

            let mut ey_bf16 = false;
            for (wave_idx, base_e) in (0..num_experts).step_by(slot_count).enumerate() {
                for s in 0..slot_count {
                    let e = base_e + s;
                    wave_pool
                        .write_w1_slot_bytes(
                            s,
                            &w1_packed_all[e * w1_packed_per_e..(e + 1) * w1_packed_per_e],
                            Some((
                                &w1_scales_all[e * w1_scales_per_e..(e + 1) * w1_scales_per_e],
                                &[],
                            )),
                        )
                        .unwrap();
                    wave_pool
                        .write_w2_slot_bytes(
                            s,
                            &w2_packed_all[e * w2_packed_per_e..(e + 1) * w2_packed_per_e],
                            Some((
                                &w2_scales_all[e * w2_scales_per_e..(e + 1) * w2_scales_per_e],
                                &[],
                            )),
                        )
                        .unwrap();
                }
                let mut w_slots = vec![SLOT_ABSENT; total_assign];
                let mut w_assign = 0usize;
                for (a, &eid) in topk_ids.iter().enumerate() {
                    let eu = eid as usize;
                    if eu >= base_e && eu < base_e + slot_count {
                        w_slots[a] = (eu - base_e) as u32;
                        w_assign += 1;
                    }
                }
                sws.write_wave_topk_ids(wave_idx, &w_slots).unwrap();

                let enc_w = device.encode().unwrap();
                let w13_single = MoeW13Weights::Single(wave_pool.w1_view().unwrap());
                let w2_view = wave_pool.w2_view();
                ey_bf16 = if use_tensor {
                    encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_wave(
                        &enc_w,
                        sws.wave_topk_buffer(wave_idx),
                        &x_buf,
                        None,
                        w13_single,
                        w2_view,
                        &ws_wave,
                        &scratch_wave,
                        m,
                        slot_count,
                        top_k,
                        w_assign,
                        hidden_size,
                        intermediate_size,
                        activation,
                    )
                    .unwrap()
                } else if m <= 16 {
                    encode_moe_indirect_gemv_w13_wave(
                        &enc_w,
                        sws.wave_topk_buffer(wave_idx),
                        &x_buf,
                        w13_single,
                        w2_view,
                        &ws_wave,
                        m,
                        slot_count,
                        top_k,
                        w_assign,
                        hidden_size,
                        intermediate_size,
                        activation,
                    )
                    .unwrap()
                } else {
                    encode_moe_bucketed_gemm_w13_wave(
                        &enc_w,
                        sws.wave_topk_buffer(wave_idx),
                        &x_buf,
                        w13_single,
                        w2_view,
                        &ws_wave,
                        m,
                        slot_count,
                        top_k,
                        w_assign,
                        hidden_size,
                        intermediate_size,
                        activation,
                    )
                    .unwrap()
                };
                assert!(!ey_bf16, "Single MXFP4 waves emit FP32 expert_y");
                if w_assign > 0 {
                    sws.encode_scatter_wave_y(
                        &enc_w,
                        sws.wave_topk_buffer(wave_idx),
                        &ws_wave.assign_to_grouped,
                        &ws_wave.expert_y,
                        total_assign,
                        hidden_size,
                        ey_bf16,
                    )
                    .unwrap();
                }
                enc_w.finish().unwrap();
            }

            let out_stream = device.buffer(m * hidden_size * 4).unwrap();
            let enc_c = device.encode().unwrap();
            encode_moe_combine_canonical(
                &enc_c,
                &sws.wave_expert_y,
                &sws.identity_assign_to_grouped,
                m,
                hidden_size,
                top_k,
                ey_bf16,
                MoeCombineEpilogue::PlainOut(&out_stream),
            )
            .unwrap();
            enc_c.finish().unwrap();

            let ref_vals = out_full.read_f32().unwrap();
            let stream_vals = out_stream.read_f32().unwrap();
            assert_eq!(
                max_abs_diff(&stream_vals, &ref_vals),
                0.0,
                "Single MXFP4 multi-wave ({mode}, tensor={use_tensor}) must match FullResident bit-exact"
            );
        };

        for &(m, mode) in test_cases {
            run_case(&mut wave_pool, m, mode, false);
        }
        if device.supports_moe_tensor_gemm() {
            run_case(&mut wave_pool, 24, "gemm_tensor", true);
        }
    }
}
