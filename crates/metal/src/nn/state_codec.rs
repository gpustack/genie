//! Host dispatch wrappers for generic recurrent state codec kernels
//! (`nn_state_codec.metal`).

use super::{Buffer, Encoder, GpuError};

/// Number of consecutive `f32` elements sharing one `bf16` scale in the
/// block-32 `int8` state codec.
pub const STATE_CODEC_BLOCK: usize = 32;

/// Number of values owned by a single thread in the `int8` block-32 codec
/// (`2` neighboring threads form one `32`-element block via `simd_shuffle_xor`).
pub const STATE_CODEC_THREAD_VALUES: usize = 16;

const STATE_CODEC_TG_THREADS: usize = 256;

pub const STATE_CODEC_QUANTIZE_I8_B32_KERNEL: &str = "state_codec_quantize_f32_to_i8_b32";
pub const STATE_CODEC_DEQUANTIZE_I8_B32_KERNEL: &str = "state_codec_dequantize_i8_to_f32_b32";
pub const STATE_CODEC_ENCODE_BF16_KERNEL: &str = "state_codec_encode_f32_to_bf16";
pub const STATE_CODEC_DECODE_BF16_KERNEL: &str = "state_codec_decode_bf16_to_f32";
pub const STATE_CODEC_COPY_F32_KERNEL: &str = "state_codec_copy_f32";

/// Every MSL entry point compiled from `nn_state_codec.metal`.
pub const STATE_CODEC_KERNELS: &[&str] = &[
    STATE_CODEC_QUANTIZE_I8_B32_KERNEL,
    STATE_CODEC_DEQUANTIZE_I8_B32_KERNEL,
    STATE_CODEC_ENCODE_BF16_KERNEL,
    STATE_CODEC_DECODE_BF16_KERNEL,
    STATE_CODEC_COPY_F32_KERNEL,
];

/// Byte offset of the `bf16` scale table inside one layer's block-32 `int8`
/// encoded buffer.
#[inline]
pub const fn state_codec_i8_b32_scales_offset(elements_per_layer: usize) -> usize {
    elements_per_layer
}

/// Total encoded bytes per layer for the block-32 `int8` + `bf16` scale codec.
#[inline]
pub const fn state_codec_i8_b32_layer_bytes(elements_per_layer: usize) -> usize {
    elements_per_layer + (elements_per_layer / STATE_CODEC_BLOCK) * std::mem::size_of::<u16>()
}

/// Shape and stride descriptor for multi-layer GPU state encoding/decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCodecShape {
    pub layers: usize,
    pub elements_per_layer: usize,
    pub state_layer_bytes: usize,
    pub encoded_layer_bytes: usize,
}

impl StateCodecShape {
    /// Construct a packed descriptor for `layers` contiguous layers of
    /// `elements_per_layer` `f32` elements.
    pub fn packed_i8_b32(layers: usize, elements_per_layer: usize) -> Result<Self, GpuError> {
        let shape = Self {
            layers,
            elements_per_layer,
            state_layer_bytes: elements_per_layer * std::mem::size_of::<f32>(),
            encoded_layer_bytes: state_codec_i8_b32_layer_bytes(elements_per_layer),
        };
        shape.validate_i8_b32()?;
        Ok(shape)
    }

    /// Construct a packed descriptor for `layers` contiguous layers encoded as
    /// RNE `bf16`.
    pub fn packed_bf16(layers: usize, elements_per_layer: usize) -> Result<Self, GpuError> {
        let shape = Self {
            layers,
            elements_per_layer,
            state_layer_bytes: elements_per_layer * std::mem::size_of::<f32>(),
            encoded_layer_bytes: elements_per_layer * std::mem::size_of::<u16>(),
        };
        shape.validate_bf16()?;
        Ok(shape)
    }

    fn validate_i8_b32(&self) -> Result<(), GpuError> {
        if self.layers == 0 || self.elements_per_layer == 0 {
            return Err(GpuError::Encode(
                "state codec requires non-zero layers and elements_per_layer".to_owned(),
            ));
        }
        if !self.elements_per_layer.is_multiple_of(STATE_CODEC_BLOCK) {
            return Err(GpuError::Encode(format!(
                "state codec block-32 requires elements_per_layer ({}) to be a multiple of {STATE_CODEC_BLOCK}",
                self.elements_per_layer
            )));
        }
        let min_state = self
            .elements_per_layer
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| GpuError::Encode("state codec f32 byte count overflow".to_owned()))?;
        let min_codes = state_codec_i8_b32_layer_bytes(self.elements_per_layer);
        if self.state_layer_bytes < min_state {
            return Err(GpuError::Encode(format!(
                "state_layer_bytes ({}) is smaller than {min_state}",
                self.state_layer_bytes
            )));
        }
        if self.encoded_layer_bytes < min_codes {
            return Err(GpuError::Encode(format!(
                "encoded_layer_bytes ({}) is smaller than {min_codes}",
                self.encoded_layer_bytes
            )));
        }
        if !self.state_layer_bytes.is_multiple_of(4) || !self.encoded_layer_bytes.is_multiple_of(4)
        {
            return Err(GpuError::Encode(format!(
                "state codec layer strides ({}, {}) must be 4-byte aligned",
                self.state_layer_bytes, self.encoded_layer_bytes
            )));
        }
        Ok(())
    }

    fn validate_bf16(&self) -> Result<(), GpuError> {
        if self.layers == 0 || self.elements_per_layer == 0 {
            return Err(GpuError::Encode(
                "state codec requires non-zero layers and elements_per_layer".to_owned(),
            ));
        }
        if self.elements_per_layer > u32::MAX as usize {
            return Err(GpuError::Encode(
                "state codec elements_per_layer exceeds u32".to_owned(),
            ));
        }
        let min_state = self
            .elements_per_layer
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| GpuError::Encode("state codec f32 byte count overflow".to_owned()))?;
        let min_bf16 = self
            .elements_per_layer
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| GpuError::Encode("state codec bf16 byte count overflow".to_owned()))?;
        if self.state_layer_bytes < min_state {
            return Err(GpuError::Encode(format!(
                "state_layer_bytes ({}) is smaller than {min_state}",
                self.state_layer_bytes
            )));
        }
        if self.encoded_layer_bytes < min_bf16 {
            return Err(GpuError::Encode(format!(
                "encoded_layer_bytes ({}) is smaller than {min_bf16}",
                self.encoded_layer_bytes
            )));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalStateCodecParams {
    state_layer_bytes: u64,
    codes_layer_bytes: u64,
    scales_offset: u64,
    threads_per_layer: u32,
    padding: u32,
}

fn params_bytes(params: MetalStateCodecParams) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&params.state_layer_bytes.to_le_bytes());
    out[8..16].copy_from_slice(&params.codes_layer_bytes.to_le_bytes());
    out[16..24].copy_from_slice(&params.scales_offset.to_le_bytes());
    out[24..28].copy_from_slice(&params.threads_per_layer.to_le_bytes());
    out[28..32].copy_from_slice(&params.padding.to_le_bytes());
    out
}

fn check_layer_extents(
    buf: &Buffer,
    offset: usize,
    layers: usize,
    layer_stride: usize,
    layer_payload_bytes: usize,
) -> Result<(), GpuError> {
    let span = (layers - 1)
        .checked_mul(layer_stride)
        .and_then(|v| v.checked_add(layer_payload_bytes))
        .ok_or_else(|| GpuError::Encode("state codec buffer extent overflow".to_owned()))?;
    let end = offset
        .checked_add(span)
        .ok_or_else(|| GpuError::Encode("state codec buffer offset + span overflow".to_owned()))?;
    if end > buf.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset,
            len: span,
            available: buf.len(),
        });
    }
    Ok(())
}

/// Quantize `f32` state layers at `src_offset` into block-32 `int8` + `bf16`
/// scales at `dst_offset`.
pub fn encode_state_codec_quantize_i8_b32(
    encoder: &Encoder<'_>,
    shape: StateCodecShape,
    src_f32: &Buffer,
    src_offset: usize,
    dst_codes: &Buffer,
    dst_offset: usize,
) -> Result<(), GpuError> {
    shape.validate_i8_b32()?;
    if !src_offset.is_multiple_of(4) || !dst_offset.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "state codec offsets ({src_offset}, {dst_offset}) must be 4-byte aligned"
        )));
    }
    check_layer_extents(
        src_f32,
        src_offset,
        shape.layers,
        shape.state_layer_bytes,
        shape.elements_per_layer * std::mem::size_of::<f32>(),
    )?;
    check_layer_extents(
        dst_codes,
        dst_offset,
        shape.layers,
        shape.encoded_layer_bytes,
        state_codec_i8_b32_layer_bytes(shape.elements_per_layer),
    )?;
    let threads_per_layer = shape.elements_per_layer / STATE_CODEC_THREAD_VALUES;
    let params = MetalStateCodecParams {
        state_layer_bytes: shape.state_layer_bytes as u64,
        codes_layer_bytes: shape.encoded_layer_bytes as u64,
        scales_offset: state_codec_i8_b32_scales_offset(shape.elements_per_layer) as u64,
        threads_per_layer: threads_per_layer as u32,
        padding: 0,
    };
    encoder.bind_at(0, src_f32, src_offset);
    encoder.bind_at(1, dst_codes, dst_offset);
    encoder.set_bytes(2, &params_bytes(params));
    encoder.dispatch_threadgroups(
        STATE_CODEC_QUANTIZE_I8_B32_KERNEL,
        threads_per_layer.div_ceil(STATE_CODEC_TG_THREADS),
        shape.layers,
        STATE_CODEC_TG_THREADS,
    )
}

/// Dequantize block-32 `int8` + `bf16` scales at `src_offset` into `f32` state
/// layers at `dst_offset`.
pub fn encode_state_codec_dequantize_i8_b32(
    encoder: &Encoder<'_>,
    shape: StateCodecShape,
    src_codes: &Buffer,
    src_offset: usize,
    dst_f32: &Buffer,
    dst_offset: usize,
) -> Result<(), GpuError> {
    shape.validate_i8_b32()?;
    if !src_offset.is_multiple_of(4) || !dst_offset.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "state codec offsets ({src_offset}, {dst_offset}) must be 4-byte aligned"
        )));
    }
    check_layer_extents(
        src_codes,
        src_offset,
        shape.layers,
        shape.encoded_layer_bytes,
        state_codec_i8_b32_layer_bytes(shape.elements_per_layer),
    )?;
    check_layer_extents(
        dst_f32,
        dst_offset,
        shape.layers,
        shape.state_layer_bytes,
        shape.elements_per_layer * std::mem::size_of::<f32>(),
    )?;
    let threads_per_layer = shape.elements_per_layer / STATE_CODEC_THREAD_VALUES;
    let params = MetalStateCodecParams {
        state_layer_bytes: shape.state_layer_bytes as u64,
        codes_layer_bytes: shape.encoded_layer_bytes as u64,
        scales_offset: state_codec_i8_b32_scales_offset(shape.elements_per_layer) as u64,
        threads_per_layer: threads_per_layer as u32,
        padding: 0,
    };
    encoder.bind_at(0, src_codes, src_offset);
    encoder.bind_at(1, dst_f32, dst_offset);
    encoder.set_bytes(2, &params_bytes(params));
    encoder.dispatch_threadgroups(
        STATE_CODEC_DEQUANTIZE_I8_B32_KERNEL,
        threads_per_layer.div_ceil(STATE_CODEC_TG_THREADS),
        shape.layers,
        STATE_CODEC_TG_THREADS,
    )
}

/// Encode `f32` state layers at `src_offset` into RNE `bf16` at `dst_offset`.
pub fn encode_state_codec_f32_to_bf16(
    encoder: &Encoder<'_>,
    shape: StateCodecShape,
    src_f32: &Buffer,
    src_offset: usize,
    dst_bf16: &Buffer,
    dst_offset: usize,
) -> Result<(), GpuError> {
    shape.validate_bf16()?;
    if !src_offset.is_multiple_of(4) || !dst_offset.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "state codec offsets ({src_offset}, {dst_offset}) must be 4-byte aligned"
        )));
    }
    check_layer_extents(
        src_f32,
        src_offset,
        shape.layers,
        shape.state_layer_bytes,
        shape.elements_per_layer * std::mem::size_of::<f32>(),
    )?;
    check_layer_extents(
        dst_bf16,
        dst_offset,
        shape.layers,
        shape.encoded_layer_bytes,
        shape.elements_per_layer * std::mem::size_of::<u16>(),
    )?;
    let threads_per_layer = shape.elements_per_layer.div_ceil(4);
    let params = MetalStateCodecParams {
        state_layer_bytes: shape.state_layer_bytes as u64,
        codes_layer_bytes: shape.encoded_layer_bytes as u64,
        scales_offset: shape.elements_per_layer as u64,
        threads_per_layer: threads_per_layer as u32,
        padding: 0,
    };
    encoder.bind_at(0, src_f32, src_offset);
    encoder.bind_at(1, dst_bf16, dst_offset);
    encoder.set_bytes(2, &params_bytes(params));
    encoder.dispatch_threadgroups(
        STATE_CODEC_ENCODE_BF16_KERNEL,
        threads_per_layer.div_ceil(STATE_CODEC_TG_THREADS),
        shape.layers,
        STATE_CODEC_TG_THREADS,
    )
}

/// Decode RNE `bf16` state layers at `src_offset` back into `f32` at
/// `dst_offset`.
pub fn encode_state_codec_bf16_to_f32(
    encoder: &Encoder<'_>,
    shape: StateCodecShape,
    src_bf16: &Buffer,
    src_offset: usize,
    dst_f32: &Buffer,
    dst_offset: usize,
) -> Result<(), GpuError> {
    shape.validate_bf16()?;
    if !src_offset.is_multiple_of(4) || !dst_offset.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "state codec offsets ({src_offset}, {dst_offset}) must be 4-byte aligned"
        )));
    }
    check_layer_extents(
        src_bf16,
        src_offset,
        shape.layers,
        shape.encoded_layer_bytes,
        shape.elements_per_layer * std::mem::size_of::<u16>(),
    )?;
    check_layer_extents(
        dst_f32,
        dst_offset,
        shape.layers,
        shape.state_layer_bytes,
        shape.elements_per_layer * std::mem::size_of::<f32>(),
    )?;
    let threads_per_layer = shape.elements_per_layer.div_ceil(4);
    let params = MetalStateCodecParams {
        state_layer_bytes: shape.state_layer_bytes as u64,
        codes_layer_bytes: shape.encoded_layer_bytes as u64,
        scales_offset: shape.elements_per_layer as u64,
        threads_per_layer: threads_per_layer as u32,
        padding: 0,
    };
    encoder.bind_at(0, src_bf16, src_offset);
    encoder.bind_at(1, dst_f32, dst_offset);
    encoder.set_bytes(2, &params_bytes(params));
    encoder.dispatch_threadgroups(
        STATE_CODEC_DECODE_BF16_KERNEL,
        threads_per_layer.div_ceil(STATE_CODEC_TG_THREADS),
        shape.layers,
        STATE_CODEC_TG_THREADS,
    )
}
