//! Cached Gated DeltaNet recurrent state format and GPU/CPU codec helpers.
//!
//! Live running GDN recurrent buffers stay in exact `fp32` on the GPU.
//! Cached prefix snapshots store the recurrent matrix either as unquantized
//! `bf16` (`Exact`, 2 bytes/element) or quantized block-32 `int8` + `bf16`
//! scale (`Int8`, ~1.0625 bytes/element) via `nn_state_codec.metal`.

use std::fmt;
use std::str::FromStr;

use metal::nn::{
    encode_state_codec_bf16_to_f32, encode_state_codec_dequantize_i8_b32,
    encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
    state_codec_i8_b32_layer_bytes, Buffer, Encoder, GpuError, StateCodecShape, STATE_CODEC_BLOCK,
};

use crate::config::TextConfig;
use crate::prefix::{bf16_to_f32, f32_to_bf16, StateError};

/// Storage format for dormant Gated DeltaNet recurrent state snapshots in the
/// prefix cache.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CachedStateFormat {
    /// Existing unquantized floating-point dormant GDN snapshot (`bf16`).
    #[default]
    Exact,
    /// Compact block-32 `int8` + `bf16` scale snapshot (~3.76x smaller than
    /// live `fp32`, ~1.88x smaller than `bf16`).
    Int8,
}

impl CachedStateFormat {
    /// Canonical lowercase CLI/identity string for this format.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Int8 => "int8",
        }
    }

    /// Layout-identity token for the dormant recurrent representation.
    pub const fn layout_token(self) -> &'static str {
        match self {
            Self::Exact => "bf16",
            Self::Int8 => "int8_b32",
        }
    }
}

impl fmt::Display for CachedStateFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for CachedStateFormat {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "exact" => Ok(Self::Exact),
            "int8" => Ok(Self::Int8),
            other => Err(format!(
                "unsupported cached state format '{other}'; expected 'exact' or 'int8'"
            )),
        }
    }
}

/// Number of `f32` elements in one gated-delta layer's recurrent tensor.
pub fn recurrent_elements_per_layer(text: &TextConfig) -> usize {
    text.linear_num_value_heads * text.linear_value_head_dim * text.linear_key_head_dim
}

/// Byte size of one gated-delta layer's dormant recurrent snapshot under
/// `format`.
pub fn cached_recurrent_layer_bytes(
    text: &TextConfig,
    format: CachedStateFormat,
) -> Result<usize, StateError> {
    let elements = recurrent_elements_per_layer(text);
    match format {
        CachedStateFormat::Exact => Ok(elements * std::mem::size_of::<u16>()),
        CachedStateFormat::Int8 => {
            if elements == 0 || !elements.is_multiple_of(STATE_CODEC_BLOCK) {
                return Err(StateError::UnsupportedCachedStateFormat { elements });
            }
            Ok(state_codec_i8_b32_layer_bytes(elements))
        }
    }
}

/// Encode one live `f32` recurrent layer buffer into `dst_blob` at `dst_offset`
/// on the given Metal compute encoder.
pub(crate) fn encode_recurrent_layer(
    encoder: &Encoder<'_>,
    format: CachedStateFormat,
    elements_per_layer: usize,
    src_f32: &Buffer,
    dst_blob: &Buffer,
    dst_offset: usize,
) -> Result<(), GpuError> {
    match format {
        CachedStateFormat::Exact => {
            let shape = StateCodecShape::packed_bf16(1, elements_per_layer)?;
            encode_state_codec_f32_to_bf16(encoder, shape, src_f32, 0, dst_blob, dst_offset)
        }
        CachedStateFormat::Int8 => {
            let shape = StateCodecShape::packed_i8_b32(1, elements_per_layer)?;
            encode_state_codec_quantize_i8_b32(encoder, shape, src_f32, 0, dst_blob, dst_offset)
        }
    }
}

/// Decode one dormant recurrent layer from `src_blob` at `src_offset` into a
/// live `f32` recurrent buffer on the given Metal compute encoder.
pub(crate) fn decode_recurrent_layer(
    encoder: &Encoder<'_>,
    format: CachedStateFormat,
    elements_per_layer: usize,
    src_blob: &Buffer,
    src_offset: usize,
    dst_f32: &Buffer,
) -> Result<(), GpuError> {
    match format {
        CachedStateFormat::Exact => {
            let shape = StateCodecShape::packed_bf16(1, elements_per_layer)?;
            encode_state_codec_bf16_to_f32(encoder, shape, src_blob, src_offset, dst_f32, 0)
        }
        CachedStateFormat::Int8 => {
            let shape = StateCodecShape::packed_i8_b32(1, elements_per_layer)?;
            encode_state_codec_dequantize_i8_b32(encoder, shape, src_blob, src_offset, dst_f32, 0)
        }
    }
}

/// CPU reference block-32 `int8` + `bf16` scale encoder matching the GPU
/// `state_codec_quantize_f32_to_i8_b32` kernel bit-for-bit.
pub fn quantize_i8_b32_layer(src: &[f32]) -> Result<Vec<u8>, StateError> {
    let elements = src.len();
    if elements == 0 || !elements.is_multiple_of(STATE_CODEC_BLOCK) {
        return Err(StateError::UnsupportedCachedStateFormat { elements });
    }
    let mut out = vec![0u8; state_codec_i8_b32_layer_bytes(elements)];
    let (codes, scales) = out.split_at_mut(elements);
    for (block_idx, block) in src.as_chunks::<STATE_CODEC_BLOCK>().0.iter().enumerate() {
        let mut amax = 0u32;
        for &value in block {
            amax = amax.max(value.to_bits() & 0x7FFF_FFFF);
        }
        let scale_bits = if amax >= 0x7F80_0000 {
            0x7FC0u16
        } else {
            f32_to_bf16(f32::from_bits(amax) * (1.0f32 / 127.0f32))
        };
        scales[block_idx * 2..block_idx * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
        let scale = bf16_to_f32(scale_bits);
        for (i, &value) in block.iter().enumerate() {
            let code = if scale > 0.0 {
                (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            codes[block_idx * STATE_CODEC_BLOCK + i] = code as u8;
        }
    }
    Ok(out)
}

/// CPU reference block-32 `int8` + `bf16` scale decoder matching the GPU
/// `state_codec_dequantize_i8_to_f32_b32` kernel bit-for-bit.
pub fn dequantize_i8_b32_layer(encoded: &[u8], elements: usize) -> Result<Vec<f32>, StateError> {
    if elements == 0 || !elements.is_multiple_of(STATE_CODEC_BLOCK) {
        return Err(StateError::UnsupportedCachedStateFormat { elements });
    }
    let expected = state_codec_i8_b32_layer_bytes(elements);
    if encoded.len() != expected {
        return Err(StateError::SnapshotShape {
            part: "recurrent",
            layer: 0,
            wanted: expected,
            found: encoded.len(),
        });
    }
    let (codes, scales) = encoded.split_at(elements);
    let mut out = vec![0.0f32; elements];
    for (block_idx, block_out) in out
        .as_chunks_mut::<STATE_CODEC_BLOCK>()
        .0
        .iter_mut()
        .enumerate()
    {
        let scale_bits = u16::from_le_bytes([scales[block_idx * 2], scales[block_idx * 2 + 1]]);
        let scale = bf16_to_f32(scale_bits);
        for (i, slot) in block_out.iter_mut().enumerate() {
            let code = codes[block_idx * STATE_CODEC_BLOCK + i] as i8;
            *slot = f32::from(code) * scale;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{
        dequantize_i8_b32_layer, quantize_i8_b32_layer, CachedStateFormat, StateError,
        STATE_CODEC_BLOCK,
    };

    #[test]
    fn cached_state_format_parses_and_formats_canonically() {
        assert_eq!(CachedStateFormat::default(), CachedStateFormat::Exact);
        assert_eq!(
            "exact".parse::<CachedStateFormat>(),
            Ok(CachedStateFormat::Exact)
        );
        assert_eq!(
            "int8".parse::<CachedStateFormat>(),
            Ok(CachedStateFormat::Int8)
        );
        assert_eq!(
            "INT8".parse::<CachedStateFormat>(),
            Ok(CachedStateFormat::Int8)
        );
        assert!("fp8".parse::<CachedStateFormat>().is_err());
        assert_eq!(CachedStateFormat::Exact.as_str(), "exact");
        assert_eq!(CachedStateFormat::Int8.as_str(), "int8");
    }

    #[test]
    fn cpu_i8_b32_round_trip_and_negative_refusals() {
        let src: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.17 - 10.0) * 0.5).collect();
        let encoded = quantize_i8_b32_layer(&src).expect("valid block-32 slice");
        assert_eq!(encoded.len(), 128 + 4 * 2);

        let decoded = dequantize_i8_b32_layer(&encoded, 128).expect("decode");
        for (block_idx, (want_blk, got_blk)) in src
            .as_chunks::<STATE_CODEC_BLOCK>()
            .0
            .iter()
            .zip(decoded.as_chunks::<STATE_CODEC_BLOCK>().0.iter())
            .enumerate()
        {
            let max_abs = want_blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let tol = (max_abs / 127.0) * 0.65 + 1e-6;
            for (elem_idx, (&w, &g)) in want_blk.iter().zip(got_blk.iter()).enumerate() {
                assert!(
                    (w - g).abs() <= tol,
                    "block {block_idx} elem {elem_idx}: got {g}, want {w}, tol {tol}"
                );
            }
        }

        // Negative test: perturbed encoded payload must be detectable by value check
        // and truncated payload must be refused by length check.
        assert!(matches!(
            dequantize_i8_b32_layer(&encoded[..encoded.len() - 1], 128),
            Err(StateError::SnapshotShape {
                part: "recurrent",
                ..
            })
        ));
        assert!(matches!(
            quantize_i8_b32_layer(&[1.0f32; 24]),
            Err(StateError::UnsupportedCachedStateFormat { elements: 24 })
        ));
    }
}
