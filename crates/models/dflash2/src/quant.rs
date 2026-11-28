//! Reading a drafter tensor's stored values back into host floats.
//!
//! Two independent readers live here and neither delegates to the other. The
//! FP8 reader decodes each E4M3 element exactly and **multiplies** it by the
//! float32 scale of the block it falls in. The bfloat16 reader takes a 16-bit
//! pattern as it stands. Neither re-encodes a tensor.
//!
//! # Why the multiply, and why the name is misleading
//!
//! The scale tensor is named `weight_scale_inv`. The value stored under that
//! name is already inverted, so multiplying by it is correct and inverting it
//! again would be wrong — in a way that still produces finite numbers, which is
//! what makes it worth a test. The upstream converter's own dequantizer
//! multiplies by the stored scale, and trims the padding a block grid leaves
//! over a shape that is not a multiple of the block.

use std::fmt;

/// Decode one E4M3 element to `f32`.
///
/// The encoding is E4M3FN: one sign bit, a four-bit exponent biased by seven,
/// and three mantissa bits, with no infinities. Every finite code decodes to a
/// value `f32` holds exactly, so this is an exact widening and not an
/// approximation.
pub fn decode_e4m3(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((byte >> 3) & 0x0f) as i32;
    let mantissa = (byte & 0x07) as f32;

    let magnitude = match (exponent, byte & 0x07) {
        // Zero, in either sign.
        (0, 0) => 0.0,
        // Subnormal: no implicit leading one, and the exponent is 1 - bias.
        (0, _) => (mantissa / 8.0) * exp2(1 - 7),
        // The one reserved code. E4M3FN has no infinities, so this is NaN.
        (15, 7) => return f32::NAN,
        // Everything else is a normal number.
        _ => (1.0 + mantissa / 8.0) * exp2(exponent - 7),
    };
    sign * magnitude
}

/// `2^exponent`, built from the f32 bit pattern rather than by repeated
/// multiplication, so the result is exact for every normal exponent.
///
/// E4M3FN only needs `2^-9` through `2^8`, both well inside the normal range.
fn exp2(exponent: i32) -> f32 {
    if (-126..=127).contains(&exponent) {
        // An f32 normal value is the exponent field shifted into place with a
        // zero mantissa, which is exactly this power of two.
        f32::from_bits(((exponent + 127) as u32) << 23)
    } else if exponent < -126 {
        0.0
    } else {
        f32::INFINITY
    }
}

/// Read one bfloat16 element to `f32`.
///
/// bfloat16 is the top sixteen bits of an `f32`, so this is a shift and no
/// rounding. It is a separate function from [`decode_e4m3`] on purpose: the two
/// representations never share a decode path.
pub fn read_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Read one float32 scale element from its stored little-endian bytes.
pub fn read_f32(bytes: [u8; 4]) -> f32 {
    f32::from_le_bytes(bytes)
}

/// A quantized weight and its block scales, laid out to be read element by
/// element on the host.
///
/// The data is stored as the checkpoint stores it: row-major over `[rows,
/// columns]`, one byte per element, with a scale per block tile.
#[derive(Debug)]
pub struct Fp8Block<'a> {
    data: &'a [u8],
    scales: &'a [f32],
    rows: usize,
    columns: usize,
    block: [usize; 2],
    scale_columns: usize,
}

impl<'a> Fp8Block<'a> {
    /// Bind a weight to its scales.
    ///
    /// `scale_columns` is the scale grid's second dimension, which is the number
    /// of block tiles along a row. A weight whose trailing edge is not a whole
    /// number of blocks still has a full trailing tile; the extra lanes are
    /// simply never addressed.
    pub fn new(
        data: &'a [u8],
        scales: &'a [f32],
        rows: usize,
        columns: usize,
        block: [usize; 2],
        scale_columns: usize,
    ) -> Result<Self, QuantError> {
        // A zero block edge would reach `div_ceil` as a division by zero, and a
        // panic on untrusted input is not an answer. Both axes are refused here,
        // each naming its own field, before anything divides.
        for (edge, field) in block.iter().zip([
            "quantization_config.weight_block_size[0]",
            "quantization_config.weight_block_size[1]",
        ]) {
            if *edge == 0 {
                return Err(QuantError::ZeroBlockEdge { field });
            }
        }
        let wanted = rows.checked_mul(columns).ok_or(QuantError::ShapeOverflow)?;
        if data.len() != wanted {
            return Err(QuantError::LengthMismatch {
                name: "quantized weight",
                declared: data.len(),
                expected: wanted,
            });
        }
        let rows_of_blocks = rows.div_ceil(block[0]);
        let wanted_scales = rows_of_blocks
            .checked_mul(scale_columns)
            .ok_or(QuantError::ShapeOverflow)?;
        if scales.len() != wanted_scales {
            return Err(QuantError::LengthMismatch {
                name: "block scales",
                declared: scales.len(),
                expected: wanted_scales,
            });
        }
        Ok(Self {
            data,
            scales,
            rows,
            columns,
            block,
            scale_columns,
        })
    }

    /// The value at `[row, column]`, decoded and scaled.
    ///
    /// The scale is the one belonging to the block tile this element falls in,
    /// and it is **multiplied**. A partial trailing tile addresses the same scale
    /// as its neighbours, which is correct: the grid is `ceil`, so one tile
    /// covers the short edge.
    pub fn value(&self, row: usize, column: usize) -> Option<f32> {
        if row >= self.rows || column >= self.columns {
            return None;
        }
        let index = row.checked_mul(self.columns)?.checked_add(column)?;
        let raw = *self.data.get(index)?;
        let block_row = row / self.block[0];
        let block_column = column / self.block[1];
        let scale_index = block_row
            .checked_mul(self.scale_columns)?
            .checked_add(block_column)?;
        let scale = *self.scales.get(scale_index)?;
        Some(decode_e4m3(raw) * scale)
    }

    /// One row of the weight, decoded and scaled.
    pub fn row(&self, row: usize) -> Option<Vec<f32>> {
        if row >= self.rows {
            return None;
        }
        (0..self.columns)
            .map(|column| self.value(row, column))
            .collect()
    }

    /// Every element, decoded and scaled, in storage order.
    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        for row in 0..self.rows {
            for column in 0..self.columns {
                out.push(self.value(row, column).expect("in-range index"));
            }
        }
        out
    }
}

/// Read a bfloat16 tensor's values in storage order.
pub fn bf16_to_vec(bytes: &[u8]) -> Result<Vec<f32>, QuantError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(QuantError::OddLength {
            declared: bytes.len(),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (pairs, _) = bytes.as_chunks::<2>();
    for pair in pairs {
        out.push(read_bf16(u16::from_le_bytes(*pair)));
    }
    Ok(out)
}

/// Affine 4-bit group size used for selective online drafter quantization.
pub const Q4_GROUP_SIZE: usize = 64;

/// Whether a 2-D BF16 drafter projection should be quantized online to affine
/// 4-bit (`group_size = 64`).
///
/// Mirrors the sensitive-layer protection used by `mlx-dspark` and DFlash2:
/// dynamic convolution kernel projections (`*_conv`), candidate selector
/// projections/codebooks (`candidate_selector`), and norms stay in `BF16`,
/// while backbone `mlp`, `self_attn`, and `fc` linear layers quantize to Q4G64.
pub fn should_quantize_bf16_tensor(name: &str, out_features: usize, in_features: usize) -> bool {
    out_features > 0
        && in_features >= 256
        && in_features.is_multiple_of(Q4_GROUP_SIZE)
        && !name.contains("_conv")
        && !name.contains("candidate_selector")
        && !name.contains("selected_prefix_bridge")
        && !name.ends_with("norm.weight")
}

/// Device bytes (`packed + scales + biases`) for an affine Q4G64 tensor.
pub fn q4g64_bytes(out_features: usize, in_features: usize) -> usize {
    let packed = out_features * (in_features / 8) * 4;
    let scales = out_features * (in_features / Q4_GROUP_SIZE) * 2;
    packed + 2 * scales
}

/// Round an `f32` to IEEE bfloat16 using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) | u32::from((bits & 0x007F_FFFF) != 0)) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

/// Quantized `(packed, scales, biases)` byte buffers for an affine Q4G64 matrix.
pub type Q4G64Bytes = (Vec<u8>, Vec<u8>, Vec<u8>);

/// Quantize a row-major `[out_features, in_features]` BF16 weight matrix to
/// MLX/Genie affine 4-bit (`group_size = 64`), returning `(packed, scales, biases)`
/// byte vectors matching Genie's Metal Q4G64 kernels (`w = q * scale + bias`).
pub fn quantize_bf16_to_q4g64(
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Q4G64Bytes, QuantError> {
    let expected = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or(QuantError::ShapeOverflow)?;
    if bf16_bytes.len() != expected {
        return Err(QuantError::LengthMismatch {
            name: "bf16 weight",
            declared: bf16_bytes.len(),
            expected,
        });
    }
    if !in_features.is_multiple_of(Q4_GROUP_SIZE) {
        return Err(QuantError::ZeroBlockEdge {
            field: "in_features (must be a multiple of 64)",
        });
    }

    let groups_per_row = in_features / Q4_GROUP_SIZE;
    let words_per_row = in_features / 8;
    let packed_row_bytes = words_per_row * 4;
    let aux_row_bytes = groups_per_row * 2;
    let src_row_bytes = in_features * 2;

    let mut packed = vec![0u8; out_features * packed_row_bytes];
    let mut scales = vec![0u8; out_features * aux_row_bytes];
    let mut biases = vec![0u8; out_features * aux_row_bytes];

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .min(16)
        .min(out_features.max(1));
    let rows_per_chunk = out_features.div_ceil(workers);

    std::thread::scope(|scope| {
        let mut packed_chunks = packed.chunks_mut(rows_per_chunk * packed_row_bytes);
        let mut scale_chunks = scales.chunks_mut(rows_per_chunk * aux_row_bytes);
        let mut bias_chunks = biases.chunks_mut(rows_per_chunk * aux_row_bytes);
        let mut src_chunks = bf16_bytes.chunks(rows_per_chunk * src_row_bytes);

        while let (Some(p_out), Some(s_out), Some(b_out), Some(src)) = (
            packed_chunks.next(),
            scale_chunks.next(),
            bias_chunks.next(),
            src_chunks.next(),
        ) {
            scope.spawn(move || {
                let chunk_rows = src.len() / src_row_bytes;
                let mut vals = [0.0f32; Q4_GROUP_SIZE];
                for r in 0..chunk_rows {
                    let row_src = &src[r * src_row_bytes..(r + 1) * src_row_bytes];
                    let row_p = &mut p_out[r * packed_row_bytes..(r + 1) * packed_row_bytes];
                    let row_s = &mut s_out[r * aux_row_bytes..(r + 1) * aux_row_bytes];
                    let row_b = &mut b_out[r * aux_row_bytes..(r + 1) * aux_row_bytes];

                    for g in 0..groups_per_row {
                        let g_src = &row_src[g * Q4_GROUP_SIZE * 2..(g + 1) * Q4_GROUP_SIZE * 2];
                        let mut min_v = f32::INFINITY;
                        let mut max_v = f32::NEG_INFINITY;
                        for (i, pair) in g_src.as_chunks::<2>().0.iter().enumerate() {
                            let v = read_bf16(u16::from_le_bytes(*pair));
                            vals[i] = v;
                            if v < min_v {
                                min_v = v;
                            }
                            if v > max_v {
                                max_v = v;
                            }
                        }
                        let raw_scale = (max_v - min_v) / 15.0;
                        let s_bf16 = f32_to_bf16_rne(raw_scale);
                        let b_bf16 = f32_to_bf16_rne(min_v);
                        row_s[g * 2..g * 2 + 2].copy_from_slice(&s_bf16.to_le_bytes());
                        row_b[g * 2..g * 2 + 2].copy_from_slice(&b_bf16.to_le_bytes());

                        let scale_q = read_bf16(s_bf16);
                        let bias_q = read_bf16(b_bf16);
                        let inv_scale = if scale_q > 0.0 { 1.0 / scale_q } else { 0.0 };

                        for w_idx in 0..8 {
                            let mut word = 0u32;
                            for lane in 0..8 {
                                let v = vals[w_idx * 8 + lane];
                                let q = ((v - bias_q) * inv_scale).round().clamp(0.0, 15.0) as u32;
                                word |= q << (lane * 4);
                            }
                            let p_off = (g * 8 + w_idx) * 4;
                            row_p[p_off..p_off + 4].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
            });
        }
    });

    Ok((packed, scales, biases))
}

/// Why a stored tensor could not be read.
#[derive(Debug, PartialEq, Eq)]
pub enum QuantError {
    LengthMismatch {
        name: &'static str,
        declared: usize,
        expected: usize,
    },
    /// A quantization block edge was zero, which would divide by zero.
    ///
    /// The field names the configuration entry that carries the edge, so the
    /// caller knows which number to edit rather than which value to chase.
    ZeroBlockEdge {
        field: &'static str,
    },
    ShapeOverflow,
    OddLength {
        declared: usize,
    },
}

impl fmt::Display for QuantError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                name,
                declared,
                expected,
            } => write!(
                formatter,
                "{name} holds {declared} bytes but its shape needs {expected}"
            ),
            Self::ZeroBlockEdge { field } => write!(
                formatter,
                "{field} is zero, and tiling by it would divide by zero"
            ),
            Self::ShapeOverflow => write!(formatter, "shape arithmetic overflows"),
            Self::OddLength { declared } => {
                write!(
                    formatter,
                    "{declared} bytes is not a whole number of bfloat16 values"
                )
            }
        }
    }
}

impl std::error::Error for QuantError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_layer_predicate_preserves_conv_selector_and_norms() {
        // Backbone linears quantize to Q4G64.
        assert!(should_quantize_bf16_tensor(
            "layers.0.mlp.gate_proj.weight",
            17408,
            5120
        ));
        assert!(should_quantize_bf16_tensor(
            "layers.0.self_attn.q_proj.weight",
            4096,
            5120
        ));
        assert!(should_quantize_bf16_tensor("fc.weight", 5120, 25600));

        // Sensitive modules stay BF16.
        assert!(!should_quantize_bf16_tensor(
            "layers.0.attention_conv.kernel_projection.weight",
            1280,
            5120
        ));
        assert!(!should_quantize_bf16_tensor(
            "layers.0.mlp_conv.kernel_projection.weight",
            1280,
            5120
        ));
        assert!(!should_quantize_bf16_tensor(
            "candidate_selector.hidden_projection.weight",
            256,
            5120
        ));
        assert!(!should_quantize_bf16_tensor("norm.weight", 1, 5120));
        // Narrow inputs (< 256 or non-multiple of 64) stay BF16.
        assert!(!should_quantize_bf16_tensor(
            "layers.0.mlp.gate_proj.weight",
            64,
            128
        ));
    }

    #[test]
    fn quantize_bf16_to_q4g64_round_trips_within_quantization_step() {
        let rows = 4usize;
        let cols = 128usize;
        let mut src_f32 = Vec::with_capacity(rows * cols);
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                // Exact multiples of 0.25 in [-1.5, 2.25] (16 exact affine levels).
                let level = ((r * 7 + c * 3) % 16) as f32;
                let v = -1.5 + level * 0.25;
                let bits = f32_to_bf16_rne(v);
                src_f32.push(read_bf16(bits));
                bf16_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let (packed, scales, biases) =
            quantize_bf16_to_q4g64(&bf16_bytes, rows, cols).expect("quantize");
        assert_eq!(
            packed.len() + scales.len() + biases.len(),
            q4g64_bytes(rows, cols)
        );

        let groups_per_row = cols / Q4_GROUP_SIZE;
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for g in 0..groups_per_row {
                let sb_off = (r * groups_per_row + g) * 2;
                let s = read_bf16(u16::from_le_bytes([scales[sb_off], scales[sb_off + 1]]));
                let b = read_bf16(u16::from_le_bytes([biases[sb_off], biases[sb_off + 1]]));
                for w_idx in 0..8 {
                    let p_off = ((r * (cols / 8)) + g * 8 + w_idx) * 4;
                    let word = u32::from_le_bytes([
                        packed[p_off],
                        packed[p_off + 1],
                        packed[p_off + 2],
                        packed[p_off + 3],
                    ]);
                    for lane in 0..8 {
                        let q = ((word >> (lane * 4)) & 0xF) as f32;
                        let deq = q * s + b;
                        let orig = src_f32[r * cols + g * Q4_GROUP_SIZE + w_idx * 8 + lane];
                        max_err = max_err.max((deq - orig).abs());
                    }
                }
            }
        }
        assert!(
            max_err < 1e-4,
            "exact 16-level grid should round-trip nearly losslessly, got max_err={max_err}"
        );
    }
}
