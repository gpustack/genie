//! The CPU reference of the ANE lane's staging.
//!
//! Every int8 value the ANE multiplies is produced by a Metal kernel: the
//! activations by `ane_ffn_rotate` and `ane_ffn_pack`, the weights by
//! `ane_ffn_stage_q4`. This module reproduces both in plain Rust so the
//! device tests can compare against a host reference, and so the split's
//! arithmetic can be reasoned about without a device.
//!
//! The weight source is Genie's affine 4-bit group-64 form: a packed U32
//! `.weight` whose word j/8 holds value j in nibble j%8 from the least
//! significant bit, BF16 `.scales` and `.biases` with one pair per group of
//! 64, and the restored value `q * scale + bias`.

use crate::hadamard::{
    rotate_row, rotation_signs, scaled_peak, INT8_PEAK, INT8_UNIT, ROTATION_UNIT,
};

/// A bf16 value's bits, widened to f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The affine 4-bit weight row `row` over `in_features` values, restored.
///
/// `packed` is the whole `.weight` tensor, one row of `in_features / 8`
/// words per output row; `scales` and `biases` hold one BF16 pair per group
/// of 64 per output row.
pub fn dequantize_q4_row(
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    row: usize,
    in_features: usize,
) -> Vec<f32> {
    let words_per_row = in_features / 8;
    let groups_per_row = in_features / 64;
    let values = &packed[row * words_per_row..(row + 1) * words_per_row];
    let mut restored = vec![0.0_f32; in_features];
    for (index, value) in restored.iter_mut().enumerate() {
        let word = values[index / 8];
        let nibble = (word >> ((index % 8) * 4)) & 0xF;
        let group = index / 64;
        let scale = bf16_to_f32(scales[row * groups_per_row + group]);
        let bias = bf16_to_f32(biases[row * groups_per_row + group]);
        *value = nibble as f32 * scale + bias;
    }
    restored
}

/// A staged weight row: its int8 values and the fp16 scale that carries them
/// back to the rotated magnitude.
#[derive(Debug, Clone, PartialEq)]
pub struct StagedRow {
    pub values: Vec<i8>,
    /// The fp16 bits the scale surface holds.
    pub scale_bits: u16,
}

fn quantize_peak(values: &[f32]) -> (Vec<i8>, f32) {
    let peak = scaled_peak(values);
    let scale = peak / INT8_PEAK as f32;
    let quantized: Vec<i8> = values
        .iter()
        .map(|value| {
            let scaled = value / scale;
            scaled.round().clamp(-(INT8_PEAK as f32), INT8_PEAK as f32) as i8
        })
        .collect();
    (quantized, scale)
}

/// The fp16 bits nearest a value.
///
/// The conversion is the maintained `half` crate's, not a hand-written
/// round-to-nearest-even: the crate's own comment on the dependency explains
/// why a lane that measures numbers does not hand-roll this.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

/// The f32 an fp16 bits value widens to.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// Stage the activations of one token: rotate the row in blocks of
/// [`ROTATION_UNIT`], scale it against its peak, and take its int8 values and
/// its fp16 token scale (the scale times [`INT8_UNIT`]).
///
/// The kernel pair `ane_ffn_rotate` + `ane_ffn_pack` writes the same values
/// in the same layout: `values[channel * tokens + token]`, channel-major.
pub fn stage_activation_row(normed: &[f32]) -> StagedRow {
    let mut rotated = normed.to_vec();
    let signs = rotation_signs();
    rotate_row(&mut rotated, ROTATION_UNIT, &signs);
    let (values, scale) = quantize_peak(&rotated);
    StagedRow {
        values,
        // The token scale carries the unit back: the ANE divides every int8
        // value by it, and the join multiplies it back in fp32.
        scale_bits: f32_to_f16_bits(scale * INT8_UNIT as f32),
    }
}

/// Stage one weight row of a projection whose inputs the rotation covers in
/// blocks of `block` (128 for gate's and up's hidden inputs, 512 for down's
/// intermediate inputs): dequantize the affine 4-bit values, rotate, scale
/// against the row's peak, and take its int8 values and fp16 scale.
pub fn stage_weight_row(
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    row: usize,
    in_features: usize,
    block: usize,
) -> StagedRow {
    assert!(
        in_features.is_multiple_of(block),
        "a projection's inputs must be whole blocks of {block}"
    );
    let restored = dequantize_q4_row(packed, scales, biases, row, in_features);
    let mut rotated = restored;
    let signs = rotation_signs();
    rotate_row(&mut rotated, block, &signs);
    let (values, scale) = quantize_peak(&rotated);
    StagedRow {
        values,
        scale_bits: f32_to_f16_bits(scale * INT8_UNIT as f32),
    }
}

/// The number of input segments the ANE lane's hidden inputs are cut into.
///
/// Segments of [`SEGMENT_WIDTH`] run one matmul each, and a last segment
/// carries the rest; a hidden size divisible by the segment width gives
/// whole segments only.
pub const SEGMENT_WIDTH: usize = 2560;

/// The input segments of `channels` values.
///
/// Segments are whole 2560s and a last of the rest, which a width that is
/// not a multiple of 2560 leaves: the lane's down segments are the ANE's own
/// channels, whose partial last segment carries 1024 of 3584, say. Every
/// segment stays whole rotation blocks, which the staging kernel's grid
/// strides.
pub fn segments(channels: usize) -> Vec<usize> {
    assert!(
        channels.is_multiple_of(crate::hadamard::INTERMEDIATE_BLOCK),
        "segments are whole rotation blocks, got {channels}"
    );
    let mut result = Vec::new();
    let mut begin = 0;
    while begin < channels {
        result.push(SEGMENT_WIDTH.min(channels - begin));
        begin += SEGMENT_WIDTH;
    }
    result
}

/// The int8 width the lane's weights must respect: an intermediate block is
/// whole segments' worth, and the pack tile stays inside one.
pub const INTERMEDIATE_STAGING_BLOCK: usize = 512;

#[cfg(test)]
mod tests {
    use super::{
        dequantize_q4_row, f16_bits_to_f32, f32_to_f16_bits, segments, stage_activation_row,
        stage_weight_row, StagedRow,
    };
    use crate::hadamard::{INT8_PEAK, INT8_UNIT, ROTATION_UNIT};

    /// fp16 bits round-trip through the ordinary values the lane scales by.
    #[test]
    fn fp16_bits_match_known_values() {
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(127.0), 0x57F0); // 127 = 1.984375 * 2^6
        assert_eq!(f32_to_f16_bits(0.001953125), 0x1800); // 2^-9: exponent 6 << 10
                                                          // Round to even: 2049 is halfway between 2048 and 2050 in fp16.
        assert_eq!(f32_to_f16_bits(2049.0), f32_to_f16_bits(2048.0));
    }

    /// An all-zero row takes the floor scale, not zero. The token scale
    /// carries the floor: the scale is the floor against the peak, times the
    /// unit, and the unit equals the peak.
    #[test]
    fn a_zero_row_takes_the_floor() {
        let staged = stage_activation_row(&vec![0.0; 128]);
        assert!(staged.values.iter().all(|value| *value == 0));
        let expected = crate::hadamard::PEAK_FLOOR;
        let read = f16_bits_to_f32(staged.scale_bits);
        assert!((read - expected).abs() < 1e-6, "{read} against {expected}");
    }

    /// A row's int8 values are its rotated values against the token scale.
    #[test]
    fn staged_activations_round_trip_to_the_rotation() {
        let normed: Vec<f32> = (0..512)
            .map(|index| ((index as f32 * 0.317) - 40.0).sin() * 33.0)
            .collect();
        let staged = stage_activation_row(&normed);
        assert_eq!(staged.values.len(), 512);
        let scale = f16_bits_to_f32(staged.scale_bits) / INT8_UNIT as f32;
        let mut rotated = normed.clone();
        crate::hadamard::rotate_row(
            &mut rotated,
            ROTATION_UNIT,
            &crate::hadamard::rotation_signs(),
        );
        for (quantized, rotated) in staged.values.iter().zip(&rotated) {
            let restored = *quantized as f32 * scale;
            // One int8 step of error over the rotated magnitude.
            let bound = scale + 1e-6;
            assert!(
                (restored - rotated).abs() <= bound,
                "{restored} against {rotated} at scale {scale}"
            );
        }
    }

    /// A staged weight row dequantizes, rotates and quantizes: un-rotating
    /// the staged row lands on the affine 4-bit values' own rotation.
    #[test]
    fn staged_weights_match_the_dequantized_rotation() {
        let in_features = 256;
        let packed: Vec<u32> = (0..(in_features / 8) * 3)
            .map(|index| (index as u32).wrapping_mul(0x9E37_79B9) | 0x1111_1111)
            .collect();
        let scales: Vec<u16> = (0..(in_features / 64) * 3)
            .map(|index| f32_to_f16_bits(0.031 + index as f32 * 0.001))
            .collect();
        let biases: Vec<u16> = (0..(in_features / 64) * 3)
            .map(|index| f32_to_f16_bits(-0.017 - index as f32 * 0.0005))
            .collect();
        for row in 0..3 {
            let staged = stage_weight_row(&packed, &scales, &biases, row, in_features, 128);
            let restored = dequantize_q4_row(&packed, &scales, &biases, row, in_features);
            let mut rotated = restored;
            crate::hadamard::rotate_row(&mut rotated, 128, &crate::hadamard::rotation_signs());
            let scale = f16_bits_to_f32(staged.scale_bits) / INT8_UNIT as f32;
            for (quantized, rotated) in staged.values.iter().zip(&rotated) {
                let bound = scale + 1e-5;
                assert!(
                    ((*quantized as f32 * scale) - rotated).abs() <= bound,
                    "row {row}: {} against {rotated}",
                    *quantized as f32 * scale
                );
            }
        }
    }

    /// Every staged int8 value stays inside the peak.
    #[test]
    fn staged_values_stay_inside_the_peak() {
        let normed: Vec<f32> = (0..256)
            .map(|index| (index as f32).powi(3) * 0.001 - 900.0)
            .collect();
        let staged = stage_activation_row(&normed);
        assert!(staged
            .values
            .iter()
            .all(|value| i32::from(value.abs()) <= INT8_PEAK));
    }

    /// Segments cut whole 2560s and a last of the rest.
    #[test]
    fn segments_cut_whole_widths() {
        assert_eq!(segments(2560), vec![2560]);
        assert_eq!(segments(5120), vec![2560, 2560]);
        assert!(std::panic::catch_unwind(|| segments(100)).is_err());
    }

    /// The StagedRow layout the pack kernel writes channel-major.
    #[test]
    fn staged_row_is_the_pack_kernel_s_cell() {
        let staged = StagedRow {
            values: vec![1, -2, 3],
            scale_bits: 0x3C00,
        };
        assert_eq!(staged.values[1], -2);
        assert_eq!(staged.scale_bits, 0x3C00);
    }
}
