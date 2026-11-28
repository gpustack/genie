//! The block-diagonal Hadamard rotation the ANE prefill lane shares.
//!
//! The rotation is `v -> diag(sign) H v / sqrt(n)` over blocks of
//! [`ROTATION_UNIT`] values: orthogonal, it keeps the dot products of rows it
//! rotates alike, and it spreads their outliers before the per-token and
//! per-row int8 scales. The ANE program applies it to a layer's intermediate
//! rows through a grouped convolution whose weight is [`rotation_blob`]; the
//! GPU kernels (`ane_ffn_rotate`, `ane_ffn_stage_q4`) apply the same rotation
//! to activations and weights through butterflies over the same signs.
//!
//! The signs are fixed, not random at runtime: every stage of the split — the
//! Metal kernels, the MIL program's constant blob and the CPU reference in
//! [`crate::stage_ref`] — must read the same array, and a deterministic
//! sequence is what makes the three reproducible byte for byte.

/// The values one rotation block holds, and the weight kernel's per-simdgroup
/// unit.
pub const ROTATION_UNIT: usize = 128;

/// The values the intermediate rotation rotates at once: four units, which is
/// the grouped convolution's per-group width.
pub const INTERMEDIATE_BLOCK: usize = 512;

/// How many signs the shared array carries: one intermediate block's worth.
pub const SIGN_COUNT: usize = INTERMEDIATE_BLOCK;

/// The seed of the shared sign array.
///
/// A fixed seed keeps every stage's signs identical across processes and
/// builds; the value itself carries no meaning.
const SIGN_SEED: u64 = 20260930;

/// The int8 magnitude the ANE lane's values are quantized against.
pub const INT8_PEAK: i32 = 127;

/// The divisor the ANE lane's int8 values are dequantized by.
///
/// Equal to [`INT8_PEAK`], so a scale and its dequantization cancel exactly.
pub const INT8_UNIT: i32 = INT8_PEAK;

/// The least magnitude a per-token or per-row scale is taken against.
///
/// An all-zero row takes this floor rather than dividing by zero, and the
/// floor keeps every scale inside fp16's ordinary range. It is 2^-9, the
/// same floor the ANE program's own intermediate rows take.
pub const PEAK_FLOOR: f32 = 0.001953125;

/// One step of a xorshift64* generator, so the signs do not depend on a
/// platform random source.
fn next_random(state: &mut u64) -> u64 {
    let mut value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    value.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// The sign of every rotated value, as the kernels, the MIL blob and the CPU
/// reference all read them.
pub fn rotation_signs() -> [f32; SIGN_COUNT] {
    let mut state = SIGN_SEED;
    let mut signs = [0.0_f32; SIGN_COUNT];
    for sign in signs.iter_mut() {
        *sign = if next_random(&mut state) & 1 == 1 {
            -1.0
        } else {
            1.0
        };
    }
    signs
}

/// The sign of the Walsh-Hadamard entry at `(output, input)` of one block.
fn hadamard_entry(output: usize, input: usize) -> f32 {
    if ((output & input).count_ones() & 1) == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Rotate one block of `values` in place: `diag(sign) H values / sqrt(n)`.
///
/// This is the CPU reference every device kernel is checked against. The
/// order of the sum, `values[output] = sign * sum(input) * norm`, is the
/// reference's own; the tolerance of a device comparison names the fp16
/// rounding on both sides.
pub fn rotate_block(values: &mut [f32], block: usize, signs: &[f32]) {
    assert!(
        block == ROTATION_UNIT || block == INTERMEDIATE_BLOCK,
        "a rotation block is 128 or 512 values, got {block}"
    );
    assert!(values.len() >= block, "a block must fit the values");
    let norm = 1.0 / (block as f32).sqrt();
    let mut rotated = vec![0.0_f32; block];
    for (output, slot) in rotated.iter_mut().enumerate() {
        let mut total = 0.0_f32;
        for (input, value) in values.iter().enumerate() {
            total += hadamard_entry(output, input) * value;
        }
        *slot = signs[output] * total * norm;
    }
    values[..block].copy_from_slice(&rotated);
}

/// Rotate every block of a row: blocks of 128 for the hidden inputs and the
/// weight rows over them, blocks of 512 for a layer's intermediate rows.
pub fn rotate_row(values: &mut [f32], block: usize, signs: &[f32]) {
    assert!(
        values.len().is_multiple_of(block),
        "a row of {} values must be whole blocks of {block}",
        values.len()
    );
    for chunk in values.chunks_mut(block) {
        rotate_block(chunk, block, signs);
    }
}

/// The peak of a row against [`PEAK_FLOOR`].
pub fn scaled_peak(values: &[f32]) -> f32 {
    let peak = values
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    peak.max(PEAK_FLOOR)
}

/// The fp16 values of the ANE program's rotation constant: one row per
/// intermediate channel, `channels * INTERMEDIATE_BLOCK` in all.
///
/// The blob the MIL program reads holds these values after
/// [`crate::mil::constant_blob`] wraps them.
pub fn rotation_values(channels: usize, signs: &[f32]) -> Vec<f32> {
    assert!(
        channels.is_multiple_of(INTERMEDIATE_BLOCK),
        "the ANE's channels must be whole intermediate blocks, got {channels}"
    );
    let norm = 1.0 / (INTERMEDIATE_BLOCK as f32).sqrt();
    let mut values = vec![0.0_f32; channels * INTERMEDIATE_BLOCK];
    for channel in 0..channels {
        let output = channel % INTERMEDIATE_BLOCK;
        for input in 0..INTERMEDIATE_BLOCK {
            values[channel * INTERMEDIATE_BLOCK + input] =
                signs[output] * hadamard_entry(output, input) * norm;
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::{
        rotate_block, rotate_row, rotation_signs, rotation_values, INT8_PEAK, ROTATION_UNIT,
        SIGN_COUNT, SIGN_SEED,
    };

    /// The signs are deterministic: the same seed, the same array, so a
    /// rebuilt program matches the one a previous build compiled.
    #[test]
    fn signs_are_deterministic() {
        assert_eq!(rotation_signs(), rotation_signs());
        let first = rotation_signs()[0];
        let mut state = SIGN_SEED;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let second = if state.wrapping_mul(0x2545_F491_4F6C_DD1D) & 1 == 1 {
            -1.0
        } else {
            1.0
        };
        assert_eq!(first, second, "the first sign follows the generator");
    }

    /// The rotation is orthogonal: rotated values keep their Euclidean norm.
    #[test]
    fn rotation_preserves_the_norm() {
        let signs = rotation_signs();
        for block in [ROTATION_UNIT, super::INTERMEDIATE_BLOCK] {
            let values: Vec<f32> = (0..block)
                .map(|index| ((index as f32) * 0.37 - 13.0).sin() * 24.0)
                .collect();
            let before: f32 = values.iter().map(|value| value * value).sum();
            let mut rotated = values.clone();
            rotate_block(&mut rotated, block, &signs);
            let after: f32 = rotated.iter().map(|value| value * value).sum();
            let scale = (after / before).sqrt();
            assert!(
                (scale - 1.0).abs() < 1e-5,
                "block {block}: norm ratio {scale}"
            );
        }
    }

    /// A unit input rotates to the signs' own row of the matrix, at the
    /// norm's magnitude: the one value a host check can pin exactly.
    #[test]
    fn a_unit_input_rotates_to_the_signs_row() {
        let signs = rotation_signs();
        let mut values = vec![0.0_f32; ROTATION_UNIT];
        values[0] = 1.0;
        rotate_block(&mut values, ROTATION_UNIT, &signs);
        let norm = 1.0 / (ROTATION_UNIT as f32).sqrt();
        for (output, rotated) in values.iter().enumerate() {
            let expected = signs[output] * norm;
            assert!(
                (rotated - expected).abs() < 1e-6,
                "output {output}: {rotated} against {expected}"
            );
        }
    }

    /// The rotation is its own transpose in the value-orthogonality sense the
    /// split relies on: rotating two vectors preserves their dot product.
    #[test]
    fn rotation_preserves_dot_products() {
        let signs = rotation_signs();
        let a: Vec<f32> = (0..ROTATION_UNIT)
            .map(|i| (i as f32 * 0.21).sin())
            .collect();
        let b: Vec<f32> = (0..ROTATION_UNIT)
            .map(|i| (i as f32 * 0.53 + 1.0).cos())
            .collect();
        let mut ra = a.clone();
        let mut rb = b.clone();
        rotate_block(&mut ra, ROTATION_UNIT, &signs);
        rotate_block(&mut rb, ROTATION_UNIT, &signs);
        let plain: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let rotated: f32 = ra.iter().zip(&rb).map(|(x, y)| x * y).sum();
        assert!((plain - rotated).abs() / plain.abs().max(1.0) < 1e-4);
    }

    /// A row is rotated block by block: values outside a block stay put.
    #[test]
    fn rotate_row_rotates_whole_blocks_only() {
        let signs = rotation_signs();
        let mut values = vec![0.0_f32; ROTATION_UNIT * 2];
        values[0] = 6.0;
        values[ROTATION_UNIT] = -4.0;
        rotate_row(&mut values, ROTATION_UNIT, &signs);
        let mut first = vec![6.0];
        first.resize(ROTATION_UNIT, 0.0);
        rotate_block(&mut first, ROTATION_UNIT, &signs);
        assert_eq!(values[..ROTATION_UNIT], first);
        assert!(
            values[ROTATION_UNIT] != -4.0,
            "the second block was rotated too"
        );
    }

    /// The rotation constant is one row per channel, and each row is the
    /// block rotation's own matrix row.
    #[test]
    fn rotation_values_match_the_block_matrix() {
        let signs = rotation_signs();
        let channels = 2 * super::INTERMEDIATE_BLOCK;
        let values = rotation_values(channels, &signs);
        assert_eq!(values.len(), channels * super::INTERMEDIATE_BLOCK);
        // Row 512 of the blob is row 0 of the matrix: the same block's rows
        // repeat across channels.
        for input in 0..super::INTERMEDIATE_BLOCK {
            assert_eq!(
                values[512 * super::INTERMEDIATE_BLOCK + input],
                values[input],
                "channel 512 repeats block 0's row"
            );
        }
        // The signs sit in the rows: flipping a sign flips one output.
        let mut flipped = signs;
        flipped[3] = -flipped[3];
        let one = rotation_values(super::INTERMEDIATE_BLOCK, &signs);
        let other = rotation_values(super::INTERMEDIATE_BLOCK, &flipped);
        for input in 0..super::INTERMEDIATE_BLOCK {
            let (a, b) = (
                one[3 * super::INTERMEDIATE_BLOCK + input],
                other[3 * super::INTERMEDIATE_BLOCK + input],
            );
            assert!((a + b).abs() < 1e-6, "output 3 flipped sign");
        }
        assert_eq!(INT8_PEAK, 127, "the quantization peak is the int8 bound");
        assert_eq!(SIGN_COUNT, super::INTERMEDIATE_BLOCK);
    }
}
