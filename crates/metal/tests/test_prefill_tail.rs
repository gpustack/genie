//! Tail-prefill regression tests for block affine 4-bit matmul kernels across
//! aligned and non-64-aligned row counts, including multi-tile row counts
//! (`rows > 64` and `rows > 128`).
//!
//! Covers both `q4_matmul_tensor` (Apple10 / Metal 4) and `q4_matmul_mma_half`
//! (Apple8 / Metal 4, runnable on any Metal device) against the FP32 reference.

use metal::nn::{Device, GpuError, HalfMmaMatmulShape, TensorMatmulShape};

const KERNELS: &[&str] = &[
    "q4_matmul",
    "q4_matmul_tensor",
    "q4_matmul_tensor_m64",
    "q4_matmul_tensor_m32",
    "f32_to_f16",
    "q4_matmul_mma_half",
    "q4_matmul_narrow",
];

/// Scale-free tolerance matching `test_affine4_tensor.rs` and `test_affine4_half.rs`.
///
/// Half-precision operands round each product to 11 bits of mantissa, so the
/// worst absolute error over a projection scales with the projection's largest
/// magnitude (`worst_abs / largest <= 8e-4`).
const TOLERANCE: f32 = 8.0e-4;

/// Row counts spanning single-row, partial first tile, tile boundaries,
/// multi-tile non-64-aligned tails (including 295, 403, 437 from 27B repros),
/// and a full 512-row prefill block.
const ROW_COUNTS: &[usize] = &[
    1, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 295, 403, 437, 512,
];

fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 33) as f32 / 2_147_483_648.0) - 0.5) * 2.0
        })
        .collect()
}

fn weight(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let mut state = 0x5EED_1234_9ABC_DEF0u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };
    let mut packed = Vec::with_capacity(out_features * (in_features / 8));
    for _ in 0..out_features * (in_features / 8) {
        packed.push((next() >> 32) as u32);
    }
    let mut scales = Vec::with_capacity(out_features * (in_features / 64));
    let mut biases = Vec::with_capacity(out_features * (in_features / 64));
    for _ in 0..out_features * (in_features / 64) {
        scales.push(bf16(0.75 + (next() % 512) as f32 / 1024.0));
        biases.push(bf16(-0.25 + (next() % 512) as f32 / 1024.0));
    }
    (packed, scales, biases)
}

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn reference_fold(
    x: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_features];
    for row in 0..rows {
        for col in 0..out_features {
            let mut total = 0.0f32;
            for group in 0..in_features / 64 {
                let scale = f32::from_bits((scales[col * (in_features / 64) + group] as u32) << 16);
                let bias = f32::from_bits((biases[col * (in_features / 64) + group] as u32) << 16);
                for item in 0..64 {
                    let j = group * 64 + item;
                    let word = packed[col * (in_features / 8) + group * 8 + item / 8];
                    let nibble = ((word >> ((item % 8) * 4)) & 0xF) as f32;
                    total += x[row * in_features + j] * (nibble * scale + bias);
                }
            }
            out[row * out_features + col] = total;
        }
    }
    out
}

fn deviation(reference: &[f32], actual: &[f32]) -> (f32, f32, f32, usize) {
    let mut worst_relative = 0.0f32;
    let mut worst_absolute = 0.0f32;
    let mut worst_idx = 0usize;
    let mut largest = 0.0f32;
    for expected in reference {
        largest = largest.max(expected.abs());
    }
    for (idx, (expected, got)) in reference.iter().zip(actual.iter()).enumerate() {
        let abs_err = (got - expected).abs();
        if abs_err > worst_absolute || !got.is_finite() {
            worst_absolute = abs_err;
            worst_idx = idx;
        }
        if expected.abs() > largest * 1.0e-3 {
            worst_relative = worst_relative.max(abs_err / expected.abs());
        }
    }
    let scaled = if largest > 0.0 {
        worst_absolute / largest
    } else {
        0.0
    };
    (worst_relative, worst_absolute, scaled, worst_idx)
}

#[test]
fn q4_matmul_tensor_matches_reference_across_aligned_and_tail_rows() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if !device.supports_tensor_matmul() {
        eprintln!("skipping tensor tail-prefill test on device without tensor matmul");
        return Ok(());
    }

    let guard_val = f32::from_bits(0x4cf1_2345);

    for &(out_features, in_features) in &[(64, 128), (128, 256), (48, 128), (96, 128)] {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;

        for &rows in ROW_COUNTS {
            let x = values(rows * in_features, 100 + rows as u64 + out_features as u64);
            let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;

            let reference = reference_fold(
                &x,
                &packed,
                &scales,
                &biases,
                rows,
                out_features,
                in_features,
            );

            // Add 2 guard rows after output to catch out-of-bounds stores on short tiles.
            let guarded = vec![guard_val; (rows + 2) * out_features];
            let out_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded))?;
            let padded_rows = rows.div_ceil(metal::nn::Q4_TENSOR_ROWS_PER_GROUP)
                * metal::nn::Q4_TENSOR_ROWS_PER_GROUP;
            let half_buf = device.buffer(padded_rows * in_features * 2)?;

            let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_tensor(
                &encoder,
                shape,
                &x_buf,
                &half_buf,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_buf,
            )?;
            encoder.finish()?;

            let full_out = out_buf.read_f32()?;
            let actual = &full_out[..rows * out_features];
            let tail_guards = &full_out[rows * out_features..];
            assert!(
                tail_guards
                    .iter()
                    .all(|&v| v.to_bits() == guard_val.to_bits()),
                "q4_matmul_tensor overwrote guard rows at {rows}x{out_features}x{in_features}"
            );

            let (_relative, absolute, scaled, worst_idx) = deviation(&reference, actual);
            let worst_row = worst_idx / out_features;
            let worst_col = worst_idx % out_features;
            assert!(
                scaled <= TOLERANCE && absolute.is_finite(),
                "q4_matmul_tensor at {rows}x{out_features}x{in_features} diverged: \
                 scaled={scaled} (limit {TOLERANCE}), abs={absolute} at row={worst_row}, col={worst_col} \
                 (expected={}, got={})",
                reference[worst_idx],
                actual[worst_idx]
            );
        }
    }
    Ok(())
}

#[test]
fn q4_matmul_mma_half_matches_reference_across_aligned_and_tail_rows() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let guard_val = f32::from_bits(0x4cf1_2345);

    for &(out_features, in_features) in &[(64, 128), (128, 256), (48, 128), (96, 128)] {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;

        for &rows in ROW_COUNTS {
            let x = values(rows * in_features, 200 + rows as u64 + out_features as u64);
            let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;

            let reference = reference_fold(
                &x,
                &packed,
                &scales,
                &biases,
                rows,
                out_features,
                in_features,
            );

            let guarded = vec![guard_val; (rows + 2) * out_features];
            let out_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded))?;
            let out_view = out_buf.f32_rows(0, rows, out_features)?;

            let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_mma_half(
                &encoder,
                shape,
                &x_buf,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_view,
            )?;
            encoder.finish()?;

            let full_out = out_buf.read_f32()?;
            let actual = &full_out[..rows * out_features];
            let tail_guards = &full_out[rows * out_features..];
            assert!(
                tail_guards
                    .iter()
                    .all(|&v| v.to_bits() == guard_val.to_bits()),
                "q4_matmul_mma_half overwrote guard rows at {rows}x{out_features}x{in_features}"
            );

            let (_relative, absolute, scaled, worst_idx) = deviation(&reference, actual);
            let worst_row = worst_idx / out_features;
            let worst_col = worst_idx % out_features;
            assert!(
                scaled <= TOLERANCE && absolute.is_finite(),
                "q4_matmul_mma_half at {rows}x{out_features}x{in_features} diverged: \
                 scaled={scaled} (limit {TOLERANCE}), abs={absolute} at row={worst_row}, col={worst_col} \
                 (expected={}, got={})",
                reference[worst_idx],
                actual[worst_idx]
            );
        }
    }
    Ok(())
}

/// Directly dispatch the `q4_matmul_mma_half` kernel (bypassing the wrapper's
/// narrow/scalar fallback) for partial-output-tile shapes to exercise the
/// `!full_n` staging path in `nn_linear_half.metal`.
#[test]
fn q4_matmul_mma_half_direct_partial_output_tile_matches_reference() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let guard_val = f32::from_bits(0x4cf1_2345);

    for &(rows, out_features, in_features) in
        &[(17, 48, 128), (65, 48, 128), (129, 96, 128), (295, 65, 128)]
    {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let x = values(rows * in_features, 300 + rows as u64);
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;

        let reference = reference_fold(
            &x,
            &packed,
            &scales,
            &biases,
            rows,
            out_features,
            in_features,
        );

        let guarded = vec![guard_val; (rows + 2) * out_features];
        let out_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded))?;

        let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
        let (groups_x, groups_y) = shape.dispatch_groups();
        let encoder = device.encode()?;
        encoder.bind(0, &x_buf);
        encoder.bind(1, &packed_buf);
        encoder.bind(2, &scale_buf);
        encoder.bind(3, &bias_buf);
        encoder.bind(4, &out_buf);
        encoder.set_u32x4(5, shape.config());
        encoder.dispatch_threadgroups(
            metal::nn::Q4_HALF_MMA_KERNEL,
            groups_x,
            groups_y,
            metal::nn::Q4_HALF_MMA_LANES,
        )?;
        encoder.finish()?;

        let full_out = out_buf.read_f32()?;
        let actual = &full_out[..rows * out_features];
        let tail_guards = &full_out[rows * out_features..];
        assert!(
            tail_guards
                .iter()
                .all(|&v| v.to_bits() == guard_val.to_bits()),
            "direct q4_matmul_mma_half overwrote guard rows at {rows}x{out_features}x{in_features}"
        );
        let (_relative, absolute, scaled, worst_idx) = deviation(&reference, actual);
        assert!(
            scaled <= TOLERANCE && absolute.is_finite(),
            "direct q4_matmul_mma_half at {rows}x{out_features}x{in_features} diverged: \
             scaled={scaled}, abs={absolute}, expected={}, got={}",
            reference[worst_idx],
            actual[worst_idx]
        );
    }
    Ok(())
}
