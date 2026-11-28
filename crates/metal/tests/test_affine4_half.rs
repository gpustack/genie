//! The numerical contract for the half-operand affine 4-bit matmul.
//!
//! The shipped simdgroup kernel's contract is in `test_affine4_matrix.rs`,
//! and the tensor kernel's is in `test_affine4_tensor.rs`. This is the
//! contract for the kernel that serves the M2 Ultra's prefill, and it is the
//! tensor kernel's contract in all but name: **the operands are half**.
//!
//! The kernel stages the activation and the dequantised weight as half, so
//! the products it forms are the products of half values. The reference is
//! still the one-row kernel, which folds in float32, so the two agree to a
//! tolerance and not bit for bit, and the tolerance is the tensor kernel's for
//! exactly that reason.
//!
//! The contract has three parts, and the file holds all three:
//!
//!   * the kernel agrees with the reference to the stated tolerance,
//!   * the kernel is the same every time it runs, across separate processes,
//!     and
//!   * the tolerance rejects an answer that is wrong by more than it.
//!
//! The first is a gate on the arithmetic, the second is a gate on the build,
//! and the third is the gate on the gate: a tolerance a wrong answer passes
//! is not a tolerance.
//!
//! **The kernel runs on any device.** It uses only baseline compute features,
//! so the contract's tests run wherever the test binary runs. Which device the
//! per-machine selection table routes to it is a separate question, and the
//! table's own test is at the bottom of this file.

use std::process::Command;

use metal::nn::{Device, GpuError, HalfMmaMatmulShape};

/// The kernels this test needs: the reference and the kernel under test.
const KERNELS: &[&str] = &["q4_matmul", "q4_matmul_mma_half", "q4_matmul_narrow"];

/// The environment variable that marks the child process of the determinism
/// test.
const CHILD: &str = "GENIE_HALF_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "HALF-DIGEST ";

/// The largest deviation the half kernel may show from the reference,
/// measured against the largest value in the same projection.
///
/// This is the gate. The kernel's operands are half, so its products are the
/// products of half values and its deviation from the float32 reference is
/// wider than the float32 simdgroup kernel's. A half value carries eleven
/// bits of mantissa, so one rounding is about five in ten thousand, and the
/// width's terms add up in the root-sum-square way.
///
/// The bound is scale-free on purpose: the largest value grows with the width
/// and so does the deviation, so a bound against the largest value holds at
/// every width. It is the tensor kernel's bound, because the arithmetic is the
/// tensor kernel's arithmetic.
const TOLERANCE: f32 = 8.0e-4;

/// The largest relative deviation the half kernel may show on a value that is
/// near zero.
///
/// This is the second bound, and it is much wider than the first, because a
/// fold of thousands of terms crosses zero: a value that is a thousandth of
/// the largest has had a thousandth of the largest subtracted from it, and the
/// half rounding survives that subtraction.
const NEAR_ZERO_TOLERANCE: f32 = 8.0e-2;

/// The shapes the contract is checked over.
///
/// The cases cover partial output tiles, a one-column projection, a column
/// just past a whole tile, the GDN gate projection's narrow shape, an input
/// width of 5120, and a full output tile with a short activation-row tile.
const SHAPES: [(usize, usize, usize); 7] = [
    (3, 96, 128),
    (64, 64, 5120),
    (64, 32, 64),
    (3, 128, 128),
    (8, 48, 256),
    (2, 1, 64),
    (3, 65, 128),
];

/// Wide 512/1024-row prefill shapes (including real Qwen3.8-27B attention and MLP projections).
const WIDE_27B_SHAPES: [(usize, usize, usize); 5] = [
    (512, 17408, 5120),
    (512, 5120, 17408),
    (1024, 1024, 5120),
    (1024, 6144, 5120),
    (1024, 17408, 5120),
];

/// The bfloat16 the committed layout carries.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// A deterministic set of values.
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

/// A deterministic affine 4-bit weight.
///
/// The nibbles are spread over the whole range and the scales and biases are
/// near one, so the dequantised values are spread over the range the layout
/// can carry and a kernel that read the wrong nibble would not agree.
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

/// What the two kernels produced for one shape.
struct Projection {
    /// The one-row kernel's output, the reference.
    reference: Vec<f32>,
    /// The half kernel's output.
    half: Vec<f32>,
}

/// Run both kernels over the same weight and the same input.
fn project(
    device: &Device,
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Result<Projection, GpuError> {
    let (packed, scales, biases) = weight(out_features, in_features);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x = values(rows * in_features, 23 + rows as u64);
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;

    // The one-row kernel is the reference. Its grid is a thread per (output
    // row, token) over a sixty-four-thread group, so the width has to be a
    // whole number of those groups for the dispatch to be well formed.
    let reference = if out_features.is_multiple_of(64) {
        let out = device.buffer(rows * out_features * 4)?;
        let encoder = device.encode()?;
        encoder.bind(0, &x_buffer);
        encoder.bind(1, &packed_buffer);
        encoder.bind(2, &scale_buffer);
        encoder.bind(3, &bias_buffer);
        encoder.bind(4, &out);
        encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
        encoder.dispatch("q4_matmul", out_features, rows, 1)?;
        encoder.finish()?;
        out.read_f32()?
    } else {
        reference_fold(
            &x,
            &packed,
            &scales,
            &biases,
            rows,
            out_features,
            in_features,
        )
    };

    let out = device.buffer(rows * out_features * 4)?;
    let encoder = device.encode()?;
    let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)
        .map_err(|error| GpuError::Encode(error.to_string()))?;
    metal::nn::encode_q4_matmul_mma_half(
        &encoder,
        shape,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    let half = out.read_f32()?;

    Ok(Projection { reference, half })
}

/// The host's own fold of the same weight, in the same order the one-row
/// kernel folds in.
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

/// The worst deviation of the half kernel from the reference.
///
/// The deviation is relative to the value's own magnitude, and absolute where
/// the value is too near zero for the relative scale to mean anything.
fn deviation(reference: &[f32], actual: &[f32]) -> (f32, f32, f32) {
    let mut worst_relative = 0.0f32;
    let mut worst_absolute = 0.0f32;
    let mut largest = 0.0f32;
    for (expected, got) in reference.iter().zip(actual.iter()) {
        largest = largest.max(expected.abs());
        worst_absolute = worst_absolute.max((got - expected).abs());
        if expected.abs() > largest * 1.0e-3 {
            worst_relative = worst_relative.max((got - expected).abs() / expected.abs());
        }
    }
    // The deviation measured against the largest value in the same
    // projection. This is the scale-free one: it does not move when the
    // width does, because the largest value grows with the width and so does
    // the deviation.
    let scaled = if largest > 0.0 {
        worst_absolute / largest
    } else {
        0.0
    };
    (worst_relative, worst_absolute, scaled)
}

/// The half kernel agrees with the one-row kernel to the stated tolerance.
#[test]
fn the_half_kernel_agrees_with_the_one_row_kernel() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in SHAPES {
        let projection = project(&device, rows, out_features, in_features)?;
        let (relative, absolute, scaled) = deviation(&projection.reference, &projection.half);
        assert!(
            scaled <= TOLERANCE,
            "the half kernel at {rows}x{out_features}x{in_features} differs from the reference by \
             {scaled} of the projection's largest value, which is more than the {TOLERANCE} the \
             tolerance states"
        );
        assert!(
            relative <= NEAR_ZERO_TOLERANCE,
            "the half kernel at {rows}x{out_features}x{in_features} differs from the reference by \
             {relative} relative on a value near zero, which is more than the \
             {NEAR_ZERO_TOLERANCE} the tolerance states"
        );
        assert!(absolute >= 0.0, "the deviation is not a number");
    }
    Ok(())
}

/// A short output width keeps exact float32 operands: the GDN decay gates
/// project to forty-eight columns and the recurrence reads those products
/// exactly, so the wrapper's answer is the scalar kernel's own, bit for bit.
///
/// A block of several rows over such a width takes the narrow multi-row
/// kernel, and a single row takes the scalar kernel; both must agree with a
/// direct dispatch of the scalar kernel to the last bit. The scalar kernel's
/// own dispatch runs first as the reference, then the wrapper writes the
/// same rows and weights, and the two outputs must be byte-identical. The
/// guard rows around the view prove the stores stay inside the rows the
/// projection owns.
#[test]
fn the_half_wrapper_serves_a_short_output_width_on_the_exact_kernels() -> Result<(), GpuError> {
    // Opening the half kernel alone must also prepare its fallbacks.
    let device = Device::open(KERNELS)?;
    let input = 256;
    for (rows, output) in [(8, 4), (8, 48), (1, 48)] {
        let x = values((rows + 2) * input, 31);
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let x_view = x_buffer.f32_rows(1, rows, input)?;

        let (packed, scales, biases) = weight(output, input);
        let packed = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scales = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let biases = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let expected = device.buffer(rows * output * 4)?;
        let guard = f32::from_bits(0x4cf1_2345);
        let guarded = vec![guard; (rows + 2) * output];
        let out = device.buffer_from_bytes(&bytes_of_f32(&guarded))?;
        let out_view = out.f32_rows(1, rows, output)?;

        let encoder = device.encode()?;
        encoder.bind_at(0, &x_buffer, input * 4);
        for (slot, buffer) in [&packed, &scales, &biases, &expected]
            .into_iter()
            .enumerate()
        {
            encoder.bind(slot + 1, buffer);
        }
        encoder.set_u32x3(5, [rows as u32, output as u32, input as u32]);
        encoder.dispatch("q4_matmul", output, rows, 1)?;
        let shape = HalfMmaMatmulShape::new(rows, output, input)?;
        metal::nn::encode_q4_matmul_mma_half(
            &encoder, shape, &x_view, &packed, &scales, &biases, &out_view,
        )?;
        encoder.finish()?;

        assert!(expected.read_f32()?.iter().all(|value| value.is_finite()));
        assert_eq!(out_view.read_bytes(), expected.read_bytes(), "O={output}");
        let actual = out.read_bytes();
        let guards = bytes_of_f32(&guarded[..output]);
        assert_eq!(&actual[..output * 4], guards, "O={output}");
        assert_eq!(&actual[(rows + 1) * output * 4..], guards, "O={output}");
    }
    Ok(())
}

/// The half-group chunk enumerates a column's terms in the input's order.
///
/// The kernel's chunk is half a group of sixty-four inputs, so a group's
/// terms are folded as two chunks of thirty-two. The staged tile holds a
/// column's dequantised values in its own row, and the fold reads that row
/// one eight-input step a time, so the group's terms must reach the
/// accumulator in the input's ascending order whether the chunk is half a
/// group or a whole one. This models the fold's read order on the host
/// through the staged row and compares the term sequences: a chunk that
/// reordered a column's terms would surface here as a shifted or split
/// sequence, and the fold that adds the terms in the input's order is what
/// keeps the two-chunk arithmetic bit for bit the one-chunk's.
#[test]
fn the_half_group_chunk_enumerates_the_half_group_order() {
    let in_features = 256;
    let columns = 64;
    let (packed, scales, biases) = weight(columns, in_features);
    let dequant = |column: usize, item: usize| -> f32 {
        let word = packed[column * (in_features / 8) + item / 8];
        let nibble = ((word >> ((item % 8) * 4)) & 0xF) as f32;
        let scale = f32::from_bits((scales[column * (in_features / 64) + item / 64] as u32) << 16);
        let bias = f32::from_bits((biases[column * (in_features / 64) + item / 64] as u32) << 16);
        nibble * scale + bias
    };

    // One schedule's term sequence for one output column: (input position,
    // value) in the order the fold multiplies them into the accumulator.
    // The value comes out of the staged row, so the sequence carries the
    // staging's placement with it: the staged row holds the column's values
    // at their own input positions.
    let column_terms = |chunk_inputs: usize, column: usize| -> Vec<(usize, f32)> {
        let mut terms = Vec::new();
        for chunk in (0..in_features).step_by(chunk_inputs) {
            let staged: Vec<f32> = (0..chunk_inputs)
                .map(|k| dequant(column, chunk + k))
                .collect();
            for step in 0..chunk_inputs / 8 {
                for e in 0..8 {
                    let k = step * 8 + e;
                    terms.push((chunk + k, staged[k]));
                }
            }
        }
        terms
    };

    let expected: Vec<(usize, f32)> = (0..in_features)
        .map(|item| (item, dequant(0, item)))
        .collect();
    for column in [0, 7, 56, 63] {
        let mut expected_column = expected.clone();
        for term in &mut expected_column {
            term.1 = dequant(column, term.0);
        }
        assert_eq!(
            column_terms(32, column),
            expected_column,
            "the half-group schedule reordered column {column}"
        );
        assert_eq!(
            column_terms(32, column),
            column_terms(64, column),
            "the two schedules disagree on column {column}"
        );
    }
}

/// The chunk stages each activation row so the fold reads the row's inputs
/// in the input's order.
///
/// The staged tile holds one activation row per staged row: the staged row
/// carries the row's inputs for the chunk at their own positions, so the
/// fold's reads walk the row across the chunk's whole input run. The model
/// stages the tile the way the kernel stages it and asks the fold's reads
/// for the (row, input) positions behind them: the sequence must be the
/// input's own ascending order, the same a whole-group chunk staged.
#[test]
fn the_chunk_stages_each_activation_row_in_the_inputs_order() {
    let in_features = 256;
    let rows = 32;
    let x = |row: usize, item: usize| (row * in_features + item) as f32;

    let staged_order = |chunk_inputs: usize| -> Vec<(usize, usize)> {
        let mut order = Vec::new();
        for r in 0..rows {
            for chunk in (0..in_features).step_by(chunk_inputs) {
                // The staged row: act[r][k] holds x(r, chunk + k).
                let staged: Vec<f32> = (0..chunk_inputs).map(|k| x(r, chunk + k)).collect();
                for step in 0..chunk_inputs / 8 {
                    for e in 0..8 {
                        let k = step * 8 + e;
                        assert_eq!(staged[k], x(r, chunk + k));
                        order.push((r, chunk + k));
                    }
                }
            }
        }
        order
    };

    // One row's terms in the order its accumulator folds them: the row's
    // inputs ascending. The flat sequence is row-major to keep that order
    // visible per row.
    let expected: Vec<(usize, usize)> = (0..rows)
        .flat_map(|row| (0..in_features).map(move |item| (row, item)))
        .collect();
    assert_eq!(staged_order(32), expected);
    assert_eq!(staged_order(32), staged_order(64));
}

/// The half kernel is the same every time it runs, across separate processes.
///
/// This is the determinism half of the contract, and it is absolute: the two
/// runs are compared bit for bit, not to a tolerance. The runs are separate
/// processes, because a determinism claim that holds inside one process says
/// nothing about one that holds across them.
#[test]
fn the_half_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    if std::env::var(CHILD).is_ok() {
        // This process is a child: run both half kernels across 64-row and
        // 512-row shapes and print their combined digest.
        let device = Device::open(KERNELS)?;
        let mut combined = Vec::new();
        for (rows, out_features, in_features) in [SHAPES[1], (512, 1024, 5120)] {
            let projection = project(&device, rows, out_features, in_features)?;
            combined.extend_from_slice(&projection.half);

            let (packed, scales, biases) = weight(out_features, in_features);
            let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
            let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
            let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
            let x = values(rows * in_features, 23 + rows as u64);
            let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
            let x_half = device.buffer(rows * in_features * 2)?;
            let out_wide = device.buffer(rows * out_features * 4)?;
            let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_mma_half_wide(
                &encoder,
                shape,
                &x_buf,
                &x_half,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_wide,
            )?;
            encoder.finish()?;
            combined.extend_from_slice(&out_wide.read_f32()?);
        }
        println!("{DIGEST_PREFIX}{}", digest_of(&combined));
        return Ok(());
    }

    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_half_kernel_is_the_same_every_time_it_runs")
            .arg("--nocapture")
            .env(CHILD, "1")
            .output()
            .expect("the child process starts");
        assert!(
            output.status.success(),
            "the child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let digest = stdout
            .split(DIGEST_PREFIX)
            .nth(1)
            .map(|rest| {
                rest.split_whitespace()
                    .next()
                    .unwrap_or_default()
                    .to_string()
            })
            .unwrap_or_else(|| panic!("the child printed no digest:\n{stdout}"));
        digests.push(digest);
    }
    assert_eq!(
        digests[0], digests[1],
        "two runs of the half kernel in two separate processes differ, so the build is not \
         deterministic"
    );
    Ok(())
}

/// A digest of a slice of `f32`.
///
/// The digest is over the bytes, so two digests that agree are two outputs
/// that agree bit for bit.
fn digest_of(values: &[f32]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

/// The tolerance rejects an answer that is wrong by more than it.
///
/// A tolerance that a wrong answer passes is not a tolerance. The comparison
/// here is fed one value that is wrong by a hundred times the tolerance and is
/// shown to fail.
#[test]
fn the_tolerance_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    let mut wrong = reference.clone();
    wrong[2] += NEAR_ZERO_TOLERANCE * 100.0;
    let (relative, _absolute, scaled) = deviation(&reference, &wrong);
    assert!(
        scaled > TOLERANCE || relative > NEAR_ZERO_TOLERANCE,
        "a value that is wrong by a hundred times the tolerance passed the comparison, so the \
         comparison is not a gate"
    );
}

/// The selection table routes the M2 Ultra to the half kernel, and the M5 Max
/// to the tensor kernel.
///
/// The half kernel is the M2 Ultra's prefill. The M5 Max runs the tensor
/// kernel, and this round does not touch that path.
#[test]
fn the_selection_table_routes_the_m2_ultra_to_the_half_kernel() {
    assert!(metal::metallib::device_serves_kernel(
        metal::metallib::HALF_MMA_KERNEL_STEM,
        "apple8",
        "metal4"
    ));
    assert!(!metal::metallib::device_serves_kernel(
        metal::metallib::HALF_MMA_KERNEL_STEM,
        "apple10",
        "metal4"
    ));
    assert!(metal::metallib::device_serves_kernel(
        metal::metallib::TENSOR_KERNEL_STEM,
        "apple10",
        "metal4"
    ));
}

#[test]
fn wide_27b_prefill_shapes_agree_with_reference_and_match_wide_gemm_bit_for_bit(
) -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in WIDE_27B_SHAPES {
        let projection = project(&device, rows, out_features, in_features)?;
        let (_relative, absolute, scaled) = deviation(&projection.reference, &projection.half);
        assert!(
            scaled <= TOLERANCE && absolute.is_finite(),
            "q4_matmul_mma_half at {rows}x{out_features}x{in_features} differs from FP32 \
             reference by scaled={scaled} (limit {TOLERANCE}), abs={absolute}"
        );

        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let x = values(rows * in_features, 23 + rows as u64);
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let x_half = device.buffer(rows * in_features * 2)?;
        let out_wide = device.buffer(rows * out_features * 4)?;
        let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;

        let encoder = device.encode()?;
        metal::nn::encode_q4_matmul_mma_half_wide(
            &encoder,
            shape,
            &x_buffer,
            &x_half,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
            &out_wide,
        )?;
        encoder.finish()?;

        let wide = out_wide.read_f32()?;
        assert_eq!(
            projection.half.len(),
            wide.len(),
            "wide_gemm output length mismatch at {rows}x{out_features}x{in_features}"
        );
        assert!(
            projection
                .half
                .iter()
                .zip(wide.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "wide_gemm disagreed bit-for-bit with q4_matmul_mma_half at \
             {rows}x{out_features}x{in_features}"
        );
    }

    // Failure path: undersized x_half buffer must be rejected before encoding.
    let (rows, out_features, in_features) = (64, 64, 128);
    let (packed, scales, biases) = weight(out_features, in_features);
    let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x_buf = device.buffer(rows * in_features * 4)?;
    let undersized_half = device.buffer(rows * in_features * 2 - 2)?;
    let out_buf = device.buffer(rows * out_features * 4)?;
    let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
    let encoder = device.encode()?;
    let rejected = metal::nn::encode_q4_matmul_mma_half_wide(
        &encoder,
        shape,
        &x_buf,
        &undersized_half,
        &packed_buf,
        &scale_buf,
        &bias_buf,
        &out_buf,
    );
    let _ = encoder.finish();
    assert!(rejected.is_err());

    Ok(())
}

/// Software-pipelined `q4_matmul_mma_half_wide` and pre-converted
/// `encode_q4_matmul_mma_half_wide_f16` match `q4_matmul_mma_half` bit for bit
/// across aligned and tail row counts (`rows = 1..=1024`), preserve guard rows,
/// and reject invalid pre-converted buffer spans or narrow output tiles.
#[test]
fn wide_gemm_tail_rows_partial_cols_and_preconverted_f16_match_reference() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let guard_val = f32::from_bits(0x4cf1_2345);
    let in_features = 512;
    let out_a = 192;
    let out_b = 128;

    let (packed_a, scales_a, biases_a) = weight(out_a, in_features);
    let packed_a_buf = device.buffer_from_bytes(&bytes_of_u32(&packed_a))?;
    let scale_a_buf = device.buffer_from_bytes(&bytes_of_u16(&scales_a))?;
    let bias_a_buf = device.buffer_from_bytes(&bytes_of_u16(&biases_a))?;

    let (packed_b, scales_b, biases_b) = weight(out_b, in_features);
    let packed_b_buf = device.buffer_from_bytes(&bytes_of_u32(&packed_b))?;
    let scale_b_buf = device.buffer_from_bytes(&bytes_of_u16(&scales_b))?;
    let bias_b_buf = device.buffer_from_bytes(&bytes_of_u16(&biases_b))?;

    for rows in [1usize, 3, 17, 63, 64, 65, 127, 128, 295, 513, 1024] {
        let x = values(rows * in_features, 77 + rows as u64);
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let x_half = device.buffer(rows * in_features * 2)?;

        let shape_a = HalfMmaMatmulShape::new(rows, out_a, in_features)?;
        let shape_b = HalfMmaMatmulShape::new(rows, out_b, in_features)?;

        let ref_a = device.buffer(rows * out_a * 4)?;
        let ref_b = device.buffer(rows * out_b * 4)?;
        let guarded_a = vec![guard_val; (rows + 2) * out_a];
        let guarded_b = vec![guard_val; (rows + 2) * out_b];
        let wide_a = device.buffer_from_bytes(&bytes_of_f32(&guarded_a))?;
        let wide_b = device.buffer_from_bytes(&bytes_of_f32(&guarded_b))?;
        let wide_a_view = wide_a.f32_rows(1, rows, out_a)?;
        let wide_b_view = wide_b.f32_rows(1, rows, out_b)?;

        let encoder = device.encode()?;
        metal::nn::encode_q4_matmul_mma_half(
            &encoder,
            shape_a,
            &x_buf,
            &packed_a_buf,
            &scale_a_buf,
            &bias_a_buf,
            &ref_a,
        )?;
        metal::nn::encode_q4_matmul_mma_half(
            &encoder,
            shape_b,
            &x_buf,
            &packed_b_buf,
            &scale_b_buf,
            &bias_b_buf,
            &ref_b,
        )?;
        // Convert once into `x_half`, then reuse across both projections.
        metal::nn::encode_mma_f32_to_f16(&encoder, rows, in_features, &x_buf, &x_half)?;
        metal::nn::encode_q4_matmul_mma_half_wide_f16(
            &encoder,
            shape_a,
            &x_half,
            &packed_a_buf,
            &scale_a_buf,
            &bias_a_buf,
            &wide_a_view,
        )?;
        metal::nn::encode_q4_matmul_mma_half_wide_f16(
            &encoder,
            shape_b,
            &x_half,
            &packed_b_buf,
            &scale_b_buf,
            &bias_b_buf,
            &wide_b_view,
        )?;
        encoder.finish()?;

        assert_eq!(
            ref_a.read_bytes(),
            wide_a_view.read_bytes(),
            "wide_f16 mismatch on proj A at rows={rows}"
        );
        assert_eq!(
            ref_b.read_bytes(),
            wide_b_view.read_bytes(),
            "wide_f16 mismatch on proj B at rows={rows}"
        );
        let full_a = wide_a.read_f32()?;
        assert!(
            full_a[..out_a]
                .iter()
                .chain(full_a[(rows + 1) * out_a..].iter())
                .all(|v| v.to_bits() == guard_val.to_bits()),
            "wide_f16 overwrote guard rows at rows={rows}"
        );
    }

    // Direct raw dispatch of `q4_matmul_mma_half_wide` on partial output column
    // tiles (`!full_n` defense-in-depth path) must match `q4_matmul_mma_half`
    // bit for bit and preserve guard rows.
    for (rows, out_features, k) in [(17, 48, 128), (64, 96, 192), (65, 65, 256), (129, 96, 128)] {
        let (packed, scales, biases) = weight(out_features, k);
        let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let x = values(rows * k, 501 + rows as u64);
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let x_half = device.buffer(rows * k * 2)?;

        let guarded_half = vec![guard_val; (rows + 2) * out_features];
        let out_half_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded_half))?;
        let out_half_view = out_half_buf.f32_rows(1, rows, out_features)?;
        let out_wide_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded_half))?;
        let out_wide_view = out_wide_buf.f32_rows(1, rows, out_features)?;

        let shape = HalfMmaMatmulShape::new(rows, out_features, k)?;
        let (groups_x, groups_y) = shape.dispatch_groups();
        let encoder = device.encode()?;
        metal::nn::encode_mma_f32_to_f16(&encoder, rows, k, &x_buf, &x_half)?;

        encoder.bind(0, &x_buf);
        encoder.bind(1, &packed_buf);
        encoder.bind(2, &scale_buf);
        encoder.bind(3, &bias_buf);
        encoder.bind(4, &out_half_view);
        encoder.set_u32x4(5, shape.config());
        encoder.dispatch_threadgroups(
            metal::nn::Q4_HALF_MMA_KERNEL,
            groups_x,
            groups_y,
            metal::nn::Q4_HALF_MMA_LANES,
        )?;

        encoder.bind(0, &x_half);
        encoder.bind(1, &packed_buf);
        encoder.bind(2, &scale_buf);
        encoder.bind(3, &bias_buf);
        encoder.bind(4, &out_wide_view);
        encoder.set_u32x4(5, shape.config());
        encoder.dispatch_threadgroups(
            metal::nn::Q4_HALF_MMA_WIDE_KERNEL,
            out_features.div_ceil(64),
            rows.div_ceil(64),
            metal::nn::Q4_HALF_MMA_WIDE_LANES,
        )?;
        encoder.finish()?;

        let expected = reference_fold(&x, &packed, &scales, &biases, rows, out_features, k);
        let got_wide = out_wide_view.read_f32()?;
        let (_rel, abs, scaled) = deviation(&expected, &got_wide);
        assert!(
            scaled <= TOLERANCE && abs.is_finite(),
            "direct wide kernel partial-N {rows}x{out_features}x{k}: scaled={scaled} (limit {TOLERANCE}), abs={abs}"
        );
        assert_eq!(
            out_half_view.read_bytes(),
            out_wide_view.read_bytes(),
            "direct wide kernel partial-N disagreed bit-for-bit with q4_matmul_mma_half at {rows}x{out_features}x{k}"
        );
        let full_wide = out_wide_buf.read_f32()?;
        assert!(
            full_wide[..out_features]
                .iter()
                .chain(full_wide[(rows + 1) * out_features..].iter())
                .all(|v| v.to_bits() == guard_val.to_bits()),
            "direct wide kernel overwrote guard rows at {rows}x{out_features}x{k}"
        );
    }

    // Validation rejection gates for `encode_mma_f32_to_f16` and `encode_q4_matmul_mma_half_wide_f16`.
    let x_small = device.buffer(64 * 128 * 4 - 4)?;
    let x_ok = device.buffer(64 * 128 * 4)?;
    let xh_small = device.buffer(64 * 128 * 2 - 2)?;
    let xh_ok = device.buffer(64 * 128 * 2)?;
    let (p, s, b) = weight(64, 128);
    let p_buf = device.buffer_from_bytes(&bytes_of_u32(&p))?;
    let s_buf = device.buffer_from_bytes(&bytes_of_u16(&s))?;
    let b_buf = device.buffer_from_bytes(&bytes_of_u16(&b))?;
    let out_small = device.buffer(64 * 64 * 4 - 4)?;
    let out_ok = device.buffer(64 * 64 * 4)?;

    let enc = device.encode()?;
    assert!(metal::nn::encode_mma_f32_to_f16(&enc, 0, 128, &x_ok, &xh_ok).is_err());
    assert!(metal::nn::encode_mma_f32_to_f16(&enc, 64, 96, &x_ok, &xh_ok).is_err());
    assert!(metal::nn::encode_mma_f32_to_f16(&enc, 64, 128, &x_small, &xh_ok).is_err());
    assert!(metal::nn::encode_mma_f32_to_f16(&enc, 64, 128, &x_ok, &xh_small).is_err());

    let narrow_shape = HalfMmaMatmulShape::new(64, 48, 128)?;
    assert!(metal::nn::encode_q4_matmul_mma_half_wide_f16(
        &enc,
        narrow_shape,
        &xh_ok,
        &p_buf,
        &s_buf,
        &b_buf,
        &out_ok,
    )
    .is_err());

    let valid_shape = HalfMmaMatmulShape::new(64, 64, 128)?;
    assert!(metal::nn::encode_q4_matmul_mma_half_wide_f16(
        &enc,
        valid_shape,
        &xh_small,
        &p_buf,
        &s_buf,
        &b_buf,
        &out_ok,
    )
    .is_err());
    assert!(metal::nn::encode_q4_matmul_mma_half_wide_f16(
        &enc,
        valid_shape,
        &xh_ok,
        &p_buf,
        &s_buf,
        &b_buf,
        &out_small,
    )
    .is_err());
    let _ = enc.finish();

    Ok(())
}

#[test]
#[ignore = "local Metal GPU microbenchmark for 27B prefill Q4 GEMM shapes"]
fn microbenchmark_27b_prefill_shapes() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let bench_shapes = [
        (512usize, 17408usize, 5120usize),
        (1024, 17408, 5120),
        (512, 5120, 17408),
        (1024, 5120, 17408),
    ];
    let warmup = 6usize;
    let iters = 20usize;

    eprintln!("device: {}", device.name());
    for (rows, out_features, in_features) in bench_shapes {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let x = values(rows * in_features, 23 + rows as u64);
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let x_half = device.buffer(rows * in_features * 2)?;
        let out = device.buffer(rows * out_features * 4)?;
        let out_wide = device.buffer(rows * out_features * 4)?;
        let out_wide_f16 = device.buffer(rows * out_features * 4)?;
        let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;

        let run_mma_half = || -> Result<f64, GpuError> {
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_mma_half(
                &encoder,
                shape,
                &x_buffer,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out,
            )?;
            let t = encoder.finish_timed()?;
            Ok((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0)
        };

        let run_wide_gemm = || -> Result<f64, GpuError> {
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_mma_half_wide(
                &encoder,
                shape,
                &x_buffer,
                &x_half,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out_wide,
            )?;
            let t = encoder.finish_timed()?;
            Ok((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0)
        };

        let run_wide_gemm_f16 = || -> Result<f64, GpuError> {
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_mma_half_wide_f16(
                &encoder,
                shape,
                &x_half,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out_wide_f16,
            )?;
            let t = encoder.finish_timed()?;
            Ok((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0)
        };

        for _ in 0..warmup {
            run_mma_half()?;
            run_wide_gemm()?;
            run_wide_gemm_f16()?;
        }

        let expected = out.read_bytes();
        assert_eq!(expected, out_wide.read_bytes(), "wide_gemm bitwise match");
        assert_eq!(
            expected,
            out_wide_f16.read_bytes(),
            "wide_gemm_f16 bitwise match"
        );

        let flops = 2.0 * (rows as f64) * (out_features as f64) * (in_features as f64);
        for (label, runner) in [
            ("q4_matmul_mma_half", &mut { run_mma_half }
                as &mut dyn FnMut() -> Result<f64, GpuError>),
            ("wide_gemm (f32->f16+wide)", &mut { run_wide_gemm }),
            ("wide_gemm_f16 (kernel)", &mut { run_wide_gemm_f16 }),
        ] {
            let mut samples_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                samples_ms.push(runner()?);
            }
            samples_ms.sort_by(|a, b| a.total_cmp(b));
            let median_ms = samples_ms[iters / 2];
            let min_ms = samples_ms[0];
            let median_tflops = flops / (median_ms / 1000.0) / 1.0e12;
            let max_tflops = flops / (min_ms / 1000.0) / 1.0e12;
            eprintln!(
                "  {label:26} ({rows:4}, {out_features:5}, {in_features:5}): median={median_ms:6.3} ms ({median_tflops:5.2} TFLOPS), min={min_ms:6.3} ms ({max_tflops:5.2} TFLOPS)"
            );
        }
    }
    Ok(())
}
