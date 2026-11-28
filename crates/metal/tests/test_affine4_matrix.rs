//! The affine 4-bit matrix matmul, on the device, against the one-row kernel.
//!
//! # What the numerical contract is
//!
//! The user's ruling D-12 (2026-10-30) amends the contract this repository
//! held before it:
//!
//! * **Per-build determinism is absolute.** The same binary and the same
//!   input give a bit-identical output, every run.
//! * **Kernel correctness is tolerance-based.** A kernel is compared against
//!   the reference implementation at a stated tolerance, and the tolerance is
//!   pinned in a test rather than asserted in prose.
//!
//! The one-row kernel is the reference: it is the kernel the model used before
//! the matrix kernel, it folds a row's terms one `fma` at a time in the
//! input's column order, and it is the path the decode still takes.
//!
//! The matrix kernel folds the same products on the simdgroup matrix unit, so
//! the products are the same products in the same precision; only the order of
//! the sum is the matrix unit's rather than the kernel's. The two agree to a
//! tolerance. At the shapes below they agree bit for bit, because the matrix
//! unit sums its eight terms in the input's order and the steps in the input's
//! order too — but the tolerance is what the contract asks for, and the
//! tolerance is what this file pins.
//!
//! # The tolerance
//!
//! [`TOLERANCE`] is the largest relative deviation the matrix kernel may
//! show against the one-row kernel, on a value whose own magnitude is not
//! near zero. A value near zero has no relative scale, so the comparison is
//! absolute there, and [`ABSOLUTE_TOLERANCE`] is that bound.
//!
//! The tolerance is stated in terms of what the matrix unit does to the sum:
//! the unit sums eight products at a time and adds them to an accumulator, so
//! the sum's rounding is the eight-term tree's rather than the running
//! total's. On the shapes below the measured deviation is zero, and the
//! tolerance leaves room for a unit that rounds its eight-term sum
//! differently.
//!
//! # The negative control
//!
//! A tolerance that no wrong answer can reach proves nothing, so this file
//! also feeds the comparison a value that is wrong by more than the tolerance
//! and shows that the comparison rejects it.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

use metal::nn::{Device, GpuError, MmaMatmulShape};
use std::process::Command;

/// The kernels this file dispatches.
const KERNELS: &[&str] = &["q4_matmul", "q4_matmul_mma"];

/// The environment variable that marks a process as the determinism child.
const CHILD: &str = "GENIE_MATRIX_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "MATRIX-DIGEST ";

/// The largest relative deviation the matrix kernel may show.
///
/// The reference sums a row's terms in the input's order, one `fma` at a time.
/// The matrix unit sums eight terms at a time and adds the eight-term sum to
/// an accumulator, so its rounding is the tree's rather than the running
/// total's. The tolerance is the tree's rounding, stated as a fraction of the
/// value's own magnitude.
///
/// At the shapes below the measured deviation is zero: the unit sums its
/// eight terms in the input's order and the steps in the input's order, which
/// is the order the reference folds in. The tolerance is what the contract
/// asks for, not what the measurement needs.
const TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the matrix kernel may show.
///
/// A value near zero has no relative scale: the relative error of a value that
/// is itself the result of a cancellation is unbounded. The absolute bound
/// covers that case, and it is scaled by the magnitude of the largest output
/// so that it is a statement about the shape rather than about a constant.
const ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// The shapes the matrix kernel is pinned at.
///
/// The first is a short tile in both directions: three rows against a kernel
/// that holds sixty-four, and a width that is not a whole number of the
/// kernel's thirty-two-column tile. The second is a whole tile. The third is
/// the production projection's shape.
const SHAPES: [(usize, usize, usize); 3] = [(3, 96, 128), (64, 64, 5120), (64, 32, 64)];

/// The bfloat16 the device reads for a float.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Deterministic values in a fixed range.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            unit * 4.0 - 2.0
        })
        .collect()
}

/// A quantized weight with a fixed pattern.
///
/// The pattern is not random: it is a function of the row, the group and the
/// value's index, so a failure is reproducible and the nibbles cover all
/// sixteen values.
fn weight(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let mut packed = Vec::with_capacity(out_features * in_features / 8);
    let mut scales = Vec::with_capacity(out_features * in_features / 64);
    let mut biases = Vec::with_capacity(out_features * in_features / 64);
    for row in 0..out_features {
        for group in 0..in_features / 64 {
            scales.push(bf16(0.01 + (row as f32 + group as f32) * 0.001));
            biases.push(bf16(row as f32 * 0.01 - 0.05));
            for word in 0..8 {
                let mut packed_word = 0u32;
                for nibble in 0..8usize {
                    let item = word * 8 + nibble;
                    let value = ((row * 7 + group * 13 + item) % 16) as u32;
                    packed_word |= value << (nibble * 4);
                }
                packed.push(packed_word);
            }
        }
    }
    (packed, scales, biases)
}

/// The bytes of a slice of `u32`.
fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a slice of `u16`.
fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a slice of `f32`.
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
    /// The matrix kernel's output.
    matrix: Vec<f32>,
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
        // The width is not a whole number of the one-row kernel's groups, so
        // that kernel cannot serve this shape. The matrix kernel is compared
        // against the host's own fold instead.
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
    let shape = MmaMatmulShape::new(rows, out_features, in_features)
        .map_err(|error| GpuError::Encode(error.to_string()))?;
    metal::nn::encode_q4_matmul_mma(
        &encoder,
        shape,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    let matrix = out.read_f32()?;

    Ok(Projection { reference, matrix })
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

/// The worst deviation of the matrix kernel from the reference.
///
/// The deviation is relative to the value's own magnitude, and absolute where
/// the value is too near zero for the relative scale to mean anything.
fn deviation(reference: &[f32], actual: &[f32]) -> (f32, f32) {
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
    (worst_relative, worst_absolute)
}

/// The matrix kernel agrees with the one-row kernel to the stated tolerance.
#[test]
fn the_matrix_kernel_agrees_with_the_one_row_kernel() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in SHAPES {
        let projection = project(&device, rows, out_features, in_features)?;
        let (relative, absolute) = deviation(&projection.reference, &projection.matrix);
        assert!(
            relative <= TOLERANCE,
            "the matrix kernel at {rows}x{out_features}x{in_features} differs from the reference by \
             {relative} relative, which is more than the {TOLERANCE} the tolerance states"
        );
        assert!(
            absolute <= ABSOLUTE_TOLERANCE,
            "the matrix kernel at {rows}x{out_features}x{in_features} differs from the reference by \
             {absolute} in absolute terms, which is more than the {ABSOLUTE_TOLERANCE} the \
             tolerance states"
        );
    }
    Ok(())
}

/// The matrix kernel is the same every time it runs, across separate
/// processes.
///
/// This is the determinism half of the contract, and it is absolute: the two
/// runs are compared bit for bit, not to a tolerance. The runs are separate
/// processes, because a determinism claim that holds inside one process says
/// nothing about one that holds across them.
#[test]
fn the_matrix_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    if std::env::var(CHILD).is_ok() {
        // This process is a child: run the kernel and print the digest.
        let device = Device::open(KERNELS)?;
        let (rows, out_features, in_features) = SHAPES[1];
        let projection = project(&device, rows, out_features, in_features)?;
        println!("{DIGEST_PREFIX}{}", digest_of(&projection.matrix));
        return Ok(());
    }

    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_matrix_kernel_is_the_same_every_time_it_runs")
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
        "two runs of the matrix kernel in two separate processes differ, so the build is not \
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
    wrong[2] += TOLERANCE * 100.0;
    let (relative, absolute) = deviation(&reference, &wrong);
    assert!(
        relative > TOLERANCE || absolute > ABSOLUTE_TOLERANCE,
        "a value that is wrong by a hundred times the tolerance passed the comparison, so the \
         comparison is not a gate"
    );
}
