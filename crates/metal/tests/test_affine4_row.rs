//! The decode's simdgroup-per-row affine 4-bit matmul, on the device, against
//! the committed fold.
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
//! The committed fold is the reference: `q4_matmul_wide` is the kernel the
//! decode shipped with, it folds a row's terms one `fma` at a time in the
//! input's column order, and it is the path the decode still takes on a device
//! the selection table does not route to the simdgroup kernel.
//!
//! `q4_matmul_row` folds the same products on the same terms, with the same
//! dequantised weight written out in the same expression, so the products are
//! the same products in the same precision. Only the order of the sum is
//! different: the shipped kernel sums a row's terms in the input's order into
//! one accumulator, and the simdgroup kernel sums each lane's slice of the row
//! in the input's order and then reduces the thirty-two lanes' partials
//! across the simdgroup. The two agree to a tolerance.
//!
//! # The tolerance
//!
//! [`TOLERANCE`] is the largest relative deviation the simdgroup kernel may
//! show against the committed fold, on a value whose own magnitude is not
//! near zero. A value near zero has no relative scale, so the comparison is
//! absolute there, and [`ABSOLUTE_TOLERANCE`] is that bound.
//!
//! The tolerance is sized for the change the kernel makes. The shipped kernel
//! sums the whole row into one accumulator, so its own rounding grows with
//! the row's length, and the simdgroup kernel's tree sums the same terms more
//! accurately than the chain does. The deviation between the two is therefore
//! the shipped kernel's error as much as the simdgroup kernel's, and the
//! tolerance has to cover the chain's.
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

use metal::nn::{Device, GpuError};
use std::process::Command;

/// The kernels this file dispatches.
///
/// The first is the committed fold, the reference. The second is the kernel
/// under test.
const KERNELS: &[&str] = &["q4_matmul_wide", metal::nn::Q4_ROW_KERNEL];

/// The environment variable that marks a process as the determinism child.
const CHILD: &str = "GENIE_ROW_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "ROW-DIGEST ";

/// The largest relative deviation the simdgroup kernel may show.
///
/// The committed fold sums a row's terms into one accumulator, one `fma` at a
/// time, so its own rounding grows with the row's length. The model's widest
/// input is seventeen thousand four hundred and eight terms, and a float32
/// chain that long carries a rounding of about `N * eps`, which is about
/// one unit in a thousand. The simdgroup kernel sums the same terms as
/// thirty-two partials and a tree, which is the more accurate of the two, so
/// the deviation the comparison measures is the committed fold's own error as
/// much as the simdgroup kernel's, and the tolerance has to cover the chain's.
///
/// The measured deviation over the shapes below is between 1.9e-6 and 4.5e-4
/// relative, the worst of them at the widest input. The tolerance is the
/// chain's rounding, stated as a fraction of the value's own magnitude: it is
/// what the contract asks for, not what the measurement needs.
const TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the simdgroup kernel may show.
///
/// A value near zero has no relative scale: the relative error of a value that
/// is itself the result of a cancellation is unbounded. The absolute bound
/// covers that case, and it is scaled by the magnitude of the largest output
/// so that it is a statement about the shape rather than about a constant.
///
/// The bound is the same statement as the relative one: the chain's error is
/// about `N * eps` of the magnitude the row is made of, and the largest output
/// is that magnitude. The measured worst case over the shapes below is 1.9e-1
/// against a largest output of the same order, so the measured value sits
/// inside the bound.
const ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// The shapes the simdgroup kernel is pinned at.
///
/// Every shape is a projection a decode runs for one token. The first is a
/// narrow shape, so a failure says which of the two widths moved. The second
/// is the gated delta's scalar projection, whose output is so small that the
/// shipped kernel's grid is less than one threadgroup wide. The third is the
/// attention's key projection. The fourth is a square projection. The fifth
/// is the gated delta's out projection, whose width is three blocks of the
/// kernel's width, so the last step's tail is a lane group with no block. The
/// sixth is an output that does not divide by the grid. The seventh and the
/// eighth are the feed-forward's widest projections.
const SHAPES: [(usize, usize); 8] = [
    (6, 256),
    (48, 5120),
    (1024, 5120),
    (5120, 5120),
    (5120, 768),
    (1025, 5120),
    (17408, 5120),
    (5120, 17408),
];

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
    /// The committed fold's output, the reference.
    reference: Vec<f32>,
    /// The simdgroup kernel's output.
    row: Vec<f32>,
}

/// Run both kernels over the same weight and the same input.
fn project(
    device: &Device,
    out_features: usize,
    in_features: usize,
) -> Result<Projection, GpuError> {
    let (packed, scales, biases) = weight(out_features, in_features);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x = values(in_features, 23);
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;

    let out = device.buffer(out_features * 4)?;
    let encoder = device.encode()?;
    encoder.bind(0, &x_buffer);
    encoder.bind(1, &packed_buffer);
    encoder.bind(2, &scale_buffer);
    encoder.bind(3, &bias_buffer);
    encoder.bind(4, &out);
    encoder.set_u32x3(5, [1, out_features as u32, in_features as u32]);
    encoder.dispatch("q4_matmul_wide", out_features, 1, 1)?;
    encoder.finish()?;
    let reference = out.read_f32()?;

    let out = device.buffer(out_features * 4)?;
    let encoder = device.encode()?;
    metal::nn::encode_q4_matmul_row(
        &encoder,
        out_features,
        in_features,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    let row = out.read_f32()?;

    Ok(Projection { reference, row })
}

/// The comparison between the committed fold and the simdgroup kernel.
#[derive(Debug)]
struct Comparison {
    /// The largest relative deviation over the values that have a scale.
    pub relative: f32,
    /// The largest absolute deviation.
    pub absolute: f32,
    /// Whether every value passed the bounds.
    pub passed: bool,
}

/// Compare the simdgroup kernel's output with the committed fold's.
///
/// The absolute bound is scaled by the largest output, so it is a statement
/// about the shape rather than about a constant. A value fails only when it
/// is outside both bounds: a value near zero has no relative scale, so the
/// absolute bound is what covers it, and a value of magnitude has one.
fn compare(reference: &[f32], actual: &[f32]) -> Comparison {
    let largest = reference.iter().fold(0.0f32, |most, v| most.max(v.abs()));
    let bound = ABSOLUTE_TOLERANCE * largest.max(1.0);
    let mut relative = 0.0f32;
    let mut absolute = 0.0f32;
    let mut passed = true;
    for (expected, got) in reference.iter().zip(actual.iter()) {
        let error = (got - expected).abs();
        absolute = absolute.max(error);
        if expected.abs() > largest * 1.0e-3 {
            relative = relative.max(error / expected.abs());
        }
        let value_relative = error / expected.abs().max(f32::MIN_POSITIVE);
        if error > bound && value_relative > TOLERANCE {
            passed = false;
        }
    }
    Comparison {
        relative,
        absolute,
        passed,
    }
}

/// The simdgroup kernel agrees with the committed fold to the stated
/// tolerance.
///
/// The shapes are the decode's own projections, so a failure names the
/// projection that moved.
#[test]
fn the_simdgroup_kernel_agrees_with_the_committed_fold() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in SHAPES {
        let projection = project(&device, out_features, in_features)?;
        let comparison = compare(&projection.reference, &projection.row);
        // The measured deviation is recorded, whether it passed or not.
        println!(
            "the simdgroup kernel at {out_features}x{in_features}: relative {:.3e}, absolute {:.3e}",
            comparison.relative, comparison.absolute
        );
        assert!(
            comparison.passed,
            "the simdgroup kernel at {out_features}x{in_features} differs from the committed fold by \
             {} relative and {} absolute, which is more than the {TOLERANCE} relative and the \
             {ABSOLUTE_TOLERANCE} absolute the tolerance states",
            comparison.relative, comparison.absolute
        );
    }
    Ok(())
}

/// The simdgroup kernel is the same every time it runs, across separate
/// processes.
///
/// This is the determinism half of the contract, and it is absolute: the two
/// runs are compared bit for bit, not to a tolerance. The runs are separate
/// processes, because a determinism claim that holds inside one process says
/// nothing about one that holds across them.
#[test]
fn the_simdgroup_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    if std::env::var(CHILD).is_ok() {
        // This process is a child: run the kernel and print the digest.
        let device = Device::open(KERNELS)?;
        let (out_features, in_features) = SHAPES[3];
        let projection = project(&device, out_features, in_features)?;
        println!("{DIGEST_PREFIX}{}", digest_of(&projection.row));
        return Ok(());
    }

    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_simdgroup_kernel_is_the_same_every_time_it_runs")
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
        "two runs of the simdgroup kernel in two separate processes differ, so the build is not \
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

/// The per-machine selection table routes this device to the
/// simdgroup-per-row kernel.
///
/// The round's claim is that the kernel is behind the committed table, so the
/// table's entry and the device's own architecture and Metal version have to
/// agree. When they do, the comparisons above are testing the path the model
/// would take, and not only the kernel.
///
/// The routing is resolved once, when the device opens, and it is held for
/// the life of the process. The device answers with that plan. The committed
/// tables and the plan agree for a machine the table names; a machine the
/// table does not name is resolved by the fallback, and the tables say nothing
/// about it.
#[test]
fn the_selection_table_routes_this_device_to_the_kernel() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let architecture = device
        .architecture()
        .expect("the device's identity read, so it has an architecture");
    let metal_version = device
        .metal_version()
        .expect("the device's identity read, so it has a Metal version");
    let plan = device.routing();
    assert_eq!(
        device.supports_row_matmul(),
        plan.runs(metal::metallib::ROW_KERNEL_STEM),
        "the device answers that it runs the simdgroup-per-row kernel differently from what the \
         routing plan resolved"
    );
    if metal::metallib::machine_section(architecture.name(), metal_version.name()).is_some() {
        let routed = metal::metallib::device_serves_kernel(
            metal::metallib::ROW_KERNEL_STEM,
            architecture.name(),
            metal_version.name(),
        );
        assert_eq!(
            device.supports_row_matmul(),
            routed,
            "the device answers that it runs the simdgroup-per-row kernel differently from what the \
             selection table says about its architecture {} and its Metal version {}",
            architecture.name(),
            metal_version.name()
        );
    }
    Ok(())
}

/// The tolerance rejects an answer that is wrong by more than it.
///
/// A tolerance that a wrong answer passes is not a tolerance. The comparison
/// here is fed one value that is wrong by a hundred times the tolerance and is
/// shown to fail.
#[test]
fn the_tolerance_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    let largest = reference.iter().fold(0.0f32, |most, v| most.max(v.abs()));
    let mut wrong = reference.clone();
    wrong[0] += 100.0 * TOLERANCE * largest;
    assert!(
        !compare(&reference, &wrong).passed,
        "a value that is wrong by a hundred times the tolerance passed the comparison, so the \
         comparison is not a gate"
    );
}
