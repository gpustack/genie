//! The numerical contract for the tensor-operations affine 4-bit matmul.
//!
//! The shipped simdgroup kernel's contract is in `test_affine4_matrix.rs`.
//! This is the same contract for the tensor kernel, and it differs in one
//! respect that matters: **the operands are half**.
//!
//! The kernel stages the activation and the dequantised weight as half, so
//! the products it forms are the products of half values. The reference is
//! still the one-row kernel, which folds in float32, so the two agree to a
//! tolerance and not bit for bit, and the tolerance is wider than the
//! simdgroup kernel's for exactly that reason.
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
//! **A device without the Metal 4 tensor operations is not exercised.** The
//! kernel needs the M5's matrix units, so the M2 Ultra takes the shipped
//! kernel and this file's tests do not run there. They report that they were
//! skipped rather than passing silently.

use std::io::Write;
use std::process::Command;

use metal::identity::GpuFamily;
use metal::nn::{Device, GpuError, TensorMatmulShape};
use metal::routing::BLOCK_FAMILY;

/// The kernels this test needs: the reference and the kernel under test.
const KERNELS: &[&str] = &[
    "q4_matmul",
    "q4_matmul_tensor",
    "q4_matmul_tensor_bf16",
    "q4_matmul_tensor_m64",
    "q4_matmul_tensor_bf16_m64",
    "q4_matmul_tensor_m32",
    "q4_matmul_tensor_bf16_m32",
    "f32_to_f16",
    "f32_to_i8_g64",
    "bf16_to_i8_g64",
    "swiglu_f32_to_i8_g64",
    "swiglu_bf16_to_i8_g64",
    "mul_sigmoid_to_i8_g64",
    "q4_matmul_tensor_w4a8",
    "q4_matmul_tensor_w4a8_bf16",
    "q4_matmul_tensor_w4a8_m64",
    "q4_matmul_tensor_w4a8_bf16_m64",
    "q4_matmul_tensor_w4a8_m32",
    "q4_matmul_tensor_w4a8_bf16_m32",
    "skinny_f32_to_f16_rowsums",
    "q4_matmul_skinny_f16_r2",
    "q4_matmul_skinny_f16_r2_n2",
    "q4_matmul_skinny_f16_r2_n2_ks4",
];

/// The environment variable that marks the child process of the determinism
/// test.
const CHILD: &str = "GENIE_TENSOR_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "TENSOR-DIGEST ";

/// The largest deviation the tensor kernel may show from the reference,
/// measured against the largest value in the same projection.
///
/// This is the gate. The kernel's operands are half, so its products are the
/// products of half values and its deviation from the float32 reference is
/// wider than the simdgroup kernel's. A half value carries eleven bits of
/// mantissa, so one rounding is about five in ten thousand, and the width's
/// terms add up in the root-sum-square way.
///
/// The bound is scale-free on purpose: the largest value grows with the width
/// and so does the deviation, so a bound against the largest value holds at
/// every width. The measured worst case over the shapes below is 4.1e-4, and
/// this bound is twice that.
const TOLERANCE: f32 = 8.0e-4;

/// The largest relative deviation the tensor kernel may show on a value that
/// is near zero.
///
/// This is the second bound, and it is much wider than the first, because a
/// fold of thousands of terms crosses zero: a value that is a thousandth of
/// the largest has had a thousandth of the largest subtracted from it, and
/// the half rounding survives that subtraction. The bound is here so that the
/// size of the effect is stated rather than hidden: it is a property of the
/// half operands and it is not a defect in the kernel.
///
/// The measured worst case is 6.4e-2 and this bound is a quarter above it.
const NEAR_ZERO_TOLERANCE: f32 = 8.0e-2;

/// The shapes the contract is checked over.
///
/// The first is a short block, the second is the model's own width, and the
/// third is a width that does not divide by the tile's columns, so the
/// short-edge path is exercised.
const SHAPES: [(usize, usize, usize); 3] = [(3, 96, 128), (64, 64, 5120), (64, 32, 64)];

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
    /// The tensor kernel's output.
    tensor: Vec<f32>,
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
    // The half activation the tensor path reads. The kernel converts the
    // float32 block into it and reads it from device memory.
    let padded_rows =
        rows.div_ceil(metal::nn::Q4_TENSOR_ROWS_PER_GROUP) * metal::nn::Q4_TENSOR_ROWS_PER_GROUP;
    let half = device.buffer(padded_rows * in_features * 2)?;
    let encoder = device.encode()?;
    let shape = TensorMatmulShape::new(rows, out_features, in_features)
        .map_err(|error| GpuError::Encode(error.to_string()))?;
    metal::nn::encode_q4_matmul_tensor(
        &encoder,
        shape,
        &x_buffer,
        &half,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    let tensor = out.read_f32()?;

    Ok(Projection { reference, tensor })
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

/// The worst deviation of the tensor kernel from the reference.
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

/// Whether this device runs the tensor kernel at all.
///
/// A device without the Metal 4 tensor operations takes the shipped kernel,
/// so the contract's tests do not apply to it and say so rather than pass
/// quietly.
fn tensor_path_available(device: &Device) -> bool {
    let plan = device.routing();
    checked_tensor_path(
        plan.architecture(),
        plan.metal_version(),
        plan.kernel_for(BLOCK_FAMILY),
        device.supports_tensor_matmul(),
    )
    .unwrap_or_else(|reason| {
        panic!(
            "tensor qualification failed for {}: {reason}; {plan:?}",
            device.name()
        )
    })
}

fn checked_tensor_path(
    architecture: Option<GpuFamily>,
    version: Option<GpuFamily>,
    block: Option<&str>,
    ready: bool,
) -> Result<bool, &'static str> {
    use GpuFamily::{Apple10, Apple8, Metal3, Metal4};
    let expected = match (architecture, version) {
        (Some(Apple10), Some(Metal4)) => true,
        (Some(Apple8), Some(Metal4)) => false,
        (Some(chip), Some(Metal3)) if chip.is_architecture() => false,
        _ => return Err("unknown architecture or Metal capability"),
    };
    let kernel = block.ok_or("missing block projection route")?;
    if (kernel == metal::metallib::TENSOR_KERNEL_STEM) != expected || ready != expected {
        return Err("block route or tensor pipeline disagrees with the device capability");
    }
    Ok(expected)
}

#[test]
fn tensor_qualification_requires_known_facts_and_the_expected_pipeline() {
    use GpuFamily::{Apple10, Apple8, Apple9, Metal3, Metal4};
    let tensor = Some(metal::metallib::TENSOR_KERNEL_STEM);
    let half = Some("nn_linear_half");
    assert_eq!(
        checked_tensor_path(Some(Apple8), Some(Metal4), half, false),
        Ok(false)
    );
    assert_eq!(
        checked_tensor_path(Some(Apple10), Some(Metal3), half, false),
        Ok(false)
    );
    assert_eq!(
        checked_tensor_path(Some(Apple10), Some(Metal4), tensor, true),
        Ok(true)
    );
    for (chip, version, route, ready) in [
        (None, Some(Metal4), half, false),
        (Some(Apple8), None, half, false),
        (Some(Apple9), Some(Metal4), half, false),
        (Some(Apple8), Some(Metal4), None, false),
        (Some(Apple8), Some(Metal4), tensor, false),
        (Some(Apple10), Some(Metal4), half, false),
        (Some(Apple10), Some(Metal4), tensor, false),
    ] {
        assert!(checked_tensor_path(chip, version, route, ready).is_err());
    }
}

/// The tensor kernel agrees with the one-row kernel to the stated tolerance.
#[test]
fn the_tensor_kernel_agrees_with_the_one_row_kernel() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if !tensor_path_available(&device) {
        eprintln!(
            "this device has no Metal 4 tensor operations, so the tensor kernel does not run here"
        );
        return Ok(());
    }
    for (rows, out_features, in_features) in SHAPES {
        let projection = project(&device, rows, out_features, in_features)?;
        let (relative, absolute, scaled) = deviation(&projection.reference, &projection.tensor);
        assert!(
            scaled <= TOLERANCE,
            "the tensor kernel at {rows}x{out_features}x{in_features} differs from the reference by \
             {scaled} of the projection's largest value, which is more than the {TOLERANCE} the \
             tolerance states"
        );
        assert!(
            relative <= NEAR_ZERO_TOLERANCE,
            "the tensor kernel at {rows}x{out_features}x{in_features} differs from the reference by \
             {relative} relative on a value near zero, which is more than the \
             {NEAR_ZERO_TOLERANCE} the tolerance states"
        );
        assert!(absolute >= 0.0, "the deviation is not a number");
    }
    Ok(())
}

/// The tensor kernel is the same every time it runs, across separate
/// processes.
///
/// This is the determinism half of the contract, and it is absolute: the two
/// runs are compared bit for bit, not to a tolerance. The runs are separate
/// processes, because a determinism claim that holds inside one process says
/// nothing about one that holds across them.
#[test]
fn the_tensor_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if std::env::var_os(CHILD).is_some() {
        assert!(
            tensor_path_available(&device),
            "the child lost the parent's tensor capability"
        );
        let (rows, out_features, in_features) = SHAPES[1];
        let projection = project(&device, rows, out_features, in_features)?;
        eprintln!("{DIGEST_PREFIX}{}", digest_of(&projection.tensor));
        return Ok(());
    }
    if !tensor_path_available(&device) {
        // Keep applicability visible even when libtest captures passing tests.
        writeln!(
            std::io::stderr().lock(),
            "tensor determinism: unsupported; device={} children=0; route={:?}",
            device.name(),
            device.routing()
        )
        .expect("write the capability result");
        return Ok(());
    }
    drop(device);

    let exe = std::env::current_exe().expect("the test binary's own path");
    let run = || {
        let output = Command::new(&exe)
            .args([
                "--exact",
                "the_tensor_kernel_is_the_same_every_time_it_runs",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .expect("the child process starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "the tensor child must complete the selected test: {stdout}\n{stderr}"
        );
        let digest =
            child_digest(&stderr).unwrap_or_else(|| panic!("invalid tensor digest: {stderr}"));
        eprintln!("{DIGEST_PREFIX}{digest}");
        digest.to_owned()
    };
    assert_eq!(run(), run(), "independent tensor kernel runs must agree");
    Ok(())
}

fn child_digest(stderr: &str) -> Option<&str> {
    let mut records = stderr
        .lines()
        .filter(|line| line.starts_with("TENSOR-DIGEST"));
    let digest = records.next()?.strip_prefix(DIGEST_PREFIX)?;
    (records.next().is_none()
        && digest.len() == 16
        && digest
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)))
    .then_some(digest)
}

#[test]
fn a_capable_child_must_report_one_complete_digest() {
    let valid = "TENSOR-DIGEST 4298abcdef012345";
    assert_eq!(child_digest(valid), Some("4298abcdef012345"));
    for invalid in [
        "",
        "TENSOR-DIGEST ",
        "TENSOR-DIGEST 0",
        "TENSOR-DIGEST z298abcdef012345",
        "TENSOR-DIGEST 4298ABCDEF012345",
        "TENSOR-DIGEST 4298abcdef012345 extra",
        &format!("{valid}\n{valid}"),
        &format!("{valid}\nTENSOR-DIGEST"),
    ] {
        assert_eq!(child_digest(invalid), None, "{invalid:?}");
    }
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

/// The gate is the chip and the Metal version, and the M2 Ultra is not in it.
///
/// The kernel needs the M5's matrix units. A device that is not routed to it
/// keeps the shipped kernel, and the tables say so. The exclusion is on the
/// Metal version, so it holds whatever chip the M2 Ultra reports.
#[test]
fn the_metal_four_machine_is_the_only_one_the_tensor_kernel_serves() {
    assert!(metal::metallib::device_serves_kernel(
        metal::metallib::TENSOR_KERNEL_STEM,
        "apple10",
        "metal4"
    ));
    for architecture in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
        assert!(
            !metal::metallib::device_serves_kernel(
                metal::metallib::TENSOR_KERNEL_STEM,
                architecture,
                "metal3"
            ),
            "the tensor kernel claims the machine with the architecture {architecture} on Metal 3, \
             and a device without the matrix units would be routed to a kernel it cannot run"
        );
    }
}

/// Scale-free tolerance for dynamic per-64-group W4A8 (`int8 x int8 -> int32`)
/// against exact FP32 reference (`s_x = max|x|/127`, exact FP32 `sum_x`).
const W4A8_TOLERANCE: f32 = 6.0e-3;
const W4A8_BF16_TOLERANCE: f32 = 8.0e-3;

#[test]
fn w4a8_quantizers_and_tensor_matmul_agree_with_fp32_reference() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if !tensor_path_available(&device) {
        eprintln!("skipping W4A8 tensor test on device without Metal 4 tensor operations");
        return Ok(());
    }
    assert!(
        device.supports_w4a8_tensor_matmul(),
        "Apple10 Metal 4 device must compile W4A8 tensor pipelines"
    );

    let guard_val = f32::from_bits(0x4cf1_2345);
    let shapes = [
        (3usize, 96usize, 128usize),
        (32, 129, 256),
        (37, 259, 5120),
        (64, 64, 5120),
        (65, 96, 256),
        (129, 515, 512),
        (295, 128, 256),
    ];

    for &(rows, out_features, in_features) in &shapes {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;

        let x = values(rows * in_features, 501 + rows as u64 + out_features as u64);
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

        let codes = device.buffer(metal::nn::w4a8_codes_bytes(rows, in_features))?;
        let x_scales = device.buffer(metal::nn::w4a8_scales_bytes(rows, in_features))?;
        let guarded = vec![guard_val; (rows + 2) * out_features];
        let out_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded))?;
        let out_bf16 = device.buffer(rows * out_features * 2)?;

        let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
        let enc = device.encode()?;
        metal::nn::encode_q4_matmul_tensor_w4a8(
            &enc,
            shape,
            &x_buf,
            &codes,
            &x_scales,
            &packed_buf,
            &scale_buf,
            &bias_buf,
            &out_buf,
        )?;
        metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
            &enc,
            shape,
            &codes,
            &x_scales,
            &packed_buf,
            &scale_buf,
            &bias_buf,
            &out_bf16,
        )?;
        enc.finish()?;

        let full_out = out_buf.read_f32()?;
        let actual = &full_out[..rows * out_features];
        let tail_guards = &full_out[rows * out_features..];
        assert!(
            tail_guards
                .iter()
                .all(|&v| v.to_bits() == guard_val.to_bits()),
            "q4_matmul_tensor_w4a8 overwrote guard rows at {rows}x{out_features}x{in_features}"
        );

        let (_rel, abs, scaled) = deviation(&reference, actual);
        assert!(
            scaled <= W4A8_TOLERANCE && abs.is_finite(),
            "q4_matmul_tensor_w4a8 at {rows}x{out_features}x{in_features} diverged: \
             scaled={scaled} > {W4A8_TOLERANCE}, abs={abs}"
        );

        let raw_bf16 = out_bf16.read_bytes();
        let actual_bf16: Vec<f32> = raw_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect();
        let (_rel_b, abs_b, scaled_b) = deviation(&reference, &actual_bf16);
        assert!(
            scaled_b <= W4A8_BF16_TOLERANCE && abs_b.is_finite(),
            "q4_matmul_tensor_w4a8_bf16 at {rows}x{out_features}x{in_features} diverged: \
             scaled={scaled_b} > {W4A8_BF16_TOLERANCE}, abs={abs_b}"
        );
    }

    // Verify subnormal/zero group (`m <= 0x1p-100f` -> zero codes & zero scale)
    // and NaN propagation (`NaN` input -> non-finite scale).
    let (rows, cols) = (2usize, 64usize);
    let mut edge_x = vec![0.0f32; rows * cols];
    edge_x[0] = f32::from_bits(1); // subnormal <= 2^-100 -> must code to 0 without overflow
    edge_x[cols + 7] = f32::NAN;
    let edge_buf = device.buffer_from_bytes(&bytes_of_f32(&edge_x))?;
    let edge_codes = device.buffer(metal::nn::w4a8_codes_bytes(rows, cols))?;
    let edge_scales = device.buffer(metal::nn::w4a8_scales_bytes(rows, cols))?;
    let enc = device.encode()?;
    metal::nn::encode_f32_to_i8_g64(&enc, rows, cols, &edge_buf, &edge_codes, &edge_scales)?;
    enc.finish()?;
    let c_bytes = edge_codes.read_bytes();
    assert!(
        c_bytes[..cols].iter().all(|&b| b == 0),
        "subnormal group must quantize to all-zero codes"
    );
    let sc_vals = edge_scales.read_f32()?;
    assert_eq!(sc_vals[0], 0.0, "subnormal group scale must be 0.0");
    assert!(sc_vals[2].is_nan(), "NaN group scale must propagate NaN");

    Ok(())
}

#[test]
fn w4a8_benchmark_tflops_m1024_n17408_k5120() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if !tensor_path_available(&device) {
        eprintln!("skipping W4A8 TFLOPS benchmark on device without Metal 4 tensor operations");
        return Ok(());
    }

    let (m, n, k) = (1024usize, 17408usize, 5120usize);
    let (packed, scales, biases) = weight(n, k);
    let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x = values(m * k, 777);
    let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
    let half_buf = device.buffer(metal::nn::q4_tensor_padded_rows(m) * k * 2)?;
    let codes_buf = device.buffer(metal::nn::w4a8_codes_bytes(m, k))?;
    let x_scales_buf = device.buffer(metal::nn::w4a8_scales_bytes(m, k))?;
    let out_buf = device.buffer(m * n * 4)?;
    let shape = TensorMatmulShape::new(m, n, k)?;

    // Pre-convert activations once so we can measure both pure matmul TFLOPS
    // and end-to-end quantize+matmul TFLOPS.
    {
        let enc = device.encode()?;
        metal::nn::encode_f32_to_f16(&enc, &x_buf, &half_buf, m, k)?;
        metal::nn::encode_f32_to_i8_g64(&enc, m, k, &x_buf, &codes_buf, &x_scales_buf)?;
        enc.finish()?;
    }

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let iters = 16usize;

    // Ramp GPU DVFS from idle P-state to sustained boost clock before timing.
    {
        let enc = device.encode()?;
        for _ in 0..24 {
            metal::nn::encode_q4_matmul_tensor_f16(
                &enc,
                shape,
                &half_buf,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_buf,
            )?;
        }
        enc.finish()?;
    }

    // 1. Baseline FP16 `q4_matmul_tensor`
    {
        let enc = device.encode()?;
        metal::nn::encode_q4_matmul_tensor_f16(
            &enc,
            shape,
            &half_buf,
            &packed_buf,
            &scale_buf,
            &bias_buf,
            &out_buf,
        )?;
        enc.finish()?;
    }
    let t0 = std::time::Instant::now();
    {
        let enc = device.encode()?;
        for _ in 0..iters {
            metal::nn::encode_q4_matmul_tensor_f16(
                &enc,
                shape,
                &half_buf,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_buf,
            )?;
        }
        enc.finish()?;
    }
    let fp16_sec = t0.elapsed().as_secs_f64() / (iters as f64);
    let fp16_tflops = (flops / fp16_sec) / 1.0e12;

    // 2. W4A8 `128x32` (`q4_matmul_tensor_w4a8`)
    {
        let enc = device.encode()?;
        metal::nn::encode_q4_matmul_tensor_w4a8_i8(
            &enc,
            shape,
            &codes_buf,
            &x_scales_buf,
            &packed_buf,
            &scale_buf,
            &bias_buf,
            &out_buf,
        )?;
        enc.finish()?;
    }
    let t1 = std::time::Instant::now();
    {
        let enc = device.encode()?;
        for _ in 0..iters {
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                &enc,
                shape,
                &codes_buf,
                &x_scales_buf,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_buf,
            )?;
        }
        enc.finish()?;
    }
    let w4a8_sec = t1.elapsed().as_secs_f64() / (iters as f64);
    let w4a8_tflops = (flops / w4a8_sec) / 1.0e12;

    // 3. End-to-end `f32_to_i8_g64 + q4_matmul_tensor_w4a8`
    let t2 = std::time::Instant::now();
    {
        let enc = device.encode()?;
        for _ in 0..iters {
            metal::nn::encode_q4_matmul_tensor_w4a8(
                &enc,
                shape,
                &x_buf,
                &codes_buf,
                &x_scales_buf,
                &packed_buf,
                &scale_buf,
                &bias_buf,
                &out_buf,
            )?;
        }
        enc.finish()?;
    }
    let w4a8_e2e_sec = t2.elapsed().as_secs_f64() / (iters as f64);
    let w4a8_e2e_tflops = (flops / w4a8_e2e_sec) / 1.0e12;

    eprintln!(
        "M={m} N={n} K={k} ({}):\n  fp16_tensor     : {fp16_tflops:6.2} TFLOPS ({:.3} ms)\n  w4a8_tensor     : {w4a8_tflops:6.2} TFLOPS ({:.3} ms, {:.2}x)\n  w4a8_e2e        : {w4a8_e2e_tflops:6.2} TFLOPS ({:.3} ms, {:.2}x)",
        device.name(),
        fp16_sec * 1e3,
        w4a8_sec * 1e3,
        w4a8_tflops / fp16_tflops,
        w4a8_e2e_sec * 1e3,
        w4a8_e2e_tflops / fp16_tflops,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn reference_fold_strided(
    x: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    rows: usize,
    out_features: usize,
    in_features: usize,
    weight_in: usize,
) -> Vec<f32> {
    let w_in = if weight_in == 0 {
        in_features
    } else {
        weight_in
    };
    let mut out = vec![0.0f32; rows * out_features];
    for row in 0..rows {
        for col in 0..out_features {
            let mut total = 0.0f32;
            for group in 0..in_features / 64 {
                let scale = f32::from_bits((scales[col * (w_in / 64) + group] as u32) << 16);
                let bias = f32::from_bits((biases[col * (w_in / 64) + group] as u32) << 16);
                for item in 0..64 {
                    let j = group * 64 + item;
                    let word = packed[col * (w_in / 8) + group * 8 + item / 8];
                    let nibble = ((word >> ((item % 8) * 4)) & 0xF) as f32;
                    total += x[row * in_features + j] * (nibble * scale + bias);
                }
            }
            out[row * out_features + col] = total;
        }
    }
    out
}

#[test]
fn m32_fp16_and_bf16_agree_with_fp32_reference_within_contract() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if !tensor_path_available(&device) {
        eprintln!("skipping m32 tensor parity test on device without Metal 4 tensor operations");
        return Ok(());
    }

    // Small-scale weights matching realistic LLM layer distributions (`max_abs <= 2e-2`),
    // plus unaligned M, unaligned N, guard rows, and `weight_in > in_features`.
    let guard_f32 = f32::from_bits(0x4cb1_9876);
    let guard_bf16: u16 = 0x4cb1;
    let cases = [
        (1usize, 97usize, 256usize, 0usize),
        (9, 131, 512, 0),
        (16, 256, 1024, 0),
        (17, 259, 512, 640),
        (24, 384, 1024, 0),
        (31, 515, 512, 0),
        (32, 256, 2048, 0),
    ];

    for &(rows, out_features, in_features, weight_in) in &cases {
        let w_in = if weight_in == 0 {
            in_features
        } else {
            weight_in
        };
        let (packed, raw_scales, raw_biases) = weight(out_features, w_in);
        // Scale weights by 0.005 so projection outputs sit in `[-1.5, 1.5]` where 1 BF16 ULP <= 0.0156.
        let scales: Vec<u16> = raw_scales
            .iter()
            .map(|&s| bf16(f32::from_bits(u32::from(s) << 16) * 0.005))
            .collect();
        let biases: Vec<u16> = raw_biases
            .iter()
            .map(|&b| bf16(f32::from_bits(u32::from(b) << 16) * 0.005))
            .collect();

        let packed_buf = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buf = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buf = device.buffer_from_bytes(&bytes_of_u16(&biases))?;

        let x = values(rows * in_features, 9100 + rows as u64 + out_features as u64);
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let reference = reference_fold_strided(
            &x,
            &packed,
            &scales,
            &biases,
            rows,
            out_features,
            in_features,
            weight_in,
        );

        let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
        let half_buf = device.buffer(padded_rows * in_features * 2)?;
        let out_f32 =
            device.buffer_from_bytes(&bytes_of_f32(&vec![guard_f32; (rows + 2) * out_features]))?;
        let out_bf16 = device
            .buffer_from_bytes(&bytes_of_u16(&vec![guard_bf16; (rows + 2) * out_features]))?;

        let shape =
            TensorMatmulShape::new_with_weight_in(rows, out_features, in_features, weight_in)?;
        let enc = device.encode()?;
        metal::nn::encode_f32_to_f16(&enc, &x_buf, &half_buf, rows, in_features)?;
        metal::nn::encode_q4_matmul_tensor_f16(
            &enc,
            shape,
            &half_buf,
            &packed_buf,
            &scale_buf,
            &bias_buf,
            &out_f32,
        )?;
        metal::nn::encode_q4_matmul_tensor_f16_bf16_out(
            &enc,
            shape,
            &half_buf,
            &packed_buf,
            &scale_buf,
            &bias_buf,
            &out_bf16,
        )?;
        enc.finish()?;

        let got_f32_all = out_f32.read_f32()?;
        assert!(
            got_f32_all[rows * out_features..]
                .iter()
                .all(|&v| v.to_bits() == guard_f32.to_bits()),
            "q4_matmul_tensor_m32 overwrote guard rows at {rows}x{out_features}x{in_features}"
        );
        let (_rel, abs_f32, scaled_f32) =
            deviation(&reference, &got_f32_all[..rows * out_features]);
        assert!(
            abs_f32 <= 2.0e-2 && scaled_f32 <= TOLERANCE,
            "q4_matmul_tensor_m32 parity failed at {rows}x{out_features}x{in_features} (w_in={w_in}): \
             max_abs={abs_f32:.4e} (limit 2e-2), scaled={scaled_f32:.4e}"
        );

        let raw_b = out_bf16.read_bytes();
        let got_u16: Vec<u16> = raw_b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        assert!(
            got_u16[rows * out_features..]
                .iter()
                .all(|&v| v == guard_bf16),
            "q4_matmul_tensor_bf16_m32 overwrote guard rows at {rows}x{out_features}x{in_features}"
        );
        let ref_bf16: Vec<f32> = reference
            .iter()
            .map(|&v| {
                let bits = v.to_bits();
                let rne = (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000;
                f32::from_bits(rne)
            })
            .collect();
        let got_bf16: Vec<f32> = got_u16[..rows * out_features]
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .collect();
        let (_rel_b, abs_bf16, _scaled_b) = deviation(&ref_bf16, &got_bf16);
        assert!(
            abs_bf16 <= 2.0e-2,
            "q4_matmul_tensor_bf16_m32 parity failed at {rows}x{out_features}x{in_features}: \
             max_abs={abs_bf16:.4e} > 2e-2"
        );
    }
    Ok(())
}

fn fast_tiled_q4_buffers(
    device: &Device,
    out_features: usize,
    in_features: usize,
) -> Result<(metal::nn::Buffer, metal::nn::Buffer, metal::nn::Buffer), GpuError> {
    let pat_rows = out_features.min(64);
    let (pat_p, pat_s, pat_b) = weight(pat_rows, in_features);
    let row_p_bytes = bytes_of_u32(&pat_p);
    let row_s_bytes = bytes_of_u16(&pat_s);
    let row_b_bytes = bytes_of_u16(&pat_b);
    let p_stride = (in_features / 8) * 4;
    let sb_stride = (in_features / 64) * 2;

    let mut full_p = Vec::with_capacity(out_features * p_stride);
    let mut full_s = Vec::with_capacity(out_features * sb_stride);
    let mut full_b = Vec::with_capacity(out_features * sb_stride);
    for r in 0..out_features {
        let sr = r % pat_rows;
        full_p.extend_from_slice(&row_p_bytes[sr * p_stride..(sr + 1) * p_stride]);
        full_s.extend_from_slice(&row_s_bytes[sr * sb_stride..(sr + 1) * sb_stride]);
        full_b.extend_from_slice(&row_b_bytes[sr * sb_stride..(sr + 1) * sb_stride]);
    }
    Ok((
        device.buffer_from_bytes(&full_p)?,
        device.buffer_from_bytes(&full_s)?,
        device.buffer_from_bytes(&full_b)?,
    ))
}

#[test]
fn m32_benchmark_qwen38_27b_shapes_gbps() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    if !tensor_path_available(&device) {
        eprintln!("skipping m32 bandwidth benchmark on device without Metal 4 tensor operations");
        return Ok(());
    }

    let shapes = [
        ("attn_o / qkv_5k", 5120usize, 5120usize),
        ("mlp_up_17k", 17408, 5120),
        ("mlp_gate_up_34k", 34816, 5120),
        ("mlp_down_17k_in", 5120, 17408),
        ("lm_head_248k", 248320, 5120),
    ];

    // Ramp M5 Max GPU DVFS from idle P-state to sustained boost clock before timing the first shape.
    {
        let (pw, sw, bw) = fast_tiled_q4_buffers(&device, 17408, 5120)?;
        let hw = device.buffer(64 * 5120 * 2)?;
        let ow = device.buffer(32 * 17408 * 4)?;
        let wshape = TensorMatmulShape::new(32, 17408, 5120)?;
        let enc = device.encode()?;
        for _ in 0..64 {
            metal::nn::encode_q4_matmul_tensor_f16(&enc, wshape, &hw, &pw, &sw, &bw, &ow)?;
        }
        enc.finish()?;
    }

    eprintln!(
        "\nApple10 q4_matmul_tensor_m32 bandwidth sweep ({}):",
        device.name()
    );
    for &(name, n, k) in &shapes {
        let (packed_buf, scale_buf, bias_buf) = fast_tiled_q4_buffers(&device, n, k)?;
        let max_m = 32usize;
        let x = values(max_m * k, 4242);
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let half_buf = device.buffer(metal::nn::q4_tensor_padded_rows(max_m) * k * 2)?;
        let out_buf = device.buffer(max_m * n * 4)?;

        {
            let enc = device.encode()?;
            metal::nn::encode_f32_to_f16(&enc, &x_buf, &half_buf, max_m, k)?;
            let warm_shape = TensorMatmulShape::new(32, n, k)?;
            for _ in 0..8 {
                metal::nn::encode_q4_matmul_tensor_f16(
                    &enc,
                    warm_shape,
                    &half_buf,
                    &packed_buf,
                    &scale_buf,
                    &bias_buf,
                    &out_buf,
                )?;
            }
            enc.finish()?;
        }

        let w_bytes = (n as f64) * (k as f64) * 0.5625;
        let iters = if n >= 100_000 { 12usize } else { 24usize };

        for &m in &[16usize, 24, 32] {
            let shape = TensorMatmulShape::new(m, n, k)?;
            let bytes_total = w_bytes + ((m * k * 2 + m * n * 4) as f64);
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

            let t0 = std::time::Instant::now();
            {
                let enc = device.encode()?;
                for _ in 0..iters {
                    metal::nn::encode_q4_matmul_tensor_f16(
                        &enc,
                        shape,
                        &half_buf,
                        &packed_buf,
                        &scale_buf,
                        &bias_buf,
                        &out_buf,
                    )?;
                }
                enc.finish()?;
            }
            let sec = t0.elapsed().as_secs_f64() / (iters as f64);
            let gbps = (bytes_total / sec) / 1.0e9;
            let tflops = (flops / sec) / 1.0e12;

            if m == 16 {
                // Also measure `q4_matmul_skinny_f16` (ks4 vs non-ks4) at M=16 for Candidate C routing check!
                let row_sums = device.buffer(metal::nn::skinny_row_sums_bytes(k))?;
                let ks4_part = device.buffer(4 * m * n * 4)?;
                {
                    let enc = device.encode()?;
                    metal::nn::encode_skinny_f32_to_f16_rowsums(
                        &enc, m, k, &x_buf, &half_buf, &row_sums,
                    )?;
                    enc.finish()?;
                }
                let ts = std::time::Instant::now();
                {
                    let enc = device.encode()?;
                    for _ in 0..iters {
                        if n < 100_000 {
                            metal::nn::encode_q4_matmul_skinny_f16_ks4(
                                &enc,
                                m,
                                n,
                                k,
                                &half_buf,
                                &row_sums,
                                &packed_buf,
                                &scale_buf,
                                &bias_buf,
                                &ks4_part,
                            )?;
                        } else {
                            metal::nn::encode_q4_matmul_skinny_f16(
                                &enc,
                                m,
                                n,
                                k,
                                &half_buf,
                                &row_sums,
                                &packed_buf,
                                &scale_buf,
                                &bias_buf,
                                &out_buf,
                            )?;
                        }
                    }
                    enc.finish()?;
                }
                let sk_sec = ts.elapsed().as_secs_f64() / (iters as f64);
                let sk_gbps = (bytes_total / sk_sec) / 1.0e9;
                eprintln!(
                    "  {name:16} ({n:6}x{k:5}) M={m:2}: m32={:6.3} ms ({gbps:6.1} GB/s, {tflops:5.2} TF) | skinny_f16={:6.3} ms ({sk_gbps:6.1} GB/s)",
                    sec * 1e3,
                    sk_sec * 1e3,
                );
            } else {
                eprintln!(
                    "  {name:16} ({n:6}x{k:5}) M={m:2}: m32={:6.3} ms ({gbps:6.1} GB/s, {tflops:5.2} TF)",
                    sec * 1e3,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn q4_f16_fused_and_splitk_parity_and_sweep() -> Result<(), GpuError> {
    let mut kernels: Vec<&str> = KERNELS.to_vec();
    kernels.extend_from_slice(metal::nn::Q4_F16_FUSED_KERNELS);
    let device = Device::open(&kernels)?;
    if !tensor_path_available(&device) {
        return Ok(());
    }

    // 1. Numerical parity across aligned + tail rows & cols + all epilogues + split-K
    let cases = [
        (8usize, 48usize, 256usize),
        (13, 192, 256),
        (16, 128, 256),
        (27, 136, 256),
        (32, 192, 256),
        (41, 128, 256),
        (57, 136, 256),
        (64, 192, 256),
        (75, 136, 256),
        (117, 192, 256),
        (128, 128, 256),
        (135, 136, 256),
        (257, 192, 256),
    ];

    let read_u16_vec = |buf: &metal::nn::Buffer| -> Result<Vec<u16>, GpuError> {
        let bytes = buf.read_bytes();
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect())
    };

    for &(rows, n, k) in &cases {
        let x = values(rows * k, (1000 + rows * 7) as u64);
        let (p1, s1, b1) = weight(n, k);
        let (mut p2, s2, b2) = weight(n, k);
        for v in &mut p2 {
            *v = v.rotate_left(7) ^ 0xA5A5_5A5A;
        }

        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let padded = metal::nn::q4_tensor_padded_rows(rows);
        let half_buf = device.buffer(padded * k * 2)?;
        let p1_buf = device.buffer_from_bytes(&bytes_of_u32(&p1))?;
        let s1_buf = device.buffer_from_bytes(&bytes_of_u16(&s1))?;
        let b1_buf = device.buffer_from_bytes(&bytes_of_u16(&b1))?;
        let p2_buf = device.buffer_from_bytes(&bytes_of_u32(&p2))?;
        let s2_buf = device.buffer_from_bytes(&bytes_of_u16(&s2))?;
        let b2_buf = device.buffer_from_bytes(&bytes_of_u16(&b2))?;

        let ref_out = device.buffer(rows * n * 4)?;
        let fused_out = device.buffer(rows * n * 4)?;
        let bf16_out = device.buffer(rows * n * 2)?;
        let init_res = values(rows * n, (7777 + rows) as u64);
        let res_out = device.buffer_from_bytes(&bytes_of_f32(&init_res))?;
        let swiglu_out = device.buffer(padded * n * 2)?;
        let swiglu_ref_up = device.buffer(rows * n * 4)?;

        let shape = TensorMatmulShape::new(rows, n, k)?;
        let enc = device.encode()?;
        metal::nn::encode_f32_to_f16(&enc, &x_buf, &half_buf, rows, k)?;
        metal::nn::encode_q4_matmul_tensor_f16(
            &enc, shape, &half_buf, &p1_buf, &s1_buf, &b1_buf, &ref_out,
        )?;
        metal::nn::encode_q4_f16_fused(
            &enc, shape, &half_buf, &p1_buf, &s1_buf, &b1_buf, &fused_out,
        )?;
        metal::nn::encode_q4_f16_fused_bf16(
            &enc, shape, &half_buf, &p1_buf, &s1_buf, &b1_buf, &bf16_out,
        )?;
        metal::nn::encode_q4_f16_fused_residual(
            &enc, shape, &half_buf, &p1_buf, &s1_buf, &b1_buf, &res_out,
        )?;
        metal::nn::encode_q4_matmul_tensor_f16(
            &enc,
            shape,
            &half_buf,
            &p2_buf,
            &s2_buf,
            &b2_buf,
            &swiglu_ref_up,
        )?;
        metal::nn::encode_q4_f16_fused_up_swiglu(
            &enc,
            shape,
            &half_buf,
            &p2_buf,
            &s2_buf,
            &b2_buf,
            &bf16_out,
            &swiglu_out,
        )?;
        enc.finish()?;

        let r_ref = ref_out.read_f32()?;
        let r_fused = fused_out.read_f32()?;
        let r_res = res_out.read_f32()?;
        let r_up_ref = swiglu_ref_up.read_f32()?;
        let r_bf16 = read_u16_vec(&bf16_out)?;
        let r_swiglu = read_u16_vec(&swiglu_out)?;

        let mut max_err = 0.0f32;
        let mut max_res_err = 0.0f32;
        let mut max_sw_rel = 0.0f32;
        for i in 0..(rows * n) {
            max_err = max_err.max((r_ref[i] - r_fused[i]).abs());
            max_res_err = max_res_err.max(((init_res[i] + r_ref[i]) - r_res[i]).abs());
            let g_bf = f32::from_bits((r_bf16[i] as u32) << 16);
            let want_sw = ((g_bf / (1.0 + (-g_bf).exp())) * r_up_ref[i]).clamp(-65504.0, 65504.0);
            let got_sw = f16_bits_to_f32(r_swiglu[i]);
            max_sw_rel = max_sw_rel.max((want_sw - got_sw).abs() / want_sw.abs().max(1.0));
        }
        assert!(
            max_err < 2e-2,
            "q4_f16_fused mismatch at {rows}x{n}x{k}: {max_err}"
        );
        assert!(
            max_res_err < 2e-2,
            "q4_f16_fused_residual mismatch at {rows}x{n}x{k}: {max_res_err}"
        );
        assert!(
            max_sw_rel < 5e-3,
            "q4_f16_fused_up_swiglu mismatch at {rows}x{n}x{k}: {max_sw_rel}"
        );

        if rows <= 64 {
            // Test zero-SRAM m32 multi-row & BN=32 & split-K (splits=4) + residual split-K (run twice to verify counter reset!)
            let bn32_out = device.buffer(rows * n * 4)?;
            let sk_out = device.buffer(rows * n * 4)?;
            let sk_res_out = device.buffer_from_bytes(&bytes_of_f32(&init_res))?;
            let partials = device.buffer(4 * rows * n * 4)?;
            let counters = device.buffer(n.div_ceil(32) * 4 * 4)?;
            let enc = device.encode()?;
            metal::nn::encode_q4_matmul_tensor_m32_bn(
                &enc, shape, 32, &half_buf, &p1_buf, &s1_buf, &b1_buf, &bn32_out,
            )?;
            metal::nn::encode_q4_matmul_tensor_m32_splitk(
                &enc, shape, 32, 4, false, &half_buf, &p1_buf, &s1_buf, &b1_buf, &sk_out,
                &partials, &counters,
            )?;
            metal::nn::encode_q4_matmul_tensor_m32_splitk(
                &enc,
                shape,
                32,
                4,
                true,
                &half_buf,
                &p1_buf,
                &s1_buf,
                &b1_buf,
                &sk_res_out,
                &partials,
                &counters,
            )?;
            enc.finish()?;
            let r_bn32 = bn32_out.read_f32()?;
            let r_sk = sk_out.read_f32()?;
            let r_sk_res = sk_res_out.read_f32()?;
            let e_bn32 = r_ref
                .iter()
                .zip(r_bn32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let e_sk = r_ref
                .iter()
                .zip(r_sk.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let e_skr = r_ref
                .iter()
                .zip(init_res.iter())
                .zip(r_sk_res.iter())
                .map(|((a, r), g)| (a + r - g).abs())
                .fold(0.0f32, f32::max);
            assert!(
                e_bn32 < 2e-2,
                "m32 bn32 mismatch at {rows}x{n}x{k}: {e_bn32}"
            );
            assert!(e_sk < 2e-2, "m32 splitk mismatch at {rows}x{n}x{k}: {e_sk}");
            assert!(
                e_skr < 2e-2,
                "m32 splitk residual mismatch at {rows}x{n}x{k}: {e_skr}"
            );
        }
    }

    // 2. M5 Max throughput sweep with DVFS ramp
    {
        let (pw, sw, bw) = fast_tiled_q4_buffers(&device, 17408, 5120)?;
        let hw = device.buffer(128 * 5120 * 2)?;
        let ow = device.buffer(128 * 17408 * 4)?;
        let wshape = TensorMatmulShape::new(128, 17408, 5120)?;
        let enc = device.encode()?;
        for _ in 0..32 {
            metal::nn::encode_q4_matmul_tensor_f16(&enc, wshape, &hw, &pw, &sw, &bw, &ow)?;
        }
        enc.finish()?;
    }

    let shapes = [
        ("in_proj_a", 48usize, 5120usize),
        ("kv_1k", 1024, 5120),
        ("o_proj_5k", 5120, 5120),
        ("mlp_up_17k", 17408, 5120),
        ("mlp_down", 5120, 17408),
    ];
    let ms = [16usize, 32, 48, 57, 64, 75, 117, 1024, 1110];
    let partials = device.buffer(16 * 64 * 17408 * 4)?;
    let counters = device.buffer(17408usize.div_ceil(32) * 8 * 4)?;
    eprintln!("\n=== M5 Max Q4G64 Sweep (old vs m32_bn32 vs splitk vs staged vs prefill_sg1 vs prefill_tg4) ===");
    for &(name, n, k) in &shapes {
        let (pw, sw, bw) = fast_tiled_q4_buffers(&device, n, k)?;
        let max_m = 1110usize;
        let half_buf = device.buffer(metal::nn::q4_tensor_padded_rows(max_m) * k * 2)?;
        let out_buf = device.buffer(max_m * n * 4)?;
        let iters = if n >= 17000 { 16usize } else { 24usize };
        for &m in &ms {
            let shape = TensorMatmulShape::new(m, n, k)?;
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let run_bench = |mode: u8, splits: usize| -> Result<f64, GpuError> {
                let enc = device.encode()?;
                for _ in 0..4 {
                    match mode {
                        0 => metal::nn::encode_q4_matmul_tensor_f16(
                            &enc, shape, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        1 => metal::nn::encode_q4_f16_fused(
                            &enc, shape, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        2 => metal::nn::encode_q4_matmul_tensor_m32_bn(
                            &enc, shape, 32, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        3 => metal::nn::encode_q4_matmul_tensor_m32_splitk(
                            &enc, shape, 32, splits, false, &half_buf, &pw, &sw, &bw, &out_buf,
                            &partials, &counters,
                        )?,
                        4 => metal::nn::encode_q4_matmul_tensor_m32_bn(
                            &enc, shape, 64, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        _ => metal::nn::encode_q4_f16_fused(
                            &enc, shape, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                    }
                }
                enc.finish()?;
                let t0 = std::time::Instant::now();
                let enc = device.encode()?;
                for _ in 0..iters {
                    match mode {
                        0 => metal::nn::encode_q4_matmul_tensor_f16(
                            &enc, shape, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        1 => metal::nn::encode_q4_f16_fused(
                            &enc, shape, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        2 => metal::nn::encode_q4_matmul_tensor_m32_bn(
                            &enc, shape, 32, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        3 => metal::nn::encode_q4_matmul_tensor_m32_splitk(
                            &enc, shape, 32, splits, false, &half_buf, &pw, &sw, &bw, &out_buf,
                            &partials, &counters,
                        )?,
                        4 => metal::nn::encode_q4_matmul_tensor_m32_bn(
                            &enc, shape, 64, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                        5 => {
                            enc.bind(0, &half_buf);
                            enc.bind(1, &pw);
                            enc.bind(2, &sw);
                            enc.bind(3, &bw);
                            enc.bind(4, &out_buf);
                            enc.set_u32x4(5, shape.config());
                            enc.dispatch_threadgroups(
                                metal::nn::Q4_F16_PREFILL_M128_KERNEL,
                                n.div_ceil(64),
                                m.div_ceil(128),
                                128,
                            )?;
                        }
                        _ => metal::nn::encode_q4_f16_fused(
                            &enc, shape, &half_buf, &pw, &sw, &bw, &out_buf,
                        )?,
                    }
                }
                enc.finish()?;
                Ok(t0.elapsed().as_secs_f64() / (iters as f64))
            };
            let t_old = run_bench(0, 1)?;
            if m <= 64 {
                let splits = if n <= 64 { 16 } else { 4 };
                let t_m32_64 = run_bench(4, 1)?;
                let t_m32_32 = run_bench(2, 1)?;
                let t_sk = run_bench(3, splits)?;
                let t_fused = if m > 32 { run_bench(1, 1)? } else { t_m32_64 };
                let best = t_m32_64.min(t_m32_32).min(t_sk).min(t_fused);
                eprintln!(
                    "  {name:10} ({n:5}x{k:5}) M={m:4}: fused={:6.3}ms | m32_64={:6.3}ms | m32_32={:6.3}ms | sk{splits:02}={:6.3}ms | best={:6.3}ms ({:5.1}TF)",
                    t_old * 1e3, t_m32_64 * 1e3, t_m32_32 * 1e3, t_sk * 1e3,
                    best * 1e3, (flops / best) / 1e12,
                );
            } else {
                let t_fused = run_bench(1, 1)?;
                let t_m128 = run_bench(5, 1)?;
                let best = t_fused.min(t_m128);
                eprintln!(
                    "  {name:10} ({n:5}x{k:5}) M={m:4}: fused={:6.3}ms | m128_db={:6.3}ms ({:5.1}TF)",
                    t_fused * 1e3, t_m128 * 1e3, (flops / best) / 1e12,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn attention_prefill_tensor_paged_bf16_parity_and_bench() -> Result<(), GpuError> {
    let mut kernels: Vec<&str> = vec!["attention_prefill_mma_paged_bf16"];
    kernels.extend_from_slice(metal::nn::PAGED_PREFILL_TENSOR_BF16_KERNELS);
    let device = Device::open(&kernels)?;
    if device
        .max_threads_per_threadgroup("attention_prefill_tensor_paged_bf16_d256_bq16")
        .is_none()
    {
        return Ok(());
    }

    // Parity tests across D=128 & D=256, offset=0 & offset>0, aligned & tail tokens, BQ=16 & BQ=32.
    let cases = [
        (37usize, 0usize, 8usize, 2usize, 128usize),
        (64, 45, 8, 2, 128),
        (19, 0, 24, 4, 256),
        (75, 113, 24, 4, 256),
        (117, 1088, 24, 4, 256),
    ];
    for &(tokens, offset, qheads, kheads, head_dim) in &cases {
        let total_kv = offset + tokens;
        let page_size = 32usize;
        let num_pages = total_kv.div_ceil(page_size);
        let layout = metal::kv_pool::KvPoolLayout::new(
            metal::kv_pool::KvFormat::Bf16,
            1,
            page_size,
            kheads,
            head_dim,
        )?;
        let q = values(tokens * qheads * head_dim, (101 + tokens) as u64);
        let pool_bytes = num_pages * layout.slot_bytes();
        let mut pool_host = vec![0u8; pool_bytes];
        // Fill physical pages with reversed mapping to test non-trivial page_table indirection.
        let page_table: Vec<u32> = (0..num_pages).rev().map(|p| p as u32).collect();
        let kv_vals = values(total_kv * kheads * head_dim * 2, (999 + total_kv) as u64);
        for t in 0..total_kv {
            let phys = page_table[t / page_size] as usize;
            let in_page = t % page_size;
            let slot_base = phys * layout.slot_bytes();
            for h in 0..kheads {
                let row_off = (in_page * kheads + h) * head_dim * 2;
                let k_dst = slot_base + layout.k_offset(0) as usize + row_off;
                let v_dst = slot_base + layout.v_offset(0) as usize + row_off;
                for d in 0..head_dim {
                    let k_idx = ((t * kheads + h) * head_dim + d) * 2;
                    let kb = bf16(kv_vals[k_idx] * 0.25);
                    let vb = bf16(kv_vals[k_idx + 1] * 0.25);
                    pool_host[k_dst + d * 2..k_dst + d * 2 + 2].copy_from_slice(&kb.to_le_bytes());
                    pool_host[v_dst + d * 2..v_dst + d * 2 + 2].copy_from_slice(&vb.to_le_bytes());
                }
            }
        }
        let q_buf = device.buffer_from_bytes(&bytes_of_f32(&q))?;
        let pool_buf = device.buffer_from_bytes(&pool_host)?;
        let pt_buf = device.buffer_from_bytes(&bytes_of_u32(&page_table))?;
        let ref_out = device.buffer(tokens * qheads * head_dim * 4)?;
        let out_16 = device.buffer(tokens * qheads * head_dim * 4)?;

        let shape = metal::nn::AttentionShape::new(
            tokens,
            qheads,
            head_dim,
            kheads,
            offset,
            total_kv,
            (head_dim as f32).powf(-0.5),
        )?;
        let enc = device.encode()?;
        metal::nn::encode_attention_prefill_mma_paged(
            &enc, layout, 0, shape, &q_buf, &pool_buf, &pt_buf, &ref_out,
        )?;
        metal::nn::encode_attention_prefill_tensor_paged_bf16(
            &enc, layout, 0, shape, &q_buf, &pool_buf, &pt_buf, &out_16,
        )?;
        enc.finish()?;

        let r_ref = ref_out.read_f32()?;
        let r_16 = out_16.read_f32()?;
        let err16 = r_ref
            .iter()
            .zip(r_16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err16 < 1.5e-2,
            "tensor paged attn bq16 mismatch ({tokens},{offset},{head_dim}): {err16}"
        );
    }

    // Benchmark Qwen3.8-27B shapes: 16 layers x (1110@0, 117@1088, 1024@2048)
    eprintln!("\n=== M5 Max Paged BF16 Prefill Attention (HD=256, 24Q/4KV, 16 layers) ===");
    for &(label, tokens, offset) in &[
        ("VLM_Cold_1110", 1110usize, 0usize),
        ("VLM_T2_117@1088", 117, 1088),
        ("Prefill_1024@2048", 1024, 2048),
    ] {
        let total_kv = offset + tokens;
        let num_pages = total_kv.div_ceil(32);
        let layout =
            metal::kv_pool::KvPoolLayout::new(metal::kv_pool::KvFormat::Bf16, 1, 32, 4, 256)?;
        let page_table: Vec<u32> = (0..num_pages as u32).collect();
        let q_buf = device.buffer(tokens * 24 * 256 * 4)?;
        let pool_buf = device.buffer(num_pages * layout.slot_bytes())?;
        let pt_buf = device.buffer_from_bytes(&bytes_of_u32(&page_table))?;
        let out_buf = device.buffer(tokens * 24 * 256 * 4)?;
        let shape = metal::nn::AttentionShape::new(
            tokens,
            24,
            256,
            4,
            offset,
            total_kv,
            256.0f32.powf(-0.5),
        )?;
        let run = |mode: u8| -> Result<f64, GpuError> {
            let enc = device.encode()?;
            for _ in 0..4 {
                if mode == 0 {
                    metal::nn::encode_attention_prefill_mma_paged(
                        &enc, layout, 0, shape, &q_buf, &pool_buf, &pt_buf, &out_buf,
                    )?;
                } else {
                    metal::nn::encode_attention_prefill_tensor_paged_bf16(
                        &enc, layout, 0, shape, &q_buf, &pool_buf, &pt_buf, &out_buf,
                    )?;
                }
            }
            enc.finish()?;
            let t0 = std::time::Instant::now();
            let enc = device.encode()?;
            for _ in 0..16 {
                if mode == 0 {
                    metal::nn::encode_attention_prefill_mma_paged(
                        &enc, layout, 0, shape, &q_buf, &pool_buf, &pt_buf, &out_buf,
                    )?;
                } else {
                    metal::nn::encode_attention_prefill_tensor_paged_bf16(
                        &enc, layout, 0, shape, &q_buf, &pool_buf, &pt_buf, &out_buf,
                    )?;
                }
            }
            enc.finish()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };
        let t_mma = run(0)?;
        let t_b16 = run(1)?;
        eprintln!(
            "  {label:18}: mma={t_mma:6.2}ms | tensor_bq16={t_b16:6.2}ms ({:.2}x)",
            t_mma / t_b16,
        );
    }
    Ok(())
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

#[test]
fn f16_bridge_norms_parity() -> Result<(), GpuError> {
    let device = Device::open(&[
        "rmsnorm",
        "mul_sigmoid",
        "gdn_step",
        "gdn_norm_gate",
        metal::nn::RMSNORM_TO_F16_KERNEL,
        metal::nn::MUL_SIGMOID_TO_F16_KERNEL,
        metal::nn::GDN_NORM_GATE_TO_F16_KERNEL,
    ])?;
    if !device.supports_f16_bridge_norms() {
        return Ok(());
    }
    let read_f16 = |buf: &metal::nn::Buffer| -> Vec<f32> {
        buf.read_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()
    };

    // 1. rmsnorm_to_f16 (aligned & tail rows, verify zero-padding in tail rows)
    for &(rows, width) in &[(13usize, 128usize), (75, 512)] {
        let padded = metal::nn::q4_tensor_padded_rows(rows);
        let x = values(rows * width, 42 + rows as u64);
        let w = values(width, 99 + width as u64);
        let eps = 1e-6f32;
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let w_buf = device.buffer_from_bytes(&bytes_of_f32(&w))?;
        let out_buf = device.buffer(padded * width * 2)?;
        let enc = device.encode()?;
        metal::nn::encode_rmsnorm_to_f16(&enc, &x_buf, &w_buf, &out_buf, width, rows, padded, eps)?;
        enc.finish()?;
        let got = read_f16(&out_buf);
        let mut max_rel = 0.0f32;
        for r in 0..rows {
            let ss: f32 = (0..width).map(|c| x[r * width + c].powi(2)).sum();
            let inv = (ss / width as f32 + eps).sqrt().recip();
            for c in 0..width {
                let want = x[r * width + c] * inv * w[c];
                let g = got[r * width + c];
                max_rel = max_rel.max((want - g).abs() / want.abs().max(1.0));
            }
        }
        assert!(
            max_rel < 3e-3,
            "rmsnorm_to_f16 mismatch ({rows}x{width}): {max_rel}"
        );
        for r in rows..padded {
            for c in 0..width {
                assert_eq!(
                    got[r * width + c],
                    0.0,
                    "rmsnorm_to_f16 tail padding non-zero"
                );
            }
        }
    }

    // 2. mul_sigmoid_to_f16
    for &(rows, cols) in &[(19usize, 256usize), (67, 512)] {
        let padded = metal::nn::q4_tensor_padded_rows(rows);
        let a = values(rows * cols, 111 + rows as u64);
        let g = values(rows * cols, 222 + rows as u64);
        let a_buf = device.buffer_from_bytes(&bytes_of_f32(&a))?;
        let g_buf = device.buffer_from_bytes(&bytes_of_f32(&g))?;
        let out_buf = device.buffer(padded * cols * 2)?;
        let enc = device.encode()?;
        metal::nn::encode_mul_sigmoid_to_f16(&enc, rows, cols, padded, &a_buf, &g_buf, &out_buf)?;
        enc.finish()?;
        let got = read_f16(&out_buf);
        let mut max_rel = 0.0f32;
        for i in 0..(rows * cols) {
            let want = a[i] / (1.0 + (-g[i]).exp());
            max_rel = max_rel.max((want - got[i]).abs() / want.abs().max(1.0));
        }
        assert!(
            max_rel < 3e-3,
            "mul_sigmoid_to_f16 mismatch ({rows}x{cols}): {max_rel}"
        );
        for &v in &got[(rows * cols)..(padded * cols)] {
            assert_eq!(v, 0.0, "mul_sigmoid_to_f16 tail padding non-zero");
        }
    }

    // 3. gdn_norm_gate_to_f16
    for &(rows, heads, vdim) in &[(17usize, 8usize, 64usize), (75, 16, 128)] {
        let padded = metal::nn::q4_tensor_padded_rows(rows);
        let cols = heads * vdim;
        let x = values(rows * cols, 333 + rows as u64);
        let z = values(rows * cols, 444 + rows as u64);
        let w = values(vdim, 555 + vdim as u64);
        let eps = 1e-6f32;
        let x_buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let z_buf = device.buffer_from_bytes(&bytes_of_f32(&z))?;
        let w_buf = device.buffer_from_bytes(&bytes_of_f32(&w))?;
        let out_buf = device.buffer(padded * cols * 2)?;
        let enc = device.encode()?;
        metal::nn::encode_gdn_norm_gate_to_f16(
            &enc, &x_buf, &z_buf, &w_buf, &out_buf, rows, heads, vdim, padded, eps,
        )?;
        enc.finish()?;
        let got = read_f16(&out_buf);
        let mut max_rel = 0.0f32;
        for r in 0..rows {
            for h in 0..heads {
                let base = (r * heads + h) * vdim;
                let ss: f32 = (0..vdim).map(|d| x[base + d].powi(2)).sum();
                let inv = (ss / vdim as f32 + eps).sqrt().recip();
                for d in 0..vdim {
                    let zv = z[base + d];
                    let silu = zv / (1.0 + (-zv).exp());
                    let want = x[base + d] * inv * w[d] * silu;
                    let g = got[base + d];
                    max_rel = max_rel.max((want - g).abs() / want.abs().max(1.0));
                }
            }
        }
        assert!(
            max_rel < 3e-3,
            "gdn_norm_gate_to_f16 mismatch ({rows}x{heads}x{vdim}): {max_rel}"
        );
        for &v in &got[(rows * cols)..(padded * cols)] {
            assert_eq!(v, 0.0, "gdn_norm_gate_to_f16 tail padding non-zero");
        }
    }
    Ok(())
}

#[test]
fn gdn_scan_prefill_f32_d128_parity_and_bench() -> Result<(), Box<dyn std::error::Error>> {
    let device = Device::open(&[
        metal::nn::GDN_STEP_KERNEL,
        metal::nn::GDN_WY_PREP_C32_KERNEL,
        metal::nn::GDN_WY_SCAN_C32_KERNEL,
        metal::nn::GDN_SCAN_PREFILL_F32_D128_KERNEL,
        metal::nn::GDN_COPY_F32_TO_BF16_KERNEL,
    ])?;

    // 0. Bit-exact IEEE RNE parity for `gdn_copy_f32_to_bf16` (including odd tail + special values)
    {
        let sample = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.123_456_79,
            -42.625,
            f32::from_bits(0x3F80_8000), // exact tie to even
            f32::from_bits(0x3F81_8000), // exact tie to odd
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            std::f32::consts::PI,
            -0.000_123_456,
        ];
        let src = device.buffer_from_bytes(&bytes_of_f32(&sample))?;
        let dst = device.buffer(sample.len() * 2)?;
        let enc = device.encode()?;
        metal::nn::encode_gdn_copy_f32_to_bf16(&enc, &src, &dst, sample.len())?;
        enc.finish()?;
        let got = dst.as_bytes();
        for (idx, &v) in sample.iter().enumerate() {
            let bits = v.to_bits();
            let want = if (bits & 0x7F80_0000) == 0x7F80_0000 {
                ((bits >> 16) | u32::from((bits & 0x007F_FFFF) != 0)) as u16
            } else {
                let rounding = 0x7FFF + ((bits >> 16) & 1);
                ((bits + rounding) >> 16) as u16
            };
            let actual = u16::from_le_bytes([got[idx * 2], got[idx * 2 + 1]]);
            assert_eq!(
                actual, want,
                "gdn_copy_f32_to_bf16 bit mismatch at idx={idx} ({v})"
            );
        }
    }

    let bytes_of_f32 = |xs: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    // 1. Parity vs `gdn_step` (including inline `ckpt_row = 37` on `tokens = 53`).
    let tokens = 53usize;
    let ckpt_row = 37usize;
    let k_heads = 2usize;
    let v_heads = 6usize;
    let head_dim = 128usize;
    let key_total = k_heads * head_dim;
    let val_total = v_heads * head_dim;
    let conv_dim = 2 * key_total + val_total;

    let conv_host: Vec<f32> = (0..tokens * conv_dim)
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.004)
        .collect();
    let g_host: Vec<f32> = (0..tokens * v_heads)
        .map(|i| 0.75 + 0.2 * (((i * 13 + 3) % 29) as f32 / 29.0))
        .collect();
    let beta_host: Vec<f32> = (0..tokens * v_heads)
        .map(|i| 0.1 + 0.7 * (((i * 23 + 5) % 31) as f32 / 31.0))
        .collect();
    let init_state: Vec<f32> = (0..v_heads * head_dim * head_dim)
        .map(|i| (((i * 11 + 1) % 61) as f32 - 30.0) * 0.002)
        .collect();

    let conv_buf = device.buffer_from_bytes(&bytes_of_f32(&conv_host))?;
    let g_buf = device.buffer_from_bytes(&bytes_of_f32(&g_host))?;
    let beta_buf = device.buffer_from_bytes(&bytes_of_f32(&beta_host))?;

    // Reference via `gdn_step` split at `ckpt_row` and full `tokens`.
    let ref_state_ckpt = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
    let ref_out_ckpt = device.buffer(ckpt_row * val_total * 4)?;
    {
        let shape_c = metal::nn::GdnStepShape::new(
            ckpt_row, v_heads, head_dim, head_dim, k_heads, key_total,
        )?;
        let enc = device.encode()?;
        enc.bind(0, &conv_buf);
        enc.bind(1, &g_buf);
        enc.bind(2, &beta_buf);
        enc.bind(3, &ref_state_ckpt);
        enc.bind(4, &ref_out_ckpt);
        enc.set_u32x4(5, shape_c.config());
        enc.set_u32x4(6, shape_c.config2());
        let (gx, gy, th) = shape_c.dispatch_groups();
        enc.dispatch_threadgroups(metal::nn::GDN_STEP_KERNEL, gx, gy, th)?;
        enc.finish()?;
    }
    let want_ckpt = ref_state_ckpt.read_f32()?;

    let ref_state = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
    let ref_out = device.buffer(tokens * val_total * 4)?;
    let shape =
        metal::nn::GdnStepShape::new(tokens, v_heads, head_dim, head_dim, k_heads, key_total)?;
    {
        let enc = device.encode()?;
        enc.bind(0, &conv_buf);
        enc.bind(1, &g_buf);
        enc.bind(2, &beta_buf);
        enc.bind(3, &ref_state);
        enc.bind(4, &ref_out);
        enc.set_u32x4(5, shape.config());
        enc.set_u32x4(6, shape.config2());
        let (gx, gy, th) = shape.dispatch_groups();
        enc.dispatch_threadgroups(metal::nn::GDN_STEP_KERNEL, gx, gy, th)?;
        enc.finish()?;
    }
    let want_out = ref_out.read_f32()?;
    let want_state = ref_state.read_f32()?;

    {
        let st = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
        let ck = device.buffer(v_heads * head_dim * head_dim * 4)?;
        let out = device.buffer(tokens * val_total * 4)?;
        let enc = device.encode()?;
        metal::nn::encode_gdn_scan_prefill_f32_d128(
            &enc,
            shape,
            &conv_buf,
            &g_buf,
            &beta_buf,
            &st,
            &out,
            Some((ckpt_row, &ck)),
        )?;
        enc.finish()?;
        let got_out = out.read_f32()?;
        let got_state = st.read_f32()?;
        let got_ckpt = ck.read_f32()?;
        let out_err = want_out
            .iter()
            .zip(&got_out)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let st_err = want_state
            .iter()
            .zip(&got_state)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let ck_err = want_ckpt
            .iter()
            .zip(&got_ckpt)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            out_err < 1e-4 && st_err < 1e-4 && ck_err < 1e-4,
            "gdn_scan_prefill_f32_d128 parity failed: out={out_err:.3e} st={st_err:.3e} ck={ck_err:.3e}"
        );
    }

    // 2. Benchmark Qwen3.8-27B GDN geometry (16 KH, 48 VH, 128 D, 48 layers) vs WY.
    let kh = 16usize;
    let vh = 48usize;
    let kt = kh * head_dim;
    let vt = vh * head_dim;
    let cd = 2 * kt + vt;
    let max_t = 2048usize;
    let b_conv = device.buffer(max_t * cd * 4)?;
    let b_g = device.buffer(max_t * vh * 4)?;
    let b_beta = device.buffer(max_t * vh * 4)?;
    let b_state = device.buffer(vh * head_dim * head_dim * 4)?;
    let b_out = device.buffer(max_t * vt * 4)?;
    let b_wy = device.buffer(metal::nn::gdn_wy_workspace_bytes(
        max_t, vh, head_dim, head_dim, kh, kt,
    )?)?;

    println!("\n=== M5 Max GDN Prefill Scan (16KH/48VH/128D, 48 layers) ===");
    for &t in &[76usize, 117, 1024, 1110, 2048] {
        let s = metal::nn::GdnStepShape::new(t, vh, head_dim, head_dim, kh, kt)?;
        let time_48 = |f: &dyn Fn(&metal::nn::Encoder<'_>) -> Result<(), metal::nn::GpuError>| -> Result<f64, Box<dyn std::error::Error>> {
            let enc = device.encode()?;
            f(&enc)?;
            enc.finish()?;
            let mut vals = [0.0f64; 3];
            for slot in &mut vals {
                let t0 = std::time::Instant::now();
                let enc = device.encode()?;
                for _ in 0..8 {
                    f(&enc)?;
                }
                enc.finish()?;
                *slot = t0.elapsed().as_secs_f64() * 1000.0 * (48.0 / 8.0);
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            Ok(vals[1])
        };
        let wy_ms = time_48(&|enc| {
            metal::nn::encode_gdn_wy_prefill(
                enc, s, &b_conv, &b_g, &b_beta, &b_state, &b_out, &b_wy,
            )
        })?;
        let scan_ms = time_48(&|enc| {
            metal::nn::encode_gdn_scan_prefill_f32_d128(
                enc, s, &b_conv, &b_g, &b_beta, &b_state, &b_out, None,
            )
        })?;
        println!(
            "  T={t:4}: wy_c32={wy_ms:6.2}ms | scan_b16={scan_ms:6.2}ms ({:.2}x)",
            wy_ms / scan_ms
        );
    }
    Ok(())
}
