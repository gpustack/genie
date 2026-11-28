//! The RMS norm, on the device, against the host's own fold.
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
//! # What changed in the kernel
//!
//! The norm used to give one lane to each row, so a row lived in one lane and
//! its reduction was a serial chain of the row's length. A decode's single
//! row of five thousand and twenty floats therefore took the time of five
//! thousand and twenty dependent additions.
//!
//! The kernel then gave each row its own simdgroup. Each lane folded its own
//! elements in order and `simd_sum` folded the simdgroup, so the sum was a
//! tree rather than a chain.
//!
//! The kernel now gives each row the whole threadgroup. The threadgroup's
//! width is the row's own width, up to the cap the host carries, so a decode's
//! five thousand and twenty wide row is folded by five hundred and twelve
//! lanes and each lane's fold is ten elements long rather than a hundred and
//! sixty. The reduction leaves the simdgroup, so the simdgroups' partials are
//! staged in threadgroup memory and added in order.
//!
//! # The reference
//!
//! The reference here is the host's own fold of the same formula, in the
//! input's column order, with the same fused multiply-add the kernel used.
//! That is the fold the kernel performed before it took a threadgroup, so the
//! two differ only in the order of the sum.
//!
//! One difference is not the sum's: the kernel takes `rsqrt` of the mean and
//! the host takes the reciprocal of a square root. The host's is two roundings
//! where the device's is one approximate one, so the two scales differ by
//! about two parts in ten million. That difference was already there before
//! this change, and the tolerance below covers it.
//!
//! # The tolerance
//!
//! [`TOLERANCE`] is the largest relative deviation the kernel may show
//! against the reference, and [`ABSOLUTE_TOLERANCE`] is the absolute bound
//! that covers the values that have no relative scale.
//!
//! The tolerance is sized for the change the kernel's arithmetic makes. The
//! row's squares are all non-negative, so the sum has no cancellation and the
//! relative error of the sum is the whole story. The reference folds one
//! chain of `width` terms; the kernel folds one chain of
//! `ceil(width / lanes)` terms per lane, folds the lanes of a simdgroup with
//! a tree, and adds the simdgroups' partials in order. The two orders differ
//! by at most the sum of their rounding bounds, and the scale is a square
//! root of the sum, so the output's relative error is half of the sum's. At
//! the widest row the model uses, five thousand and twenty, that bound is
//! about one part in six thousand. The tolerance below is a round number
//! above it, and the measured deviation is far below both.
//!
//! # The negative control
//!
//! A tolerance that a wrong answer passes is not a tolerance, so this file
//! also feeds the comparison a value that is wrong by more than the
//! tolerance and shows that the comparison rejects it.
//!
//! # The determinism pin runs in separate processes
//!
//! The contract says the runs are separate processes, because a determinism
//! claim that holds inside one process says nothing about one that holds
//! across them. So the pin below runs the kernel in two child processes and
//! compares their digests bit for bit.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

// Every test in this file reaches a real Metal device, so the whole file is
// behind the device-test feature. A host without a device compiles it out
// rather than failing it.
#![cfg(feature = "device-tests")]

use metal::nn::{encode_rmsnorm, Device, GpuError};
use std::process::Command;

/// The kernels this file dispatches.
const KERNELS: &[&str] = &["rmsnorm"];

/// The largest relative deviation the kernel may show.
///
/// Sized for the change the kernel's arithmetic makes: the order of the sum.
/// See the module comment for the derivation.
const TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the kernel may show.
///
/// A value near zero has no relative scale: the relative error of a value
/// that is itself the result of a cancellation is unbounded. The absolute
/// bound covers that case, and it is scaled by the magnitude of the largest
/// output so that it is a statement about the shape rather than about a
/// constant.
const ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// The shapes the kernel is pinned at.
///
/// The first is the decode's own input norm: one row of the hidden width.
/// The second and the third are the head norms: a query head's rows and a
/// key head's rows, at the head's width. The fourth is a block's input norm.
/// The fifth is a row narrower than the simdgroup, so the lanes with nothing
/// to do are pinned too.
///
/// The first and the fourth are the wide case, where the host's rule gives the
/// row the cap's lanes, and the rest are the narrow case, where the rule
/// gives the row its own width.
const SHAPES: [(usize, usize); 5] = [(1, 5120), (24, 256), (4, 256), (64, 5120), (3, 17)];

/// The epsilon the model's norms use.
const EPS: f32 = 1.0e-6;

/// The environment variable that marks a process as the determinism child.
const CHILD: &str = "GENIE_RMSNORM_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "RMSNORM-DIGEST ";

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

/// The host's own fold of the norm, in the input's column order.
///
/// The accumulation is a fused multiply-add in the same order the kernel
/// folded in before it took a simdgroup, so the two differ only in the order
/// of the sum.
fn reference(x: &[f32], weight: &[f32], rows: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for row in 0..rows {
        let slice = &x[row * width..(row + 1) * width];
        let total = slice.iter().fold(0.0f32, |acc, v| v.mul_add(*v, acc));
        let scale = 1.0 / (total / width as f32 + EPS).sqrt();
        for column in 0..width {
            out[row * width + column] = slice[column] * scale * weight[column];
        }
    }
    out
}

/// Run the kernel over the given input.
fn norm(
    device: &Device,
    x: &[f32],
    weight: &[f32],
    rows: usize,
    width: usize,
) -> Result<Vec<f32>, GpuError> {
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(x))?;
    let weight_buffer = device.buffer_from_bytes(&bytes_of_f32(weight))?;
    let out = device.buffer(rows * width * 4)?;
    let encoder = device.encode()?;
    encode_rmsnorm(&encoder, &x_buffer, &weight_buffer, &out, width, rows, EPS)?;
    encoder.finish()?;
    out.read_f32()
}

/// The bytes of a slice of `f32`.
fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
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

/// The comparison's result.
///
/// The bounds are the contract's: a value passes when its absolute error is
/// within the absolute bound **or** its relative error is within the
/// relative bound. Requiring both would fail every value near zero, which is
/// why the absolute bound exists.
///
/// The two worst deviations are over every value, not only the ones that
/// failed, so the measured deviation is recorded whether the comparison
/// passed or not.
struct Comparison {
    /// The worst relative deviation over the values that have a relative
    /// scale.
    relative: f32,
    /// The worst absolute deviation over every value.
    absolute: f32,
    /// Whether every value passed the bounds.
    passed: bool,
}

/// Compare the kernel's output with the reference.
///
/// The absolute bound is scaled by the largest output, so it is a statement
/// about the shape rather than about a constant.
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

/// The kernel agrees with the reference to the stated tolerance.
#[test]
fn the_rmsnorm_agrees_with_the_reference() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, width) in SHAPES {
        let x = values(rows * width, 0x5eed + rows as u64);
        let weight = values(width, 0xc0ffee + width as u64);
        let want = reference(&x, &weight, rows, width);
        let got = norm(&device, &x, &weight, rows, width)?;
        let comparison = compare(&want, &got);
        // The measured deviation is recorded, whether it passed or not.
        println!(
            "the kernel at {rows}x{width}: relative {:.3e}, absolute {:.3e}",
            comparison.relative, comparison.absolute
        );
        assert!(
            comparison.passed,
            "the kernel at {rows}x{width} differs from the reference by {} relative and {} \
             absolute, which is more than the {TOLERANCE} relative and the {ABSOLUTE_TOLERANCE} \
             absolute the tolerance states",
            comparison.relative, comparison.absolute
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

/// The kernel is the same every time it runs, across separate processes.
///
/// This is the determinism half of the contract, and it is absolute: the two
/// runs are compared bit for bit, not to a tolerance. The runs are separate
/// processes, because a determinism claim that holds inside one process says
/// nothing about one that holds across them.
#[test]
fn the_rmsnorm_is_the_same_in_two_separate_processes() -> Result<(), GpuError> {
    if std::env::var(CHILD).is_ok() {
        // This process is a child: run the kernel and print the digest.
        let device = Device::open(KERNELS)?;
        let (rows, width) = SHAPES[0];
        let x = values(rows * width, 0x5eed + rows as u64);
        let weight = values(width, 0xc0ffee + width as u64);
        let out = norm(&device, &x, &weight, rows, width)?;
        println!("{DIGEST_PREFIX}{}", digest_of(&out));
        return Ok(());
    }

    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_rmsnorm_is_the_same_in_two_separate_processes")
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
        "two runs of the kernel in two separate processes differ, so the build is not deterministic"
    );
    Ok(())
}

/// Covers the in-place `x == out` path, the `vec_width > 3 * threads` loop
/// (`width = 8192`), and a 4-byte-offset view (`width = 5120` unaligned to 16
/// bytes, exercising the scalar fallback).
#[test]
fn the_rmsnorm_covers_inplace_wide_loop_and_unaligned_views() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;

    // 1. In-place `x == out` on (1, 5120) and (24, 256).
    for (rows, width) in [(1usize, 5120usize), (24, 256)] {
        let x = values(rows * width, 0x1234 + width as u64);
        let weight = values(width, 0x5678 + width as u64);
        let want = reference(&x, &weight, rows, width);
        let buf = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let w_buf = device.buffer_from_bytes(&bytes_of_f32(&weight))?;
        let enc = device.encode()?;
        encode_rmsnorm(&enc, &buf, &w_buf, &buf, width, rows, EPS)?;
        enc.finish()?;
        let got = buf.read_f32()?;
        let cmp = compare(&want, &got);
        assert!(
            cmp.passed,
            "in-place rmsnorm {rows}x{width} failed: rel={} abs={}",
            cmp.relative, cmp.absolute
        );
    }

    // 2. Wide row `width = 8192` (`vec_width = 2048 > 3 * 512`), exercising the multi-pass float4 loop.
    {
        let (rows, width) = (2usize, 8192usize);
        let x = values(rows * width, 0x9abc);
        let weight = values(width, 0xdef0);
        let want = reference(&x, &weight, rows, width);
        let got = norm(&device, &x, &weight, rows, width)?;
        let cmp = compare(&want, &got);
        assert!(
            cmp.passed,
            "wide rmsnorm {rows}x{width} failed: rel={} abs={}",
            cmp.relative, cmp.absolute
        );
    }

    // 3. 4-byte-offset buffer view (not 16-byte aligned) on `width = 5120`, exercising scalar fallback.
    {
        let width = 5120usize;
        let x_padded = values(width + 1, 0x4242);
        let weight = values(width, 0x7777);
        let want = reference(&x_padded[1..], &weight, 1, width);
        let x_raw = device.buffer_from_bytes(&bytes_of_f32(&x_padded))?;
        let x_view = device.buffer_view(&x_raw, 4, width * 4)?;
        let w_buf = device.buffer_from_bytes(&bytes_of_f32(&weight))?;
        let out_raw = device.buffer((width + 1) * 4)?;
        let out_view = device.buffer_view(&out_raw, 4, width * 4)?;
        let enc = device.encode()?;
        encode_rmsnorm(&enc, &x_view, &w_buf, &out_view, width, 1, EPS)?;
        enc.finish()?;
        let got = out_view.read_f32()?;
        let cmp = compare(&want, &got);
        assert!(
            cmp.passed,
            "unaligned view rmsnorm 1x{width} failed: rel={} abs={}",
            cmp.relative, cmp.absolute
        );
    }

    Ok(())
}
