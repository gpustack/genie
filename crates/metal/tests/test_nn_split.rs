//! The split kernels, on the device, against the kernels they replace.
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
//! The reference is the kernel the split path replaces: the committed
//! `attention` for the split attention, and the committed `q4_matmul_wide`
//! for the split matmul. Both split kernels compute the same terms as their
//! reference, so the two agree to a tolerance. The tolerance is what the
//! contract asks for, and the tolerance is what this file pins.
//!
//! # Why the split kernels differ from their reference at all
//!
//! Both split kernels change the *order* of a sum and nothing else. The
//! split attention cuts the visible cache into slices, and each slice folds
//! its own terms before the merge adds the slices; the committed kernel
//! folds the whole cache in one pass. The split matmul cuts the input's
//! columns into slices, and the merge adds the slices' partials; the
//! committed kernel folds the whole row in one pass. A different order over
//! the same terms is a different rounding of the same sum, and the two
//! agree to a tolerance rather than bit for bit.
//!
//! Within a slice the fold is the committed kernel's own fold, with the
//! committed kernel's expression for the dequantised weight, so the
//! compiler makes the same rounding choice there. The attention's one-pass
//! fold also rescales what it has accumulated whenever a row's score exceeds
//! the running maximum, and that rescale is a multiplication, so the
//! one-pass fold rounds the sum differently from the two-pass fold as well.
//!
//! # The tolerance
//!
//! [`ATTENTION_TOLERANCE`] and [`MATMUL_TOLERANCE`] are the largest relative
//! deviations the split kernels may show against their reference. A value
//! near zero has no relative scale, so the comparison is absolute there, and
//! [`ATTENTION_ABSOLUTE_SCALE`] and [`MATMUL_ABSOLUTE_SCALE`] are the bounds
//! as a fraction of the shape's largest output. A bound that scales with the
//! shape is a statement about the shape; a constant is a statement about a
//! number, and the same number means something different at a hundred rows
//! and at a thousand.
//!
//! The measured deviations at the shapes below are:
//!
//! | shape | fold | relative | absolute |
//! | --- | --- | --- | --- |
//! | 201 rows of 128 columns | the two-pass fold | 9.9e-6 | 3.3e-7 |
//! | 201 rows of 128 columns | the one-pass fold | 1.7e-5 | 3.9e-7 |
//! | 201 rows of 256 columns | the two-pass fold | 9.8e-5 | 7.2e-7 |
//! | 201 rows of 256 columns | the one-pass fold | 9.7e-5 | 7.2e-7 |
//! | 48 rows of 5120 columns | the split matmul | 1.5e-4 | 1.4e-4 |
//! | 1024 rows of 5120 columns | the split matmul | 2.4e-4 | 3.1e-3 |
//! | 8 rows of 5120 columns | the split matmul | 1.0e-4 | 5.1e-4 |
//!
//! The bounds below leave an order of magnitude over those, and the test
//! prints the measured deviation so a reader sees the margin rather than
//! taking it on trust.
//!
//! # The negative control
//!
//! A tolerance that no wrong answer can reach proves nothing, so this file
//! also feeds the comparison a value that is wrong by more than the
//! tolerance and shows that the comparison rejects it.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

// Every test in this file reaches a real Metal device, so the whole file is
// behind the device-test feature. A host without a device compiles it out
// rather than failing it.
#![cfg(feature = "device-tests")]
use metal::nn::{
    attention_split_count, encode_attention, encode_attention_combine, encode_attention_split,
    encode_q4_matmul_split, encode_q4_matmul_wide, q4_split_count, AttentionShape,
    AttentionSplitShape, Device, GpuError, Q4SplitShape, ATTENTION_COMBINE_KERNEL,
    ATTENTION_SPLIT_KERNEL, ATTENTION_SPLIT_ONLINE_KERNEL, Q4_GROUP, Q4_SPLIT_MAX_SLICES,
};
use std::process::Command;

/// The kernels this file dispatches.
///
/// The two committed kernels are the references, and the five split kernels
/// are what is being pinned.
const KERNELS: &[&str] = &[
    "attention",
    "q4_matmul_wide",
    ATTENTION_SPLIT_KERNEL,
    ATTENTION_SPLIT_ONLINE_KERNEL,
    ATTENTION_COMBINE_KERNEL,
    "q4_matmul_split",
    "q4_matmul_split_reduce",
];

/// The environment variable that marks a process as the determinism child.
const CHILD: &str = "GENIE_SPLIT_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "SPLIT-DIGEST ";

/// The largest relative deviation the split attention may show.
///
/// The committed kernel folds the visible cache's terms in one pass, and
/// the split folds them slice by slice and then adds the slices. The
/// deviation is the rounding of that different order, and the one-pass
/// fold's rescale adds a rounding of its own.
const ATTENTION_TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the split attention may show, as a
/// fraction of the shape's largest output.
///
/// A value near zero has no relative scale, so the comparison is absolute
/// there, and the bound is scaled so that it is a statement about the shape.
const ATTENTION_ABSOLUTE_SCALE: f32 = 5.0e-6;

/// The largest relative deviation the split matmul may show.
///
/// The committed kernel folds a row's terms in the input's order, and the
/// split folds them slice by slice and then adds the slices. The deviation
/// is the rounding of that different order, over a row that is thousands of
/// terms long.
const MATMUL_TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the split matmul may show, as a fraction
/// of the shape's largest output.
const MATMUL_ABSOLUTE_SCALE: f32 = 2.0e-5;

/// The attention shapes the split is pinned at.
///
/// The first is a narrow head over a short cache, and the second is the
/// production shape: twenty-four query heads over four key-value heads, a
/// head of two hundred and fifty-six columns, and a cache long enough to
/// cut into slices.
///
/// The rows, the query heads, the head's width, the key-value heads, and the
/// visible cache rows.
const ATTENTION_SHAPES: [(usize, usize, usize, usize, usize); 2] =
    [(1, 4, 128, 2, 201), (1, 24, 256, 4, 201)];

/// The matmul shapes the split is pinned at.
///
/// The first is the gated delta's forty-eight row projection at the model's
/// own width, the second is the widest projection the split path serves, and
/// the third carries more than one row, so a failure says which of the two
/// moved.
///
/// The rows, the output rows, and the input's width.
const MATMUL_SHAPES: [(usize, usize, usize); 3] = [(1, 48, 5120), (1, 1024, 5120), (8, 48, 5120)];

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

/// The largest magnitude in a slice of `f32`.
fn largest(reference: &[f32]) -> f32 {
    reference
        .iter()
        .fold(0.0f32, |bound, value| bound.max(value.abs()))
}

/// The worst deviation of a candidate from a reference.
///
/// The deviation is relative to the value's own magnitude, and absolute
/// where the value is too near zero for the relative scale to mean
/// anything.
fn deviation(reference: &[f32], actual: &[f32]) -> (f32, f32) {
    let bound = largest(reference);
    let mut worst_relative = 0.0f32;
    let mut worst_absolute = 0.0f32;
    for (expected, got) in reference.iter().zip(actual.iter()) {
        let difference = (got - expected).abs();
        worst_absolute = worst_absolute.max(difference);
        if expected.abs() > bound * 1.0e-3 {
            worst_relative = worst_relative.max(difference / expected.abs());
        }
    }
    (worst_relative, worst_absolute)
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

/// The three attention outputs: the committed kernel's and the two splits'.
type AttentionOutputs = (Vec<f32>, Vec<f32>, Vec<f32>);

/// The committed attention's output and the two splits' outputs.
///
/// The two-pass split is the reference fold the one-pass split replaces, so
/// the file compares three ways: the committed kernel against each split,
/// and the two splits against each other.
fn attentions(
    device: &Device,
    rows: usize,
    qheads: usize,
    head_dim: usize,
    kv_heads: usize,
    visible: usize,
) -> Result<AttentionOutputs, GpuError> {
    let capacity = visible + 16;
    let offset = visible - rows;
    let scale = (head_dim as f32).powf(-0.5);

    let q = values(rows * qheads * head_dim, 7);
    let keys = values(capacity * kv_heads * head_dim, 11);
    let cache_values = values(capacity * kv_heads * head_dim, 13);
    let q_buffer = device.buffer_from_bytes(&bytes_of_f32(&q))?;
    let key_buffer = device.buffer_from_bytes(&bytes_of_f32(&keys))?;
    let value_buffer = device.buffer_from_bytes(&bytes_of_f32(&cache_values))?;

    // The committed kernel is the reference.
    let out = device.buffer(rows * qheads * head_dim * 4)?;
    let shape = AttentionShape::new(rows, qheads, head_dim, kv_heads, offset, capacity, scale)?;
    let encoder = device.encode()?;
    encode_attention(&encoder, shape, &q_buffer, &key_buffer, &value_buffer, &out)?;
    encoder.finish()?;
    let committed = out.read_f32()?;

    // The split count is the model's own rule, so the pin covers the rule
    // and not only the kernel.
    let splits = attention_split_count(visible);
    let split_shape = AttentionSplitShape::new(
        rows, qheads, head_dim, kv_heads, offset, capacity, scale, splits,
    )?;
    let partial = device.buffer(split_shape.partial_floats() * 4)?;
    let meta = device.buffer(split_shape.meta_floats() * 4)?;

    let mut folded = Vec::with_capacity(2);
    for kernel in [ATTENTION_SPLIT_KERNEL, ATTENTION_SPLIT_ONLINE_KERNEL] {
        let out = device.buffer(rows * qheads * head_dim * 4)?;
        let encoder = device.encode()?;
        encode_attention_split(
            &encoder,
            kernel,
            split_shape,
            &q_buffer,
            &key_buffer,
            &value_buffer,
            &partial,
            &meta,
        )?;
        encode_attention_combine(&encoder, split_shape, &partial, &meta, &out)?;
        encoder.finish()?;
        folded.push(out.read_f32()?);
    }

    let mut folded = folded.into_iter();
    Ok((committed, folded.next().unwrap(), folded.next().unwrap()))
}

/// The split matmul's output and the committed wide kernel's output.
fn matmuls(
    device: &Device,
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    let (packed, scales, biases) = weight(out_features, in_features);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x = values(rows * in_features, 23 + rows as u64);
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;

    // The committed wide kernel is the reference.
    let out = device.buffer(rows * out_features * 4)?;
    let encoder = device.encode()?;
    encode_q4_matmul_wide(
        &encoder,
        rows,
        out_features,
        in_features,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    let committed = out.read_f32()?;

    let splits = q4_split_count(in_features / Q4_GROUP, Q4_SPLIT_MAX_SLICES);
    let shape = Q4SplitShape::new(rows, out_features, in_features, splits)?;
    let partial = device.buffer(shape.partial_floats() * 4)?;
    let out = device.buffer(rows * out_features * 4)?;
    let encoder = device.encode()?;
    encode_q4_matmul_split(
        &encoder,
        shape,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &partial,
        &out,
    )?;
    encoder.finish()?;
    let split = out.read_f32()?;

    Ok((committed, split))
}

/// The split attention agrees with the committed attention.
///
/// Both folds compute the same terms over the same cache, so the two agree
/// to the pinned tolerance. The one-pass fold is the model's own dispatch,
/// and the two-pass fold is the reference the one-pass fold replaces, so the
/// file checks both against the committed kernel and the one-pass fold
/// against the two-pass fold.
#[test]
fn the_split_attention_agrees_with_the_committed_attention() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, qheads, head_dim, kv_heads, visible) in ATTENTION_SHAPES {
        let (committed, two_pass, online) =
            attentions(&device, rows, qheads, head_dim, kv_heads, visible)?;
        let bound = largest(&committed) * ATTENTION_ABSOLUTE_SCALE;
        for (name, folded) in [
            ("the two-pass fold", &two_pass),
            ("the one-pass fold", &online),
        ] {
            let (relative, absolute) = deviation(&committed, folded);
            println!(
                "the attention split at {visible} rows of {head_dim} columns, {name}: \
                 {relative} relative, {absolute} absolute, bound {bound} absolute"
            );
            assert!(
                relative <= ATTENTION_TOLERANCE,
                "{name} at {visible} cache rows of {head_dim} columns differs from the committed \
                 attention by {relative} relative, which is more than the {ATTENTION_TOLERANCE} \
                 the tolerance states"
            );
            assert!(
                absolute <= bound,
                "{name} at {visible} cache rows of {head_dim} columns differs from the committed \
                 attention by {absolute} in absolute terms, which is more than the {bound} the \
                 tolerance states"
            );
        }
        let (relative, absolute) = deviation(&two_pass, &online);
        println!(
            "the attention split at {visible} rows of {head_dim} columns, the one-pass fold \
             against the two-pass fold: {relative} relative, {absolute} absolute"
        );
        assert!(
            relative <= ATTENTION_TOLERANCE && absolute <= bound,
            "the one-pass fold differs from the two-pass fold by {relative} relative and \
             {absolute} in absolute terms at {visible} cache rows of {head_dim} columns, which \
             is more than the tolerance states"
        );
    }
    Ok(())
}

/// The split matmul agrees with the committed wide matmul.
///
/// The split folds a row's terms in slices and adds the slices, and the
/// committed kernel folds them in one pass. The terms are the same, so the
/// two agree to the pinned tolerance.
#[test]
fn the_split_matmul_agrees_with_the_committed_wide_matmul() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (rows, out_features, in_features) in MATMUL_SHAPES {
        let (committed, split) = matmuls(&device, rows, out_features, in_features)?;
        let (relative, absolute) = deviation(&committed, &split);
        let bound = largest(&committed) * MATMUL_ABSOLUTE_SCALE;
        println!(
            "the matmul split at {rows}x{out_features}x{in_features}: {relative} relative, \
             {absolute} absolute, bound {bound} absolute"
        );
        assert!(
            relative <= MATMUL_TOLERANCE,
            "the split matmul at {rows}x{out_features}x{in_features} differs from the committed \
             wide matmul by {relative} relative, which is more than the {MATMUL_TOLERANCE} the \
             tolerance states"
        );
        assert!(
            absolute <= bound,
            "the split matmul at {rows}x{out_features}x{in_features} differs from the committed \
             wide matmul by {absolute} in absolute terms, which is more than the {bound} the \
             tolerance states"
        );
    }
    Ok(())
}

/// The split kernels are the same every time they run, across separate
/// processes.
///
/// This is the determinism half of the contract, and it is absolute: the two
/// runs are compared bit for bit, not to a tolerance. The runs are separate
/// processes, because a determinism claim that holds inside one process
/// says nothing about one that holds across them.
#[test]
fn the_split_kernels_are_the_same_every_time_they_run() -> Result<(), GpuError> {
    if std::env::var(CHILD).is_ok() {
        // This process is a child: run the kernels and print the digest.
        let device = Device::open(KERNELS)?;
        let (_, _, online) = attentions(&device, 1, 4, 128, 2, 201)?;
        let (_, split) = matmuls(&device, 1, 48, 5120)?;
        let mut produced = online;
        produced.extend_from_slice(&split);
        println!("{DIGEST_PREFIX}{}", digest_of(&produced));
        return Ok(());
    }

    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_split_kernels_are_the_same_every_time_they_run")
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
        "two runs of the split kernels in two separate processes differ, so the build is not \
         deterministic"
    );
    Ok(())
}

/// The tolerance rejects an answer that is wrong by more than it.
///
/// A tolerance that a wrong answer passes is not a tolerance. The
/// comparison here is fed one value that is wrong by a hundred times the
/// tolerance and is shown to fail.
#[test]
fn the_tolerance_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    let mut wrong = reference.clone();
    wrong[2] += ATTENTION_TOLERANCE * 100.0;
    let (relative, absolute) = deviation(&reference, &wrong);
    assert!(
        relative > ATTENTION_TOLERANCE || absolute > largest(&reference) * ATTENTION_ABSOLUTE_SCALE,
        "a value that is wrong by a hundred times the tolerance passed the comparison, so the \
         comparison is not a gate"
    );
}
