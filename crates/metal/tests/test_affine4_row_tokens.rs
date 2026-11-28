//! The decode's simdgroup-per-row affine 4-bit matmul, folded over several
//! tokens, against the one-token path.
//!
//! # What the contract is
//!
//! The batched decode folds several tokens against one read of the weight, so
//! the weight's traffic does not grow with the number of requests. The
//! contract is that the batched path is the one-token path: a token's row in
//! the batched path is the row the one-token kernel writes for that token,
//! bit for bit.
//!
//! A tolerance would not be a contract here. The batched decode has to be
//! indistinguishable from the serial one, so the comparison is on the bits.
//!
//! # What the reference is
//!
//! The reference is the one-token path itself: the same kernel, dispatched
//! once per token, each dispatch carrying that token's own activation row.
//!
//! The reference rows are also compared with the committed fold, the
//! `q4_matmul_wide` kernel, at the tolerance `test_affine4_row.rs` pins. So
//! the reference is the row the decode already runs, and not only the row
//! this kernel writes.
//!
//! # The shapes and the token counts
//!
//! The shapes are the decode's own projections, plus a narrow one, so a
//! failure says which of the widths moved. The token counts are the serial
//! decode and the batch sizes the kernel's bound admits.
//!
//! The largest count is the bound itself, so a host bound and a kernel bound
//! that drifted apart would show here: a kernel that took fewer tokens than
//! the host offered would write nothing, and the comparison would fail.
//!
//! # The negative control
//!
//! A comparison that no wrong answer can reach proves nothing, so this file
//! also feeds the comparison a value that is wrong in its last bit and shows
//! that the comparison rejects it.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

use metal::nn::{Buffer, Device, GpuError};

/// The kernels this file dispatches.
///
/// The first is the committed fold, the reference's own reference. The second
/// and the third are the kernels under test: the one-row kernel and the
/// grouped kernel that reads the activation once for a group of output rows.
const KERNELS: &[&str] = &[
    "q4_matmul_wide",
    metal::nn::Q4_ROW_KERNEL,
    metal::nn::Q4_ROW_GROUP_KERNEL,
];

/// The shapes the batched path is pinned at.
///
/// The first three are the decode's own projections. The fourth is a narrow
/// shape, so a failure says which of the widths moved.
const SHAPES: [(usize, usize); 4] = [(17408, 5120), (5120, 17408), (5120, 5120), (6, 256)];

/// The token counts the batched path is pinned at.
///
/// One is the serial decode. The rest are the batch sizes the kernel's bound
/// admits.
const TOKENS: [usize; 5] = [1, 2, 3, 4, 8];

/// The largest relative deviation the one-token path may show against the
/// committed fold.
///
/// The bound is the one `test_affine4_row.rs` pins, and it is restated here
/// because this file checks the same contract from the other side: the
/// reference rows of the batched path have to be the rows the decode already
/// runs.
const TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the one-token path may show against the
/// committed fold.
///
/// The bound is the one `test_affine4_row.rs` pins.
const ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// How many times each timing is measured.
///
/// The fastest run is kept, because a command buffer's GPU interval includes
/// the queue's own jitter. The median is printed too, so a run that was
/// disturbed is visible rather than hidden.
const REPEATS: usize = 20;

/// How many times the device is loaded before any timing is measured.
///
/// The device's clocks rise under load and take a while to rise, so the
/// measurement of the first shape would otherwise be the one that pays for
/// it. The loads are one command buffer, so the device is busy throughout.
const DEVICE_WARMUP: usize = 200;

/// The shape the timing measures.
///
/// It is the feed-forward's gate projection, which carries most of the
/// model's weight, so the weight's traffic dominates it.
const TIMED_SHAPE: (usize, usize) = (17408, 5120);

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

/// Whether two outputs agree bit for bit.
///
/// The comparison is on the bits and not on the values, because the contract
/// is that the batched path is the one-token path.
fn same_bits(reference: &[f32], actual: &[f32]) -> bool {
    reference.len() == actual.len()
        && reference
            .iter()
            .zip(actual.iter())
            .all(|(expected, got)| expected.to_bits() == got.to_bits())
}

/// The first place two outputs differ, if they do.
///
/// The index, the expected bits and the bits that were written.
fn first_difference(reference: &[f32], actual: &[f32]) -> Option<(usize, u32, u32)> {
    reference
        .iter()
        .zip(actual.iter())
        .enumerate()
        .find(|(_, (expected, got))| expected.to_bits() != got.to_bits())
        .map(|(index, (expected, got))| (index, expected.to_bits(), got.to_bits()))
}

/// The weight of one shape, on the device.
///
/// The three buffers travel together, so they travel as one value.
struct Weight {
    /// The packed words.
    packed: Buffer,
    /// The scales.
    scales: Buffer,
    /// The biases.
    biases: Buffer,
}

impl Weight {
    /// The weight of one shape, built from the fixed pattern.
    fn build(device: &Device, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        let (packed, scales, biases) = weight(out_features, in_features);
        Ok(Self {
            packed: device.buffer_from_bytes(&bytes_of_u32(&packed))?,
            scales: device.buffer_from_bytes(&bytes_of_u16(&scales))?,
            biases: device.buffer_from_bytes(&bytes_of_u16(&biases))?,
        })
    }
}

/// The one-token path's answer for one token.
///
/// The kernel reads the activation from the start of the buffer, so the token
/// gets a buffer of its own row.
fn one_token(
    device: &Device,
    out_features: usize,
    in_features: usize,
    activation: &[f32],
    weight: &Weight,
) -> Result<Vec<f32>, GpuError> {
    let x = device.buffer_from_bytes(&bytes_of_f32(activation))?;
    let out = device.buffer(out_features * 4)?;
    let encoder = device.encode()?;
    metal::nn::encode_q4_matmul_row(
        &encoder,
        out_features,
        in_features,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    )?;
    encoder.finish()?;
    out.read_f32()
}

/// The committed fold's answer for one token.
fn committed(
    device: &Device,
    out_features: usize,
    in_features: usize,
    activation: &[f32],
    weight: &Weight,
) -> Result<Vec<f32>, GpuError> {
    let x = device.buffer_from_bytes(&bytes_of_f32(activation))?;
    let out = device.buffer(out_features * 4)?;
    let encoder = device.encode()?;
    metal::nn::encode_q4_matmul_wide(
        &encoder,
        1,
        out_features,
        in_features,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    )?;
    encoder.finish()?;
    out.read_f32()
}

/// The batched path's answer for every token.
///
/// The activation is `[tokens, in_features]` and the output is
/// `[tokens, out_features]`.
fn batched(
    device: &Device,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    activation: &[f32],
    weight: &Weight,
) -> Result<Vec<f32>, GpuError> {
    let x = device.buffer_from_bytes(&bytes_of_f32(activation))?;
    let out = device.buffer(tokens * out_features * 4)?;
    let encoder = device.encode()?;
    if metal::nn::q4_uses_grouped(tokens, out_features, in_features) {
        metal::nn::encode_q4_matmul_row_group(
            &encoder,
            tokens,
            out_features,
            in_features,
            &x,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            &out,
        )?;
    } else {
        metal::nn::encode_q4_matmul_rows(
            &encoder,
            tokens,
            out_features,
            in_features,
            &x,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            &out,
        )?;
    }
    encoder.finish()?;
    out.read_f32()
}

/// The batched path is the one-token path, bit for bit.
///
/// Every shape is a projection a decode runs, and every token count is inside
/// the kernel's bound, so a failure names the shape and the token that moved.
#[test]
fn the_batched_path_is_the_one_token_path_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in SHAPES {
        let weight = Weight::build(&device, out_features, in_features)?;
        for tokens in TOKENS {
            // The activation's rows are different values, so a path that read
            // the wrong token's row would not agree with the reference.
            let activation = values(tokens * in_features, 23);
            let mut reference = Vec::with_capacity(tokens * out_features);
            for token in 0..tokens {
                let row = &activation[token * in_features..(token + 1) * in_features];
                reference.extend(one_token(&device, out_features, in_features, row, &weight)?);
            }
            let batched = batched(
                &device,
                tokens,
                out_features,
                in_features,
                &activation,
                &weight,
            )?;
            if let Some((index, expected, got)) = first_difference(&reference, &batched) {
                panic!(
                    "the batched path at {out_features}x{in_features} with {tokens} tokens differs \
                     from the one-token path at row {}, token {}: the one-token path wrote the \
                     bits {expected:#010x} and the batched path wrote {got:#010x}",
                    index / out_features,
                    index % out_features,
                );
            }
        }
        println!("the batched path at {out_features}x{in_features} agrees bit for bit");
    }
    Ok(())
}

/// The reference rows are the rows the decode already runs.
///
/// The batched path is compared against the one-token path above, and the
/// one-token path is compared here against the committed fold. So the batched
/// path is pinned to the committed fold as well, and the tolerance is the one
/// the tree already states.
#[test]
fn the_reference_rows_agree_with_the_committed_fold() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in SHAPES {
        let weight = Weight::build(&device, out_features, in_features)?;
        for tokens in TOKENS {
            let activation = values(tokens * in_features, 23);
            for token in 0..tokens {
                let row = &activation[token * in_features..(token + 1) * in_features];
                let reference = one_token(&device, out_features, in_features, row, &weight)?;
                let fold = committed(&device, out_features, in_features, row, &weight)?;
                let largest = fold.iter().fold(0.0f32, |most, v| most.max(v.abs()));
                let bound = ABSOLUTE_TOLERANCE * largest.max(1.0);
                for (index, (expected, got)) in fold.iter().zip(reference.iter()).enumerate() {
                    let error = (got - expected).abs();
                    let relative = error / expected.abs().max(f32::MIN_POSITIVE);
                    assert!(
                        error <= bound || relative <= TOLERANCE,
                        "the one-token path at {out_features}x{in_features} with {tokens} tokens \
                         differs from the committed fold at row {}, token {} by {error} absolute \
                         and {relative} relative, which is more than the {TOLERANCE} relative and \
                         the {ABSOLUTE_TOLERANCE} absolute the tolerance states",
                        index,
                        token,
                    );
                }
            }
        }
    }
    Ok(())
}

/// The batched path refuses a token count outside the kernel's bound.
///
/// The host has to refuse it, because the kernel's accumulator array is a
/// fixed size.
#[test]
fn the_host_refuses_a_token_count_outside_the_bound() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let weight = Weight::build(&device, 6, 256)?;
    let activation = values(256, 23);
    let x = device.buffer_from_bytes(&bytes_of_f32(&activation))?;
    let out = device.buffer(6 * 4)?;

    let encoder = device.encode()?;
    let refused = metal::nn::encode_q4_matmul_rows(
        &encoder,
        0,
        6,
        256,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    );
    // The encoder is finished either way: a command encoder that is released
    // without being ended is a Metal error, and the refusal is what this test
    // is about.
    encoder.finish()?;
    assert!(
        refused.is_err(),
        "a dispatch with no tokens was accepted, so the host does not guard the kernel's bound"
    );

    let encoder = device.encode()?;
    let refused = metal::nn::encode_q4_matmul_rows(
        &encoder,
        metal::nn::Q4_ROW_MAX_TOKENS + 1,
        6,
        256,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    );
    encoder.finish()?;
    assert!(
        refused.is_err(),
        "a dispatch with more tokens than the kernel's bound was accepted, so the host does not \
         guard the kernel's bound"
    );

    // A width the kernel has no tail path for is refused too, and the
    // one-token path refuses it in the same way.
    let encoder = device.encode()?;
    let refused = metal::nn::encode_q4_matmul_rows(
        &encoder,
        2,
        6,
        255,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    );
    encoder.finish()?;
    assert!(
        refused.is_err(),
        "a dispatch with a width the kernel cannot serve was accepted"
    );
    Ok(())
}

/// The bit-for-bit comparison rejects an answer that is wrong.
///
/// A comparison that a wrong answer passes is not a comparison. The
/// comparison here is fed a value that is wrong by one unit in the last
/// place, and is shown to reject it.
#[test]
fn the_bit_for_bit_comparison_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    let mut wrong = reference.clone();
    wrong[2] = f32::from_bits(reference[2].to_bits() + 1);
    assert!(
        same_bits(&reference, &reference),
        "the comparison rejects the right answer"
    );
    assert!(
        !same_bits(&reference, &wrong),
        "the comparison accepts an answer that is wrong by one unit in the last place"
    );
    assert_eq!(
        first_difference(&reference, &wrong),
        Some((2, reference[2].to_bits(), wrong[2].to_bits())),
        "the comparison does not name the place the answers differ"
    );
}

/// The batched path's GPU time against the one-token path's.
///
/// The measurement is the round's question: does folding several tokens
/// against one read of the weight make the weight's traffic independent of
/// the token count? The numbers are printed and nothing is asserted, because
/// a timing is a measurement and not a contract.
///
/// The two paths are measured in turn, one after the other, so they meet the
/// same device state. The device is shared, so a run that another process
/// disturbed shows in both paths and the ratio stays readable.
#[test]
fn the_batched_path_costs_less_than_the_one_token_path() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let (out_features, in_features) = TIMED_SHAPE;
    let weight = Weight::build(&device, out_features, in_features)?;

    // The device's clocks rise under load, and the first measurements of a
    // run are the ones that pay for it. The warm-up is one command buffer of
    // many dispatches, so the device is busy throughout, and it is not
    // measured.
    let warm = values(in_features, 23);
    let warm_x = device.buffer_from_bytes(&bytes_of_f32(&warm))?;
    let warm_out = device.buffer(out_features * 4)?;
    let encoder = device.encode()?;
    for _ in 0..DEVICE_WARMUP {
        metal::nn::encode_q4_matmul_row(
            &encoder,
            out_features,
            in_features,
            &warm_x,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            &warm_out,
        )?;
    }
    encoder.finish()?;

    for tokens in [1usize, 2, 4, 8] {
        let activation = values(tokens * in_features, 23);
        let x = device.buffer_from_bytes(&bytes_of_f32(&activation))?;
        let mut rows = Vec::with_capacity(tokens);
        for token in 0..tokens {
            let row = &activation[token * in_features..(token + 1) * in_features];
            rows.push(device.buffer_from_bytes(&bytes_of_f32(row))?);
        }
        let out = device.buffer(tokens * out_features * 4)?;

        // The two paths are measured in turn, one after the other, so they
        // meet the same device state. The device is shared, so a run that
        // another process disturbed shows in both of them.
        let mut batched_times = Vec::with_capacity(REPEATS);
        let mut serial_times = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            // The batched path: one dispatch carrying every token.
            let encoder = device.encode()?;
            metal::nn::encode_q4_matmul_rows(
                &encoder,
                tokens,
                out_features,
                in_features,
                &x,
                &weight.packed,
                &weight.scales,
                &weight.biases,
                &out,
            )?;
            let timing = encoder.finish_timed()?;
            batched_times.push(timing.gpu_end_seconds - timing.gpu_start_seconds);

            // The serial path: one dispatch per token, in one command buffer.
            let encoder = device.encode()?;
            for row in &rows {
                metal::nn::encode_q4_matmul_row(
                    &encoder,
                    out_features,
                    in_features,
                    row,
                    &weight.packed,
                    &weight.scales,
                    &weight.biases,
                    &out,
                )?;
            }
            let timing = encoder.finish_timed()?;
            serial_times.push(timing.gpu_end_seconds - timing.gpu_start_seconds);
        }
        batched_times.sort_by(|left, right| left.partial_cmp(right).expect("a timing is a number"));
        serial_times.sort_by(|left, right| left.partial_cmp(right).expect("a timing is a number"));

        let batched = batched_times[0];
        let serial = serial_times[0];
        let bytes = (out_features * in_features / 2) as f64;
        println!(
            "TOKEN-TIMING {out_features}x{in_features} tokens {tokens}: \
             batched {:8.3} ms (median {:8.3}), serial {:8.3} ms (median {:8.3}), \
             the batched path is {:5.2}x the serial path's time, the weight's traffic is \
             {:8.2} MB at {:7.1} GB/s",
            batched * 1000.0,
            batched_times[batched_times.len() / 2] * 1000.0,
            serial * 1000.0,
            serial_times[serial_times.len() / 2] * 1000.0,
            serial / batched,
            bytes / 1e6,
            bytes / batched / 1e9,
        );
    }
    Ok(())
}
