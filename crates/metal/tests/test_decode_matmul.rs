//! The decode's matmul, on the device, against the one-row matmul.
//!
//! The decode reads the whole weight for one token, so the width of the
//! weight's loads is what decides how fast that traffic moves. The wide-load
//! kernel reads the same words sixteen bytes at a time, and it folds the same
//! terms in the same order, so the two have to agree bit for bit.
//!
//! # Why this file is its own
//!
//! The other matmul test file shares a process with a test that aborts on this
//! toolchain, and an abort takes the whole process with it. A pin that cannot
//! be run is not a pin, so the decode's pin has a process of its own.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

use metal::nn::{Buffer, Device, GpuError};

/// The kernels this file dispatches.
const KERNELS: &[&str] = &["q4_matmul", "q4_matmul_wide"];

/// The group of sixty-four values one scale and one bias cover.
const GROUP: usize = 64;

/// The wide-load matmul has to agree with the one-row matmul bit for bit.
///
/// The two kernels give a lane to each (output row, token) and fold the same
/// terms in the same order. The wide-load kernel only widens the loads, so
/// every bit of every output has to match. A tolerance would not be a contract
/// here: the decode's outputs are the tokens' logits, and a token is an argmax
/// over the logits.
///
/// The shapes are the decode's own: the projection widths and heights the
/// model runs for one token, and a ragged output, so the last threadgroup is
/// short.
#[test]
fn q4_matmul_wide_matches_the_one_row_matmul_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in [
        // A narrow shape, so a failure says which of the two widths moved.
        (6, 256),
        // The gated delta's scalar projection: a tiny output, so the grid is
        // one threadgroup wide and the width is the whole of the row.
        (48, 5120),
        // The attention's key and value projection.
        (1024, 5120),
        // A square projection.
        (5120, 5120),
        // The gated delta's out projection: the narrowest width the decode
        // runs. It is a whole number of the wide kernel's width — 768 is
        // three of 256 — so the wide loads are aligned and the tail path
        // does not run.
        (5120, 768),
        // An output that does not divide by the grid, so the last group is
        // short.
        (1025, 5120),
        // The feed-forward's gate and up projection: the widest output.
        (17408, 5120),
        // The feed-forward's down projection: the widest input.
        (5120, 17408),
    ] {
        assert_wide_matches_one_row(&device, out_features, in_features)?;
    }
    Ok(())
}

/// Compare the two kernels on one shape, bit for bit, and against the host.
#[allow(clippy::too_many_arguments)]
fn assert_wide_matches_one_row(
    device: &Device,
    out_features: usize,
    in_features: usize,
) -> Result<(), GpuError> {
    let (packed, scales, biases) = wide_case(out_features, in_features);
    let input: Vec<f32> = (0..in_features)
        .map(|i| ((i % 17) as f32) * 0.03 - 0.2)
        .collect();

    let input_buffer = upload(device, &bytemuck_f32(&input));
    let packed_buffer = upload(device, &bytemuck_u32(&packed));
    let scale_buffer = upload(device, &bytemuck_u16(&scales));
    let bias_buffer = upload(device, &bytemuck_u16(&biases));
    let one_row_out = device.buffer(out_features * 4)?;
    let wide_out = device.buffer(out_features * 4)?;
    let dims = [1u32, out_features as u32, in_features as u32];

    // The one-row kernel: a thread per (output row, token).
    let encoder = device.encode()?;
    encoder.bind(0, &input_buffer);
    encoder.bind(1, &packed_buffer);
    encoder.bind(2, &scale_buffer);
    encoder.bind(3, &bias_buffer);
    encoder.bind(4, &one_row_out);
    encoder.set_u32x3(5, dims);
    encoder.dispatch("q4_matmul", out_features, 1, 1)?;
    encoder.finish()?;

    // The wide-load kernel: the same lane for the same job, with the weight
    // read sixteen bytes at a time.
    let encoder = device.encode()?;
    metal::nn::encode_q4_matmul_wide(
        &encoder,
        1,
        out_features,
        in_features,
        &input_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &wide_out,
    )?;
    encoder.finish()?;

    let one_row = one_row_out.read_f32()?;
    let wide = wide_out.read_f32()?;
    let reference = wide_fold(&packed, &scales, &biases, &input, out_features, in_features);
    for (index, (one_row_value, wide_value)) in one_row.iter().zip(wide.iter()).enumerate() {
        assert_eq!(
            one_row_value.to_bits(),
            wide_value.to_bits(),
            "the wide-load matmul's output {index} is {wide_value} and the one-row matmul's is \
             {one_row_value} at {out_features} outputs of {in_features} inputs"
        );
    }
    for (index, (wide_value, reference_value)) in wide.iter().zip(reference.iter()).enumerate() {
        assert_eq!(
            wide_value.to_bits(),
            reference_value.to_bits(),
            "the wide-load matmul's output {index} is {wide_value} and the host's fold is \
             {reference_value} at {out_features} outputs of {in_features} inputs"
        );
    }
    Ok(())
}

/// A quantized weight whose restored values the host can fold.
fn wide_case(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let words = out_features * (in_features / 8);
    let groups = out_features * (in_features / GROUP);
    let mut packed = Vec::with_capacity(words);
    for index in 0..words {
        let mut word = 0u32;
        for nibble in 0..8usize {
            let value = ((index * 7 + nibble * 13) % 16) as u32;
            word |= value << (nibble * 4);
        }
        packed.push(word);
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for index in 0..groups {
        scales.push(bf16(0.01 + (index as f32) * 0.001));
        biases.push(bf16(index as f32 * 0.01 - 0.05));
    }
    (packed, scales, biases)
}

/// Fold the product on the host, the way the kernels fold it.
///
/// The order is the kernels' order: the input's columns in order, one term
/// each, with the dequantised weight written out the way the kernels write
/// it and the term folded in with a fused multiply and add. A host fold in any
/// other order is a different sum, and it differs in the last bits.
fn wide_fold(
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    input: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let words_per_row = in_features / 8;
    let groups_per_row = in_features / GROUP;
    let mut out = vec![0.0f32; out_features];
    for row in 0..out_features {
        let words = &packed[row * words_per_row..(row + 1) * words_per_row];
        let scale_row = &scales[row * groups_per_row..(row + 1) * groups_per_row];
        let bias_row = &biases[row * groups_per_row..(row + 1) * groups_per_row];
        let mut total = 0.0f32;
        for group in 0..groups_per_row {
            let scale = f32::from_bits(u32::from(scale_row[group]) << 16);
            let bias = f32::from_bits(u32::from(bias_row[group]) << 16);
            let base = group * GROUP;
            for item in 0..GROUP {
                let column = base + item;
                let word = words[column >> 3];
                let nibble = (word >> ((column & 7) * 4)) & 0xF;
                total = input[column].mul_add(nibble as f32 * scale + bias, total);
            }
        }
        out[row] = total;
    }
    out
}

/// Upload bytes into a fresh device buffer.
fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    device.buffer_from_bytes(bytes).expect("buffer upload")
}

/// The bfloat16 the device reads for a float.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Reinterpret a typed slice as its little-endian bytes.
fn bytemuck_f32(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn bytemuck_u32(values: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn bytemuck_u16(values: &[u16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}
