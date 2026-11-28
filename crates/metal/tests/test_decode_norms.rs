//! The decode's gated-delta norms, on the device, against their serial
//! mapping.
//!
//! The gated delta's two norms fold a head's values into a scale, and the
//! fold has to stay in one lane and in one order: the scale is the square
//! root of a sum of squares, and a sum in another order is another number.
//! So the norms cannot spread a head's reduction across lanes. What they can
//! do is give every head its own lane, because the heads' sums are
//! independent of each other.
//!
//! The kernel's grid says which mapping runs. A grid of (token, heads) gives
//! each head its own lane. A grid of (token, one) gives the token's lane the
//! whole row, and the lane walks the heads. The pin holds that the two
//! mappings agree bit for bit: the mapping is a schedule, not an arithmetic.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one.

use metal::nn::{Buffer, Device, GpuError};

/// The kernels this file dispatches.
const KERNELS: &[&str] = &["gdn_norm_gate", "normalize_qk"];

/// The rows the norms run over.
const ROWS: usize = 2;

/// The heads the gated delta's norms run over.
const HEADS: usize = 4;

/// The width of one head.
const HEAD_DIM: usize = 16;

/// The gated delta's value heads, as the model runs them.
///
/// The gated norm folds the value heads, so this is its production shape.
const VALUE_HEADS: usize = 48;

/// The gated delta's key heads, as the model runs them.
///
/// The query and key norm folds the key heads, so this is its production
/// shape.
const KEY_HEADS: usize = 16;

/// The width of one head, as the model runs it.
const PRODUCTION_HEAD_DIM: usize = 128;

/// The gated delta's gated norm has to agree with its serial mapping.
///
/// The per-head mapping gives each head its own lane, and the serial mapping
/// gives the token's lane the whole row. Both fold each head's values in the
/// same order, so every bit of every output has to match.
#[test]
fn the_gated_delta_norm_agrees_with_its_serial_mapping() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let width = HEADS * HEAD_DIM;
    let elements = ROWS * width;

    let x = values(elements, 11);
    let gate = values(elements, 23);
    let weight = values(HEAD_DIM, 31);

    let per_head =
        dispatch_gdn_norm_gate(&device, ROWS, HEADS, HEAD_DIM, &x, &gate, &weight, HEADS)?;
    let serial = dispatch_gdn_norm_gate(&device, ROWS, HEADS, HEAD_DIM, &x, &gate, &weight, 1)?;
    assert_eq!(
        per_head.len(),
        serial.len(),
        "the two mappings wrote different amounts"
    );
    for (index, (left, right)) in per_head.iter().zip(serial.iter()).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "the per-head norm's output {index} is {left} and the serial mapping's is {right}"
        );
    }
    Ok(())
}

/// The gated delta's query and key norm has to agree with its serial mapping.
///
/// The same contract as the gated norm above: the mapping is a schedule, and
/// the values are the same bits either way.
#[test]
fn the_query_and_key_norm_agrees_with_its_serial_mapping() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let width = HEADS * HEAD_DIM;
    let elements = ROWS * width;

    let x = values(elements, 41);
    let per_head = dispatch_normalize_qk(&device, ROWS, HEADS, HEAD_DIM, &x, HEADS)?;
    let serial = dispatch_normalize_qk(&device, ROWS, HEADS, HEAD_DIM, &x, 1)?;
    assert_eq!(
        per_head.len(),
        serial.len(),
        "the two mappings wrote different amounts"
    );
    for (index, (left, right)) in per_head.iter().zip(serial.iter()).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "the per-head norm's output {index} is {left} and the serial mapping's is {right}"
        );
    }
    Ok(())
}

/// The norms have to agree with their serial mapping at the model's own shape.
///
/// The pins above use small shapes, which is enough for the fold's order.
/// This one uses the shape the decode runs: one token, forty-eight value
/// heads and sixteen key heads, each head 128 wide. A grid that wide is
/// where an occupancy surprise would show, and the serial mapping walks the
/// same heads one after another.
#[test]
fn the_norms_agree_with_their_serial_mapping_at_the_model_shape() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;

    // The gated norm, over the value heads.
    //
    // The buffers hold every head's slice: the kernel reads the head at
    // `head * value_dim`, so a buffer of one head's width would be read past
    // its end for every head after the first.
    let value_width = VALUE_HEADS * PRODUCTION_HEAD_DIM;
    let value_elements = value_width;
    let x = values(value_elements, 53);
    let gate = values(value_elements, 59);
    let weight = values(PRODUCTION_HEAD_DIM, 61);
    let per_head = dispatch_gdn_norm_gate(
        &device,
        1,
        VALUE_HEADS,
        PRODUCTION_HEAD_DIM,
        &x,
        &gate,
        &weight,
        VALUE_HEADS,
    )?;
    let serial = dispatch_gdn_norm_gate(
        &device,
        1,
        VALUE_HEADS,
        PRODUCTION_HEAD_DIM,
        &x,
        &gate,
        &weight,
        1,
    )?;
    assert_eq!(
        per_head.len(),
        serial.len(),
        "the two mappings wrote different amounts"
    );
    for (index, (left, right)) in per_head.iter().zip(serial.iter()).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "the per-head norm's output {index} is {left} and the serial mapping's is {right}"
        );
    }

    // The query and key norm, over the key heads.
    let key_width = KEY_HEADS * PRODUCTION_HEAD_DIM;
    let key_elements = key_width;
    let x = values(key_elements, 67);
    let per_head =
        dispatch_normalize_qk(&device, 1, KEY_HEADS, PRODUCTION_HEAD_DIM, &x, KEY_HEADS)?;
    let serial = dispatch_normalize_qk(&device, 1, KEY_HEADS, PRODUCTION_HEAD_DIM, &x, 1)?;
    assert_eq!(
        per_head.len(),
        serial.len(),
        "the two mappings wrote different amounts"
    );
    for (index, (left, right)) in per_head.iter().zip(serial.iter()).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "the per-head norm's output {index} is {left} and the serial mapping's is {right}"
        );
    }
    Ok(())
}

/// Run the gated norm on one grid and read back what it wrote.
#[allow(clippy::too_many_arguments)]
fn dispatch_gdn_norm_gate(
    device: &Device,
    rows: usize,
    heads: usize,
    head_dim: usize,
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    grid_heads: usize,
) -> Result<Vec<f32>, GpuError> {
    let width = heads * head_dim;
    let x_buffer = upload(device, &bytemuck_f32(x));
    let gate_buffer = upload(device, &bytemuck_f32(gate));
    let weight_buffer = upload(device, &bytemuck_f32(weight));
    let out = device.buffer(rows * width * 4)?;

    let encoder = device.encode()?;
    encoder.bind(0, &x_buffer);
    encoder.bind(1, &gate_buffer);
    encoder.bind(2, &weight_buffer);
    encoder.bind(3, &out);
    encoder.set_u32x3(4, [rows as u32, heads as u32, head_dim as u32]);
    encoder.set_f32(5, 1e-6);
    encoder.dispatch("gdn_norm_gate", rows, grid_heads, 1)?;
    encoder.finish()?;
    out.read_f32()
}

/// Run the query and key norm on one grid and read back what it wrote.
///
/// # Errors
///
/// Returns the device's error when the dispatch or the read fails.
///
/// The norm writes in place, so the input is copied before every run: the two
/// mappings have to start from the same bits.
#[allow(clippy::too_many_arguments)]
fn dispatch_normalize_qk(
    device: &Device,
    rows: usize,
    heads: usize,
    head_dim: usize,
    x: &[f32],
    grid_heads: usize,
) -> Result<Vec<f32>, GpuError> {
    let width = heads * head_dim;
    // The norm writes into its input, so the query and the key are two
    // copies of the values the caller gave.
    let q_buffer = upload(device, &bytemuck_f32(x));
    let k_buffer = upload(device, &bytemuck_f32(x));

    let encoder = device.encode()?;
    encoder.bind(0, &q_buffer);
    encoder.bind(1, &k_buffer);
    encoder.set_u32x4(
        2,
        [rows as u32, heads as u32, head_dim as u32, width as u32],
    );
    encoder.set_f32x2(3, [(head_dim as f32).powf(-0.5), 1e-6]);
    encoder.dispatch("normalize_qk", rows, grid_heads, 1)?;
    encoder.finish()?;
    q_buffer.read_f32()
}

/// Upload bytes into a fresh device buffer.
fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    device.buffer_from_bytes(bytes).expect("buffer upload")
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

/// Reinterpret a typed slice as its little-endian bytes.
fn bytemuck_f32(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}
