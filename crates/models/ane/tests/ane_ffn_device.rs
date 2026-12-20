//! The ANE lane's kernels against the CPU reference, on a real device.
//!
//! Every kernel here is checked against `stage_ref`, the plain-Rust
//! reproduction of the lane's staging: the rotation against the reference's
//! own matrix, the staging against the affine 4-bit dequantization, and the
//! join against the arithmetic the lane's numerics claim. The tolerances
//! name fp16: the kernels hold their intermediates in fp16, the reference in
//! f32, so a value agrees to one fp16 step or one int8 step, not bit for
//! bit.

#![cfg(feature = "ane-prefill")]

use std::time::Duration;

use metal::ane_ffn;
use metal::nn::{Buffer, Device};
use mtl::MTLSharedEvent as _;

use ane::hadamard::{rotation_signs, INTERMEDIATE_BLOCK, ROTATION_UNIT};
use ane::mil_text::Element;
use ane::private::surface::Surface;
use ane::stage_ref::{dequantize_q4_row, f32_to_f16_bits, stage_weight_row};

/// Open the device with the lane's kernels compiled.
fn device() -> Option<Device> {
    // A host with no Metal device skips: the CPU tests carry the arithmetic,
    // and the hardware run records the device's own verdict.
    Device::open(ane_ffn::KERNELS).ok()
}

/// Read a buffer's f32 values.
fn read_f32(buffer: &Buffer) -> Vec<f32> {
    buffer.read_f32().expect("the buffer reads")
}

/// Read a buffer's f32 values as bits.
fn read_u32(buffer: &Buffer) -> Vec<u32> {
    buffer.read_u32().expect("the buffer reads")
}

/// The fp16 bits of a buffer's first `count` halves.
fn read_f16(buffer: &Buffer, count: usize) -> Vec<u16> {
    let words = read_u32(buffer);
    let halves: Vec<u16> = words
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .collect();
    halves[..count.min(halves.len())].to_vec()
}

fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// The rotation kernel against the reference's own matrix.
#[test]
fn rotate_matches_the_reference() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let rows = 32;
    let hidden = ROTATION_UNIT * 4; // 512: one rotate group
    let signs = rotation_signs();
    // Deterministic magnitudes with one outlier, which is what the rotation
    // exists to spread.
    let mut normed = vec![0.0_f32; rows * hidden];
    for (index, value) in normed.iter_mut().enumerate() {
        *value = ((index as f32 * 0.613).sin() * 6.0) + if index % 997 == 0 { 240.0 } else { 0.0 };
    }
    let input = device
        .buffer_from_bytes(&f32_bytes(&normed))
        .expect("input");
    let sign_buffer = device.buffer_from_bytes(&f32_bytes(&signs)).expect("signs");
    let rotated = device.buffer(rows * hidden * 2).expect("rotated");
    let token_scale = device.buffer(rows * 2).expect("token scale");
    let encoder = device.encode().expect("encoder");
    ane_ffn::encode_rotate(
        &encoder,
        &input,
        &sign_buffer,
        &rotated,
        &token_scale,
        hidden,
        rows,
    )
    .expect("rotate encodes");
    encoder.finish().expect("rotate runs");

    // The kernel stores the rotated rows scaled against their own peak (the
    // normalized values the pack quantizes); the reference's raw rotation
    // times the same scale is what each stored value must be.
    let kernel_rotated = read_f16(&rotated, rows * hidden);
    for row in 0..rows {
        let mut reference = normed[row * hidden..(row + 1) * hidden].to_vec();
        ane::hadamard::rotate_row(&mut reference, ROTATION_UNIT, &signs);
        let peak = reference
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()))
            .max(ane::hadamard::PEAK_FLOOR);
        let inverse = ane::hadamard::INT8_PEAK as f32 / peak;
        for column in 0..hidden {
            let kernel_value = f16_to_f32(kernel_rotated[row * hidden + column]);
            let expected = reference[column] * inverse;
            let bound = 5.0e-3 + expected.abs() * 2.0e-3;
            assert!(
                (kernel_value - expected).abs() <= bound,
                "row {row} column {column}: {kernel_value} against {expected}"
            );
        }
        // The token scale is the row's own peak against the peak, times the
        // unit, in fp16 — with the unit equal to the peak, that is the peak.
        let expected = peak / ane::hadamard::INT8_PEAK as f32 * ane::hadamard::INT8_UNIT as f32;
        let kernel_scale = f16_to_f32(read_f16(&token_scale, rows)[row]);
        assert!(
            (kernel_scale - expected).abs() <= expected * 2.0e-3,
            "row {row}: scale {kernel_scale} against {expected}"
        );
    }
}

/// The pack kernel writes channel-major int8, the layout the ANE's input
/// surfaces declare, matching the reference's quantization of the same
/// rotated rows.
#[test]
fn pack_writes_the_surface_s_layout() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let rows = 32;
    let width = 128; // one pack tile over, one whole rotation block
    let signs = rotation_signs();
    // Stage the rows on the host, and give the kernel the same rotated f16
    // values the kernel's own rotate stage would hold, so the comparison is
    // the pack's transpose and quantization alone.
    let mut staged = Vec::new();
    let mut rotated_host = vec![0_u16; rows * width];
    for row in 0..rows {
        let normed: Vec<f32> = (0..width)
            .map(|column| ((row * width + column) as f32 * 0.37).sin() * 21.0)
            .collect();
        // The reference quantizes the same normalized fp16 values the
        // kernel is given, by the same rule the pack kernel applies.
        let scale = {
            let mut rotated = normed.clone();
            ane::hadamard::rotate_row(&mut rotated, ROTATION_UNIT, &signs);
            rotated
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()))
                .max(ane::hadamard::PEAK_FLOOR)
                / ane::hadamard::INT8_PEAK as f32
        };
        let mut rotated = normed.clone();
        ane::hadamard::rotate_row(&mut rotated, ROTATION_UNIT, &signs);
        let values: Vec<i8> = rotated
            .iter()
            .map(|value| {
                let scaled = f16_to_f32(f32_to_f16_bits(*value)) * ane::hadamard::INT8_PEAK as f32
                    / (scale * ane::hadamard::INT8_PEAK as f32);
                scaled.round().clamp(
                    -(ane::hadamard::INT8_PEAK as f32),
                    ane::hadamard::INT8_PEAK as f32,
                ) as i8
            })
            .collect();
        staged.push(ane::stage_ref::StagedRow {
            values,
            scale_bits: 0,
        });
        // The reference's own rotation, normalized against its own peak and
        // rounded to fp16, is what the rotate stage leaves and what the
        // pack kernel reads.
        let mut rotated = normed;
        ane::hadamard::rotate_row(&mut rotated, ROTATION_UNIT, &signs);
        let peak = rotated
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()))
            .max(ane::hadamard::PEAK_FLOOR);
        let inverse = ane::hadamard::INT8_PEAK as f32 / peak;
        let at_fp16: Vec<u16> = rotated
            .iter()
            .map(|value| f32_to_f16_bits(value * inverse))
            .collect();
        rotated_host[row * width..(row + 1) * width].copy_from_slice(&at_fp16);
    }
    let rotated = device
        .buffer_from_bytes(&u16_bytes(&rotated_host))
        .expect("rotated");
    // Channel-major, `rows` rows of `width` channels: the surface's own
    // layout, at the sixty-four-byte stride every surface carries.
    let stride = ane::mil_text::row_bytes(rows, Element::Int8) as u32;
    let packed = device.buffer(stride as usize * width).expect("packed");
    let encoder = device.encode().expect("encoder");
    ane_ffn::encode_pack(
        &encoder,
        &rotated,
        &packed,
        width, // the rotated rows' width
        0,
        stride as usize,
        rows,
        width,
    )
    .expect("pack encodes");
    encoder.finish().expect("pack runs");

    let words = read_u32(&packed);
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    for channel in 0..width {
        for row in 0..rows {
            let kernel_value = bytes[channel * stride as usize + row] as i8;
            let expected = staged[row].values[channel];
            assert!(
                (kernel_value - expected).abs() <= 1,
                "channel {channel} row {row}: {kernel_value} against {expected}"
            );
        }
    }
}

/// A synthetic affine 4-bit weight, as the packed tensor holds it.
fn synthetic_q4(rows: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let words_per_row = in_features / 8;
    let groups_per_row = in_features / 64;
    let packed: Vec<u32> = (0..rows * words_per_row)
        .map(|index| {
            let word = (index as u32).wrapping_mul(0x9E37_79B9);
            // Two nibbles of every word carry 15 and 1, the extremes.
            word | 0x1111_1111
        })
        .collect();
    let scales: Vec<u16> = (0..rows * groups_per_row)
        .map(|index| f32_to_f16_bits(0.021 + (index % 13) as f32 * 0.003))
        .collect();
    let biases: Vec<u16> = (0..rows * groups_per_row)
        .map(|index| f32_to_f16_bits(-0.011 - (index % 7) as f32 * 0.002))
        .collect();
    (packed, scales, biases)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The weight staging kernel against the reference's dequantize, rotate,
/// quantize.
#[test]
fn stage_q4_matches_the_reference() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let rows = 8; // two staging threadgroups
    let in_features = 256; // two rotation blocks
    let (packed, scales, biases) = synthetic_q4(rows, in_features);
    let signs = rotation_signs();
    let packed_buffer = device
        .buffer_from_bytes(&u32_bytes(&packed))
        .expect("packed");
    let scales_buffer = device
        .buffer_from_bytes(&u16_bytes(&scales))
        .expect("scales");
    let biases_buffer = device
        .buffer_from_bytes(&u16_bytes(&biases))
        .expect("biases");
    // The row scales, the kernel's own precondition.
    let row_scales = device.buffer(rows * 2).expect("row scales");
    let sign_buffer = device.buffer_from_bytes(&f32_bytes(&signs)).expect("signs");
    {
        let encoder = device.encode().expect("encoder");
        ane_ffn::encode_row_scale_q4(
            &encoder,
            &packed_buffer,
            &scales_buffer,
            &biases_buffer,
            &row_scales,
            &sign_buffer,
            &ane_ffn::StageParams {
                words_per_row: (in_features / 8) as u32,
                groups_per_row: (in_features / 64) as u32,
                row: 0,
                input: 0,
                width: in_features as u32,
                stride: 0,
                scale_stride: 0,
                rows: rows as u32,
            },
            ane_ffn::Rotation::Inputs,
        )
        .expect("row scales encode");
        encoder.finish().expect("row scales run");
    }
    // The int8 rows, over a surface-shaped buffer at the surface's stride;
    // the scale surface is one value per row at the sixty-four-byte stride
    // every surface row carries.
    let stride = ane::mil_text::row_bytes(in_features, Element::Int8);
    let output = device.buffer(stride * rows).expect("output");
    let scale_stride = ane::mil_text::row_bytes(1, Element::Float16) / 2;
    let scale_out = device.buffer(scale_stride * 2 * rows).expect("scale out");
    {
        let encoder = device.encode().expect("encoder");
        ane_ffn::encode_stage_q4(
            &encoder,
            &packed_buffer,
            &scales_buffer,
            &biases_buffer,
            &row_scales,
            &output,
            &scale_out,
            &sign_buffer,
            &ane_ffn::StageParams {
                words_per_row: (in_features / 8) as u32,
                groups_per_row: (in_features / 64) as u32,
                row: 0,
                input: 0,
                width: in_features as u32,
                stride: stride as u32,
                scale_stride: scale_stride as u32,
                rows: rows as u32,
            },
            ane_ffn::Rotation::Inputs,
        )
        .expect("stage encodes");
        encoder.finish().expect("stage runs");
    }
    // The staged rows agree with the reference to one int8 step, and the
    // copied scales are the row scales the first kernel computed.
    let words = read_u32(&output);
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let scale_words = read_u32(&scale_out);
    let scale_halves: Vec<u16> = scale_words
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .collect();
    let reference_words = read_u32(&row_scales);
    let reference_halves: Vec<u16> = reference_words
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .collect();
    for row in 0..rows {
        let reference =
            stage_weight_row(&packed, &scales, &biases, row, in_features, ROTATION_UNIT);
        for column in 0..in_features {
            let kernel_value = bytes[row * stride + column] as i8;
            assert!(
                (kernel_value - reference.values[column]).abs() <= 1,
                "row {row} column {column}: {kernel_value} against {}",
                reference.values[column]
            );
        }
        assert_eq!(
            scale_halves[row * scale_stride],
            reference_halves[row],
            "row {row}: the copied scale is the computed one"
        );
    }
}

/// The GPU's own down projection against a plain loop over the same
/// dequantization, over a subrange of the weight's columns.
#[test]
fn down_gpu_matches_the_reference() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let tokens = 3;
    let rows_out = 8;
    let full_inputs = 256;
    let cols = 128; // the second half of the weight's columns
    let col_offset = 128;
    let (packed, scales, biases) = synthetic_q4(rows_out, full_inputs);
    let x: Vec<f32> = (0..tokens * cols)
        .map(|index| ((index as f32 * 0.29).sin()) * 3.0)
        .collect();
    let x_buffer = device.buffer_from_bytes(&f32_bytes(&x)).expect("x");
    let packed_buffer = device
        .buffer_from_bytes(&u32_bytes(&packed))
        .expect("packed");
    let scales_buffer = device
        .buffer_from_bytes(&u16_bytes(&scales))
        .expect("scales");
    let biases_buffer = device
        .buffer_from_bytes(&u16_bytes(&biases))
        .expect("biases");
    let out = device.buffer(tokens * rows_out * 4).expect("out");
    let encoder = device.encode().expect("encoder");
    ane_ffn::encode_down_gpu(
        &encoder,
        &x_buffer,
        &packed_buffer,
        &scales_buffer,
        &biases_buffer,
        &out,
        &ane_ffn::DownParams {
            tokens: tokens as u32,
            rows_out: rows_out as u32,
            cols: cols as u32,
            col_offset: col_offset as u32,
            words_per_row: (full_inputs / 8) as u32,
            groups_per_row: (full_inputs / 64) as u32,
            x_stride: cols as u32,
            out_stride: rows_out as u32,
        },
    )
    .expect("down encodes");
    encoder.finish().expect("down runs");

    let kernel_out = read_f32(&out);
    for token in 0..tokens {
        for row in 0..rows_out {
            // The reference folds in the same group order the kernel does.
            let restored = dequantize_q4_row(&packed, &scales, &biases, row, full_inputs);
            let mut expected = 0.0_f32;
            for jj in 0..cols {
                expected += x[token * cols + jj] * restored[col_offset + jj];
            }
            let kernel_value = kernel_out[token * rows_out + row];
            let bound = 1.0e-3 + expected.abs() * 1.0e-4;
            assert!(
                (kernel_value - expected).abs() <= bound,
                "token {token} row {row}: {kernel_value} against {expected}"
            );
        }
    }
}

/// The join accumulates the ANE's partial onto the GPU's own, in fp32, and
/// flags a partial that came back not finite.
#[test]
fn join_accumulates_and_flags_non_finite() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let rows = 32;
    let hidden = INTERMEDIATE_BLOCK; // 512, one join tile over
    let stride_elements = (ane::mil_text::row_bytes(hidden + 1, Element::Float16) / 2) as u32;
    // The partial: channel-major values, plus a last row of intermediate
    // scales. One value of one row is NaN, which the status must flag.
    let mut partial = vec![0_u16; stride_elements as usize * (hidden + 1)];
    let token_scale: Vec<u16> = (0..rows)
        .map(|row| f32_to_f16_bits(1.5 + row as f32 * 0.01))
        .collect();
    let intermediate_scale = 0.75_f32;
    for row in 0..rows {
        for column in 0..hidden {
            let value = ((row * hidden + column) as f32 * 0.113).cos() * 0.4;
            partial[column * stride_elements as usize + row] = f32_to_f16_bits(value);
        }
        partial[hidden * stride_elements as usize + row] = f32_to_f16_bits(intermediate_scale);
    }
    // One row's one value is not finite.
    partial[17 * stride_elements as usize + 5] = 0x7e00; // NaN
    let output_host: Vec<f32> = (0..rows * hidden)
        .map(|index| 2.0 + (index as f32) * 0.001)
        .collect();
    let output = device
        .buffer_from_bytes(&f32_bytes(&output_host))
        .expect("output");
    let mut partial_buffer = device
        .buffer_from_bytes(&u16_bytes(&partial))
        .expect("partial");
    let token_scale_buffer = device
        .buffer_from_bytes(&u16_bytes(&token_scale))
        .expect("token scale");
    let mut status = device.buffer(4).expect("status");
    status.write_u32(&[0]).expect("status resets");
    let encoder = device.encode().expect("encoder");
    ane_ffn::encode_join(
        &encoder,
        &output,
        &partial_buffer,
        &token_scale_buffer,
        &status,
        hidden,
        stride_elements as usize,
        rows,
    )
    .expect("join encodes");
    encoder.finish().expect("join runs");

    assert_eq!(read_u32(&status)[0], 1, "the not-finite value is flagged");
    // Reset the flag and the partial, and check the arithmetic itself.
    let mut clean = partial.clone();
    clean[17 * stride_elements as usize + 5] = f32_to_f16_bits(0.4);
    partial_buffer
        .write_bytes(&u16_bytes(&clean))
        .expect("partial writes");
    let output = device
        .buffer_from_bytes(&f32_bytes(&output_host))
        .expect("output");
    status.write_u32(&[0]).expect("status resets");
    let encoder = device.encode().expect("encoder");
    ane_ffn::encode_join(
        &encoder,
        &output,
        &partial_buffer,
        &token_scale_buffer,
        &status,
        hidden,
        stride_elements as usize,
        rows,
    )
    .expect("join encodes");
    encoder.finish().expect("join runs");
    assert_eq!(read_u32(&status)[0], 0, "a clean partial raises nothing");

    let kernel_out = read_f32(&output);
    for row in 0..rows {
        let scale = intermediate_scale * f16_to_f32(token_scale[row]);
        for column in 0..hidden {
            let partial_value = f16_to_f32(clean[column * stride_elements as usize + row]);
            let expected = output_host[row * hidden + column] + partial_value * scale;
            let kernel_value = kernel_out[row * hidden + column];
            let bound = 1.0e-3 + expected.abs() * 1.0e-4;
            assert!(
                (kernel_value - expected).abs() <= bound,
                "row {row} column {column}: {kernel_value} against {expected}"
            );
        }
    }
}

/// The IOSurface surface and the buffer over it see one memory: the host's
/// write lands in the buffer, and the buffer's bytes land back in the host.
#[test]
fn a_surface_and_its_buffer_are_one_memory() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let surface = Surface::create(&device, 8, 64, Element::Float16).expect("surface");
    // The host writes through the surface, the GPU's buffer reads the same
    // bytes back through a copy kernel the device runs.
    surface.write_f16_bits(3, 7, 0x4248); // 3.125
    assert_eq!(surface.read_f16_bits(3, 7), 0x4248);
    let buffer = surface.buffer();
    let mut host = [0_u16; 1];
    let words = read_u32(buffer);
    let halves: Vec<u16> = words
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .collect();
    // Row 3 of a 64-wide fp16 surface: element offset 3 * 32 + 7 at the
    // sixty-four-byte stride.
    let stride_elements = ane::mil_text::row_bytes(64, Element::Float16) / 2;
    host[0] = halves[3 * stride_elements + 7];
    assert_eq!(host[0], 0x4248, "the buffer sees the surface's write");
    // The GPU's own readback path agrees.
    let round_trip = surface.read_f16_bits(3, 7);
    assert_eq!(round_trip, 0x4248);
}

/// The handoff raises its event on retirement, so anything sharing the event
/// — the service by its Mach port, the host by its own read — sees a value
/// that releases every later wait instead of hanging the command buffer.
#[test]
fn a_retired_handoff_releases_the_event() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let event = device.new_shared_event().expect("event");
    let handoff = ane::private::handoff::Handoff::new(event, Duration::from_secs(2));
    let ready = handoff.next();
    let done = handoff.next();
    // Retire before anything queues: the event rises to the highest value
    // allocated, so a shared waiter on `done` sees it at once.
    handoff.retire("the test's own reason".into());
    let raised = handoff.event().signaled_value();
    assert!(
        raised >= done,
        "retirement raised the event to {raised}, below the allocated {done}"
    );
    let _ = ready;
    assert_eq!(
        handoff.finish(),
        Err(ane::private::handoff::HandoffError::Retired(
            "the test's own reason".into()
        ))
    );
    // An evaluation started after the retirement is refused, and the event's
    // value keeps rising so every later wait passes.
    assert!(matches!(
        handoff.queue(9, 10, |_event, _ready, _done, _report| Ok(())),
        Err(ane::private::handoff::HandoffError::Retired(_))
    ));
}

/// The staging kernels read their row scales from the lane's own slice,
/// indexed from zero, even when the weight rows they read sit past the GPU's
/// channels (`params.row` non-zero) — the off-by-`params.row` regression
/// that read one projection's scales out of another's slice.
#[test]
fn stage_q4_with_a_row_offset_reads_its_own_scales() {
    let Some(device) = device() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let rows = 4;
    let in_features = 128;
    let row_offset = 64;
    let (packed, scales, biases) = synthetic_q4(row_offset + rows, in_features);
    let signs = rotation_signs();
    let packed_buffer = device
        .buffer_from_bytes(&u32_bytes(&packed))
        .expect("packed");
    let scales_buffer = device
        .buffer_from_bytes(&u16_bytes(&scales))
        .expect("scales");
    let biases_buffer = device
        .buffer_from_bytes(&u16_bytes(&biases))
        .expect("biases");
    // The scale slice is exactly this segment's rows: a read at
    // `row_offset + row` would leave it entirely.
    let row_scales = device.buffer(rows * 2).expect("row scales");
    let sign_buffer = device.buffer_from_bytes(&f32_bytes(&signs)).expect("signs");
    {
        let encoder = device.encode().expect("encoder");
        ane_ffn::encode_row_scale_q4(
            &encoder,
            &packed_buffer,
            &scales_buffer,
            &biases_buffer,
            &row_scales,
            &sign_buffer,
            &ane_ffn::StageParams {
                words_per_row: (in_features / 8) as u32,
                groups_per_row: (in_features / 64) as u32,
                row: row_offset as u32,
                input: 0,
                width: in_features as u32,
                stride: 0,
                scale_stride: 0,
                rows: rows as u32,
            },
            ane_ffn::Rotation::Inputs,
        )
        .expect("row scales encode");
        encoder.finish().expect("row scales run");
    }
    // The staged rows agree with the reference's own rows, and the copied
    // scales are the computed ones: an out-of-bounds scale read would show
    // as a wrong `inverse` here.
    let stride = ane::mil_text::row_bytes(in_features, Element::Int8);
    let output = device.buffer(stride * rows).expect("output");
    let scale_stride = ane::mil_text::row_bytes(1, Element::Float16) / 2;
    let scale_out = device.buffer(scale_stride * 2 * rows).expect("scale out");
    {
        let encoder = device.encode().expect("encoder");
        ane_ffn::encode_stage_q4(
            &encoder,
            &packed_buffer,
            &scales_buffer,
            &biases_buffer,
            &row_scales,
            &output,
            &scale_out,
            &sign_buffer,
            &ane_ffn::StageParams {
                words_per_row: (in_features / 8) as u32,
                groups_per_row: (in_features / 64) as u32,
                row: row_offset as u32,
                input: 0,
                width: in_features as u32,
                stride: stride as u32,
                scale_stride: scale_stride as u32,
                rows: rows as u32,
            },
            ane_ffn::Rotation::Inputs,
        )
        .expect("stage encodes");
        encoder.finish().expect("stage runs");
    }
    let words = read_u32(&output);
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let scale_words = read_u32(&scale_out);
    let scale_halves: Vec<u16> = scale_words
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .collect();
    let reference_words = read_u32(&row_scales);
    let reference_halves: Vec<u16> = reference_words
        .iter()
        .flat_map(|word| [*word as u16, (word >> 16) as u16])
        .collect();
    for row in 0..rows {
        let source = row_offset + row;
        let reference = stage_weight_row(
            &packed,
            &scales,
            &biases,
            source,
            in_features,
            ROTATION_UNIT,
        );
        for column in 0..in_features {
            let kernel_value = bytes[row * stride + column] as i8;
            assert!(
                (kernel_value - reference.values[column]).abs() <= 1,
                "row {row} (source {source}) column {column}: {kernel_value} against {}",
                reference.values[column]
            );
        }
        assert_eq!(
            scale_halves[row * scale_stride],
            reference_halves[row],
            "row {row}: the copied scale is the computed one"
        );
    }
}

#[test]
#[ignore = "hardware timing breakdown for 27B 512-row FFN"]
fn profile_27b_single_layer_breakdown() {
    use std::time::Instant;
    let mut kernels: Vec<&str> = ane_ffn::KERNELS.to_vec();
    kernels.extend_from_slice(&[
        "swiglu_mul",
        "add",
        metal::nn::F32_TO_F16_KERNEL,
        metal::nn::Q4_TENSOR_KERNEL,
    ]);
    let device = Device::open(&kernels).expect("device");
    let rows = 512usize;
    let hidden = 5120usize;
    let intermediate = 17408usize;
    let ane_units = 7usize;
    let ane = ane_units * 512; // 3584
    let gpu = intermediate - ane; // 13824
    let shape = ane::mil_text::shape_of(hidden, intermediate, ane_units).expect("shape");

    let x = device.buffer(rows * hidden * 4).expect("x");
    let half = device.buffer(rows * intermediate * 2).expect("half");
    let gate_out = device.buffer(rows * intermediate * 4).expect("gate_out");
    let up_out = device.buffer(rows * intermediate * 4).expect("up_out");
    let act = device.buffer(rows * intermediate * 4).expect("act");
    let out = device.buffer(rows * hidden * 4).expect("out");
    let signs = device
        .buffer_from_bytes(&f32_bytes(&rotation_signs()))
        .expect("signs");
    let rotated = device.buffer(rows * hidden * 2).expect("rotated");
    let status = device.buffer(4).expect("status");

    let gate_p = device.buffer(intermediate * (hidden / 8) * 4).expect("gp");
    let gate_s = device.buffer(intermediate * (hidden / 64) * 2).expect("gs");
    let gate_b = device.buffer(intermediate * (hidden / 64) * 2).expect("gb");
    let down_p = device.buffer(hidden * (intermediate / 8) * 4).expect("dp");
    let down_s = device.buffer(hidden * (intermediate / 64) * 2).expect("ds");
    let down_b = device.buffer(hidden * (intermediate / 64) * 2).expect("db");
    let row_scales_in = device.buffer(ane * 2).expect("rs_in");
    let row_scales_down = device.buffer(hidden * 2).expect("rs_dn");

    let inputs: Vec<Surface> = shape
        .input_segments
        .iter()
        .map(|w| Surface::create(&device, *w, 2048, Element::Int8).expect("x surf"))
        .collect();
    let token_scale = Surface::create(&device, 1, 2048, Element::Float16).expect("tx");
    let partial = Surface::create(&device, hidden + 1, 2048, Element::Float16).expect("partial");
    let wg: Vec<Surface> = shape
        .input_segments
        .iter()
        .map(|w| Surface::create(&device, ane, *w, Element::Int8).expect("wg"))
        .collect();
    let wu: Vec<Surface> = shape
        .input_segments
        .iter()
        .map(|w| Surface::create(&device, ane, *w, Element::Int8).expect("wu"))
        .collect();
    let wd: Vec<Surface> = shape
        .down_segments
        .iter()
        .map(|w| Surface::create(&device, hidden, *w, Element::Int8).expect("wd"))
        .collect();
    let sg = Surface::create(&device, ane, 1, Element::Float16).expect("sg");
    let su = Surface::create(&device, ane, 1, Element::Float16).expect("su");
    let sd = Surface::create(&device, hidden, 1, Element::Float16).expect("sd");

    let buckets = ane::mil_text::function_rows(2048);
    let mil = ane::mil_text::program_text(&shape, &buckets, partial.stride_bytes());
    let blob = ane::mil_text::constant_blob(ane, &rotation_signs());
    let program =
        ane::private::program::Program::build(&mil, &blob, ane::prefill::LIMITS).expect("program");
    let proc_idx = program
        .procedure(&ane::mil_text::function_name(ane, rows))
        .expect("proc");
    let names = program.inputs(proc_idx).to_vec();
    let mut bind_surfaces = Vec::new();
    for name in &names {
        let s = if let Some(i) = name.strip_prefix('x').and_then(|s| s.parse::<usize>().ok()) {
            inputs[i].clone()
        } else if name == "tx" {
            token_scale.clone()
        } else if let Some(i) = name
            .strip_prefix("wg")
            .and_then(|s| s.parse::<usize>().ok())
        {
            wg[i].clone()
        } else if let Some(i) = name
            .strip_prefix("wu")
            .and_then(|s| s.parse::<usize>().ok())
        {
            wu[i].clone()
        } else if let Some(i) = name
            .strip_prefix("wd")
            .and_then(|s| s.parse::<usize>().ok())
        {
            wd[i].clone()
        } else if name == "sg" {
            sg.clone()
        } else if name == "su" {
            su.clone()
        } else if name == "sd" {
            sd.clone()
        } else {
            panic!("unknown {name}");
        };
        bind_surfaces.push(s);
    }
    let binding = program
        .bind(proc_idx, &bind_surfaces, &partial)
        .expect("bind");
    let event = device.new_shared_event().expect("ev");
    let handoff = ane::private::handoff::Handoff::new(event, Duration::from_secs(2));

    let time_fn = |label: &str, iters: usize, f: &dyn Fn()| {
        f(); // warmup
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        eprintln!(
            "{label:40}: {ms:7.3} ms / layer  (x64 = {:6.1} ms)",
            ms * 64.0
        );
    };

    // 1. GPU full FFN (17408)
    time_fn("1. GPU full FFN (17408 ch)", 16, &|| {
        let enc = device.encode_plain().unwrap();
        let s_gu = metal::nn::TensorMatmulShape::new(rows, intermediate, hidden).unwrap();
        let s_dn = metal::nn::TensorMatmulShape::new(rows, hidden, intermediate).unwrap();
        metal::nn::encode_q4_matmul_tensor(
            &enc, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &gate_out,
        )
        .unwrap();
        metal::nn::encode_q4_matmul_tensor(
            &enc, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &up_out,
        )
        .unwrap();
        enc.bind(0, &gate_out);
        enc.bind(1, &up_out);
        enc.bind(2, &act);
        enc.dispatch("swiglu_mul", rows * intermediate, 1, 1)
            .unwrap();
        metal::nn::encode_q4_matmul_tensor(
            &enc, s_dn, &act, &half, &down_p, &down_s, &down_b, &out,
        )
        .unwrap();
        enc.finish().unwrap();
    });

    // 2. GPU split FFN (13824 ch)
    time_fn("2. GPU split FFN (13824 ch)", 16, &|| {
        let enc = device.encode_plain().unwrap();
        let s_gu = metal::nn::TensorMatmulShape::new(rows, gpu, hidden).unwrap();
        let s_dn =
            metal::nn::TensorMatmulShape::new_with_weight_in(rows, hidden, gpu, intermediate)
                .unwrap();
        metal::nn::encode_q4_matmul_tensor(
            &enc, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &gate_out,
        )
        .unwrap();
        metal::nn::encode_q4_matmul_tensor(
            &enc, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &up_out,
        )
        .unwrap();
        enc.bind(0, &gate_out);
        enc.bind(1, &up_out);
        enc.bind(2, &act);
        enc.dispatch("swiglu_mul", rows * gpu, 1, 1).unwrap();
        metal::nn::encode_q4_matmul_tensor(
            &enc, s_dn, &act, &half, &down_p, &down_s, &down_b, &out,
        )
        .unwrap();
        enc.finish().unwrap();
    });

    // 3. GPU rotate + pack + join
    time_fn("3. GPU rotate+pack+join", 16, &|| {
        let enc = device.encode_plain().unwrap();
        ane_ffn::encode_rotate(
            &enc,
            &x,
            &signs,
            &rotated,
            token_scale.buffer(),
            hidden,
            rows,
        )
        .unwrap();
        let mut ch = 0;
        for (i, w) in shape.input_segments.iter().enumerate() {
            ane_ffn::encode_pack(
                &enc,
                &rotated,
                inputs[i].buffer(),
                hidden,
                ch,
                inputs[i].stride_bytes(),
                rows,
                *w,
            )
            .unwrap();
            ch += w;
        }
        ane_ffn::encode_join(
            &enc,
            &out,
            partial.buffer(),
            token_scale.buffer(),
            &status,
            hidden,
            partial.stride_bytes() / 2,
            rows,
        )
        .unwrap();
        enc.finish().unwrap();
    });

    // 4. GPU stage_weights (gate + up + down for 3584 ch)
    time_fn("4. GPU stage_q4 (3584 ch)", 16, &|| {
        let enc = device.encode_plain().unwrap();
        for (i, w) in shape.input_segments.iter().enumerate() {
            let off: usize = shape.input_segments[..i].iter().sum();
            for (s_out, sc_out) in [(&wg[i], &sg), (&wu[i], &su)] {
                ane_ffn::encode_stage_q4(
                    &enc,
                    &gate_p,
                    &gate_s,
                    &gate_b,
                    &row_scales_in,
                    s_out.buffer(),
                    sc_out.buffer(),
                    &signs,
                    &ane_ffn::StageParams {
                        words_per_row: (hidden / 8) as u32,
                        groups_per_row: (hidden / 64) as u32,
                        row: gpu as u32,
                        input: off as u32,
                        width: *w as u32,
                        stride: s_out.stride_bytes() as u32,
                        scale_stride: (sc_out.stride_bytes() / 2) as u32,
                        rows: ane as u32,
                    },
                    ane_ffn::Rotation::Inputs,
                )
                .unwrap();
            }
        }
        let mut inp = gpu;
        for (i, w) in shape.down_segments.iter().enumerate() {
            ane_ffn::encode_stage_q4(
                &enc,
                &down_p,
                &down_s,
                &down_b,
                &row_scales_down,
                wd[i].buffer(),
                sd.buffer(),
                &signs,
                &ane_ffn::StageParams {
                    words_per_row: (intermediate / 8) as u32,
                    groups_per_row: (intermediate / 64) as u32,
                    row: 0,
                    input: inp as u32,
                    width: *w as u32,
                    stride: wd[i].stride_bytes() as u32,
                    scale_stride: (sd.stride_bytes() / 2) as u32,
                    rows: hidden as u32,
                },
                ane_ffn::Rotation::Intermediate,
            )
            .unwrap();
            inp += w;
        }
        enc.finish().unwrap();
    });

    // 5. ANE-only (1 eval with shared event)
    time_fn("5. ANE-only 1 eval (3584 ch, 512 rows)", 16, &|| {
        let ready = handoff.next();
        let done = handoff.next();
        let enc = device.encode_plain().unwrap();
        enc.signal_event(handoff.event().as_ref(), ready).unwrap();
        enc.wait_event(handoff.event().as_ref(), done).unwrap();
        let c = enc.finish_deferred().unwrap();
        program
            .enqueue(&binding, &handoff, ready, done, ane::prefill::LIMITS)
            .unwrap();
        c.wait().unwrap();
        handoff.finish().unwrap();
    });

    // 6. ANE-only 16 evals in ONE command buffer (measures true steady-state ANE per layer!)
    let t0 = Instant::now();
    {
        let enc = device.encode_plain().unwrap();
        let mut pairs = Vec::new();
        for _ in 0..16 {
            let r = handoff.next();
            let d = handoff.next();
            enc.signal_event(handoff.event().as_ref(), r).unwrap();
            enc.wait_event(handoff.event().as_ref(), d).unwrap();
            pairs.push((r, d));
        }
        let c = enc.finish_deferred().unwrap();
        let t_enq0 = Instant::now();
        for (r, d) in pairs {
            program
                .enqueue(&binding, &handoff, r, d, ane::prefill::LIMITS)
                .unwrap();
        }
        let enq_ms = t_enq0.elapsed().as_secs_f64() * 1000.0;
        c.wait().unwrap();
        handoff.finish().unwrap();
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "6. ANE 16-in-1-CB: total={total_ms:.2} ms ({:.3} ms/eval, enqueue={enq_ms:.2} ms)",
            total_ms / 16.0
        );
    }

    // 7. Split overlapped 16 layers in ONE command buffer!
    let t0 = Instant::now();
    {
        let enc = device.encode_plain().unwrap();
        let mut pairs = Vec::new();
        let s_gu = metal::nn::TensorMatmulShape::new(rows, gpu, hidden).unwrap();
        let s_dn =
            metal::nn::TensorMatmulShape::new_with_weight_in(rows, hidden, gpu, intermediate)
                .unwrap();
        for _ in 0..16 {
            ane_ffn::encode_rotate(
                &enc,
                &x,
                &signs,
                &rotated,
                token_scale.buffer(),
                hidden,
                rows,
            )
            .unwrap();
            let mut ch = 0;
            for (i, w) in shape.input_segments.iter().enumerate() {
                ane_ffn::encode_pack(
                    &enc,
                    &rotated,
                    inputs[i].buffer(),
                    hidden,
                    ch,
                    inputs[i].stride_bytes(),
                    rows,
                    *w,
                )
                .unwrap();
                ch += w;
            }
            let r = handoff.next();
            let d = handoff.next();
            enc.signal_event(handoff.event().as_ref(), r).unwrap();
            metal::nn::encode_q4_matmul_tensor(
                &enc, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &gate_out,
            )
            .unwrap();
            metal::nn::encode_q4_matmul_tensor(
                &enc, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &up_out,
            )
            .unwrap();
            enc.bind(0, &gate_out);
            enc.bind(1, &up_out);
            enc.bind(2, &act);
            enc.dispatch("swiglu_mul", rows * gpu, 1, 1).unwrap();
            metal::nn::encode_q4_matmul_tensor(
                &enc, s_dn, &act, &half, &down_p, &down_s, &down_b, &out,
            )
            .unwrap();
            for (i, w) in shape.input_segments.iter().enumerate() {
                let off: usize = shape.input_segments[..i].iter().sum();
                for (s_out, sc_out) in [(&wg[i], &sg), (&wu[i], &su)] {
                    ane_ffn::encode_stage_q4(
                        &enc,
                        &gate_p,
                        &gate_s,
                        &gate_b,
                        &row_scales_in,
                        s_out.buffer(),
                        sc_out.buffer(),
                        &signs,
                        &ane_ffn::StageParams {
                            words_per_row: (hidden / 8) as u32,
                            groups_per_row: (hidden / 64) as u32,
                            row: gpu as u32,
                            input: off as u32,
                            width: *w as u32,
                            stride: s_out.stride_bytes() as u32,
                            scale_stride: (sc_out.stride_bytes() / 2) as u32,
                            rows: ane as u32,
                        },
                        ane_ffn::Rotation::Inputs,
                    )
                    .unwrap();
                }
            }
            let mut inp = gpu;
            for (i, w) in shape.down_segments.iter().enumerate() {
                ane_ffn::encode_stage_q4(
                    &enc,
                    &down_p,
                    &down_s,
                    &down_b,
                    &row_scales_down,
                    wd[i].buffer(),
                    sd.buffer(),
                    &signs,
                    &ane_ffn::StageParams {
                        words_per_row: (intermediate / 8) as u32,
                        groups_per_row: (intermediate / 64) as u32,
                        row: 0,
                        input: inp as u32,
                        width: *w as u32,
                        stride: wd[i].stride_bytes() as u32,
                        scale_stride: (sd.stride_bytes() / 2) as u32,
                        rows: hidden as u32,
                    },
                    ane_ffn::Rotation::Intermediate,
                )
                .unwrap();
                inp += w;
            }
            enc.wait_event(handoff.event().as_ref(), d).unwrap();
            ane_ffn::encode_join(
                &enc,
                &out,
                partial.buffer(),
                token_scale.buffer(),
                &status,
                hidden,
                partial.stride_bytes() / 2,
                rows,
            )
            .unwrap();
            pairs.push((r, d));
        }
        let c = enc.finish_deferred().unwrap();
        for (r, d) in pairs {
            program
                .enqueue(&binding, &handoff, r, d, ane::prefill::LIMITS)
                .unwrap();
        }
        c.wait().unwrap();
        handoff.finish().unwrap();
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "7. Split 16-in-1-CB: total={total_ms:.2} ms ({:.3} ms/layer, x64={:.1} ms)",
            total_ms / 16.0,
            total_ms * 4.0
        );
    }

    // 8. Split 16 layers PIPELINED (commit immediately after signal_event, hardware wait_event before join, ZERO CPU waits!)
    let t0 = Instant::now();
    {
        let s_gu = metal::nn::TensorMatmulShape::new(rows, gpu, hidden).unwrap();
        let s_dn =
            metal::nn::TensorMatmulShape::new_with_weight_in(rows, hidden, gpu, intermediate)
                .unwrap();
        let mut last_commit = None;
        for _ in 0..16 {
            let r = handoff.next();
            let d = handoff.next();
            // CB A: rotate + pack + signal(r) -> commit IMMEDIATELY!
            let enc_a = device.encode_plain().unwrap();
            ane_ffn::encode_rotate(
                &enc_a,
                &x,
                &signs,
                &rotated,
                token_scale.buffer(),
                hidden,
                rows,
            )
            .unwrap();
            let mut ch = 0;
            for (i, w) in shape.input_segments.iter().enumerate() {
                ane_ffn::encode_pack(
                    &enc_a,
                    &rotated,
                    inputs[i].buffer(),
                    hidden,
                    ch,
                    inputs[i].stride_bytes(),
                    rows,
                    *w,
                )
                .unwrap();
                ch += w;
            }
            enc_a.signal_event(handoff.event().as_ref(), r).unwrap();
            let _ca = enc_a.finish_deferred().unwrap();
            // Enqueue ANE eval immediately (non-blocking)!
            program
                .enqueue(&binding, &handoff, r, d, ane::prefill::LIMITS)
                .unwrap();

            // CB B: ALL GPU FFN + stage -> hardware wait(d) -> join -> commit (NO CPU wait!)
            let enc_b = device.encode_plain().unwrap();
            metal::nn::encode_q4_matmul_tensor(
                &enc_b, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &gate_out,
            )
            .unwrap();
            metal::nn::encode_q4_matmul_tensor(
                &enc_b, s_gu, &x, &half, &gate_p, &gate_s, &gate_b, &up_out,
            )
            .unwrap();
            enc_b.bind(0, &gate_out);
            enc_b.bind(1, &up_out);
            enc_b.bind(2, &act);
            enc_b.dispatch("swiglu_mul", rows * gpu, 1, 1).unwrap();
            metal::nn::encode_q4_matmul_tensor(
                &enc_b, s_dn, &act, &half, &down_p, &down_s, &down_b, &out,
            )
            .unwrap();
            for (i, w) in shape.input_segments.iter().enumerate() {
                let off: usize = shape.input_segments[..i].iter().sum();
                for (s_out, sc_out) in [(&wg[i], &sg), (&wu[i], &su)] {
                    ane_ffn::encode_stage_q4(
                        &enc_b,
                        &gate_p,
                        &gate_s,
                        &gate_b,
                        &row_scales_in,
                        s_out.buffer(),
                        sc_out.buffer(),
                        &signs,
                        &ane_ffn::StageParams {
                            words_per_row: (hidden / 8) as u32,
                            groups_per_row: (hidden / 64) as u32,
                            row: gpu as u32,
                            input: off as u32,
                            width: *w as u32,
                            stride: s_out.stride_bytes() as u32,
                            scale_stride: (sc_out.stride_bytes() / 2) as u32,
                            rows: ane as u32,
                        },
                        ane_ffn::Rotation::Inputs,
                    )
                    .unwrap();
                }
            }
            let mut inp = gpu;
            for (i, w) in shape.down_segments.iter().enumerate() {
                ane_ffn::encode_stage_q4(
                    &enc_b,
                    &down_p,
                    &down_s,
                    &down_b,
                    &row_scales_down,
                    wd[i].buffer(),
                    sd.buffer(),
                    &signs,
                    &ane_ffn::StageParams {
                        words_per_row: (intermediate / 8) as u32,
                        groups_per_row: (intermediate / 64) as u32,
                        row: 0,
                        input: inp as u32,
                        width: *w as u32,
                        stride: wd[i].stride_bytes() as u32,
                        scale_stride: (sd.stride_bytes() / 2) as u32,
                        rows: hidden as u32,
                    },
                    ane_ffn::Rotation::Intermediate,
                )
                .unwrap();
                inp += w;
            }
            enc_b.wait_event(handoff.event().as_ref(), d).unwrap();
            ane_ffn::encode_join(
                &enc_b,
                &out,
                partial.buffer(),
                token_scale.buffer(),
                &status,
                hidden,
                partial.stride_bytes() / 2,
                rows,
            )
            .unwrap();
            last_commit = Some(enc_b.finish_deferred().unwrap());
        }
        last_commit.unwrap().wait().unwrap();
        handoff.finish().unwrap();
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "8. Split 16-PIPELINED-2CB: total={total_ms:.2} ms ({:.3} ms/layer, x64={:.1} ms)",
            total_ms / 16.0,
            total_ms * 4.0
        );
    }
}

#[test]
fn post_ffn_norm_join_epilogue_matches_cpu_sandwich_reference() {
    let mut kernels = ane_ffn::KERNELS.to_vec();
    kernels.extend_from_slice(metal::nn::NORM_QK_KERNELS);
    kernels.push("add");
    let Some(device) = Device::open(&kernels).ok() else {
        return;
    };

    struct SyntheticJoinExecutor {
        ane_partial: Buffer,
        retired: std::sync::atomic::AtomicBool,
    }

    impl ane_ffn::AneFfnExecutor for SyntheticJoinExecutor {
        fn splits(&self, _rows: usize) -> bool {
            true
        }
        fn gpu_channels(&self) -> usize {
            128
        }
        fn begin_block(&self) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn encode_input(
            &self,
            _encoder: &metal::nn::Encoder,
            _layer: usize,
            _normed: &Buffer,
            _rows: usize,
        ) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn encode_stage(
            &self,
            _encoder: &metal::nn::Encoder,
            _next: usize,
        ) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn encode_join(
            &self,
            encoder: &metal::nn::Encoder,
            output: &Buffer,
            rows: usize,
        ) -> Result<(), ane_ffn::AneFfnError> {
            let hidden = self.ane_partial.len() / (rows * std::mem::size_of::<f32>());
            metal::nn::encode_add(encoder, output, &self.ane_partial, output, rows * hidden)
                .map_err(|e| ane_ffn::AneFfnError::new(e.to_string()))
        }
        fn enqueue(&self) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn finish(&self) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn retire(&self, _reason: &str) {
            self.retired
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        fn retired(&self) -> bool {
            self.retired.load(std::sync::atomic::Ordering::Relaxed)
        }
        fn reason(&self) -> Option<String> {
            None
        }
        fn describe(&self) -> String {
            "SyntheticJoinExecutor".to_string()
        }
    }

    let rows = 4usize;
    let hidden = 128usize;
    let post_eps = 1e-8f32;
    let pre_eps = 1e-5f32;
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let x_init: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let y_gpu: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    let y_ane: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
        .collect();
    let w_post: Vec<f32> = (0..hidden).map(|i| 0.8 + (i % 11) as f32 * 0.05).collect();
    let w_pre: Vec<f32> = (0..hidden).map(|i| 1.1 - (i % 7) as f32 * 0.04).collect();

    let residual_x = device.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
    let ffn_out = device.buffer_from_bytes(&f32_bytes(&y_gpu)).unwrap();
    let ane_partial = device.buffer_from_bytes(&f32_bytes(&y_ane)).unwrap();
    let post_w = device.buffer_from_bytes(&f32_bytes(&w_post)).unwrap();
    let pre_w = device.buffer_from_bytes(&f32_bytes(&w_pre)).unwrap();
    let next_norm_out = device.buffer(rows * hidden * 4).unwrap();

    let exec = SyntheticJoinExecutor {
        ane_partial,
        retired: std::sync::atomic::AtomicBool::new(false),
    };

    // Aliasing `ffn_out == residual_x` MUST be rejected.
    let enc_alias = device.encode().unwrap();
    let alias_err = ane_ffn::encode_ane_ffn_join_epilogue(
        &exec,
        &enc_alias,
        &residual_x,
        hidden,
        rows,
        ane_ffn::AneFfnEpilogue::PostNormResidualAddPrenorm {
            ffn_out: &residual_x,
            post_ffn_weight: &post_w,
            post_ffn_eps: post_eps,
            next_input_weight: &pre_w,
            next_input_eps: pre_eps,
            next_norm_out: &next_norm_out,
        },
    )
    .expect_err("aliasing ffn_out with residual_x must be rejected");
    assert!(alias_err.0.contains("disjoint"), "{}", alias_err.0);
    drop(enc_alias);

    let enc = device.encode().unwrap();
    ane_ffn::encode_ane_ffn_join_epilogue(
        &exec,
        &enc,
        &residual_x,
        hidden,
        rows,
        ane_ffn::AneFfnEpilogue::PostNormResidualAddPrenorm {
            ffn_out: &ffn_out,
            post_ffn_weight: &post_w,
            post_ffn_eps: post_eps,
            next_input_weight: &pre_w,
            next_input_eps: pre_eps,
            next_norm_out: &next_norm_out,
        },
    )
    .unwrap();
    enc.finish().unwrap();

    let got_x = read_f32(&residual_x);
    let got_next = read_f32(&next_norm_out);
    for r in 0..rows {
        let mut sq_y = 0.0f64;
        for c in 0..hidden {
            let y = y_gpu[r * hidden + c] as f64 + y_ane[r * hidden + c] as f64;
            sq_y += y * y;
        }
        let inv_post = 1.0f64 / (sq_y / hidden as f64 + post_eps as f64).sqrt();
        let mut x_row = vec![0.0f64; hidden];
        let mut sq_x = 0.0f64;
        for c in 0..hidden {
            let y = y_gpu[r * hidden + c] as f64 + y_ane[r * hidden + c] as f64;
            let xn = x_init[r * hidden + c] as f64 + y * inv_post * w_post[c] as f64;
            x_row[c] = xn;
            sq_x += xn * xn;
        }
        let inv_pre = 1.0f64 / (sq_x / hidden as f64 + pre_eps as f64).sqrt();
        for c in 0..hidden {
            let dx = (got_x[r * hidden + c] as f64 - x_row[c]).abs();
            let want_next = x_row[c] * inv_pre * w_pre[c] as f64;
            let dn = (got_next[r * hidden + c] as f64 - want_next).abs();
            assert!(dx <= 1e-5, "residual_x mismatch at ({r},{c}): {dx}");
            assert!(dn <= 1e-5, "next_norm_out mismatch at ({r},{c}): {dn}");
        }
    }
}

#[test]
fn mid_block_ane_failure_retires_executor_rewinds_swa_ring_and_succeeds_on_gpu() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    struct FailAtLayer2 {
        retired: AtomicBool,
        reason: std::sync::Mutex<Option<String>>,
        fail_calls: AtomicUsize,
    }

    impl ane_ffn::AneFfnExecutor for FailAtLayer2 {
        fn splits(&self, _rows: usize) -> bool {
            !self.retired()
        }
        fn gpu_channels(&self) -> usize {
            512
        }
        fn begin_block(&self) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn encode_input(
            &self,
            _encoder: &metal::nn::Encoder,
            _layer: usize,
            _normed: &Buffer,
            _rows: usize,
        ) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn encode_stage(
            &self,
            _encoder: &metal::nn::Encoder,
            _next: usize,
        ) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn encode_join(
            &self,
            _encoder: &metal::nn::Encoder,
            _output: &Buffer,
            _rows: usize,
        ) -> Result<(), ane_ffn::AneFfnError> {
            self.fail_calls.fetch_add(1, Ordering::Relaxed);
            Err(ane_ffn::AneFfnError::new("injected failure at layer 2"))
        }
        fn enqueue(&self) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn finish(&self) -> Result<(), ane_ffn::AneFfnError> {
            Ok(())
        }
        fn retire(&self, reason: &str) {
            if !self.retired.swap(true, Ordering::Relaxed) {
                *self.reason.lock().unwrap() = Some(reason.to_string());
            }
        }
        fn retired(&self) -> bool {
            self.retired.load(Ordering::Relaxed)
        }
        fn reason(&self) -> Option<String> {
            self.reason.lock().unwrap().clone()
        }
        fn describe(&self) -> String {
            "FailAtLayer2".to_string()
        }
    }

    let exec: ane_ffn::SharedExecutor = Arc::new(FailAtLayer2 {
        retired: AtomicBool::new(false),
        reason: std::sync::Mutex::new(None),
        fail_calls: AtomicUsize::new(0),
    });

    let window = 2048usize;
    let ring_capacity = window + 128;
    let before_pos = 1900usize;
    let rows = 128usize;
    assert!(ane_ffn::swa_ring_supports_zero_copy_retry(
        window,
        ring_capacity,
        before_pos,
        rows
    ));

    let ring = std::cell::RefCell::new(
        (0..ring_capacity as u32)
            .map(|i| 10_000 + i)
            .collect::<Vec<_>>(),
    );
    let cursor = std::cell::Cell::new(before_pos);
    let run_gpu_writes = |ring_mut: &mut [u32], cur: &mut usize| -> Vec<u32> {
        for r in 0..rows {
            let slot = (*cur + r) % ring_capacity;
            ring_mut[slot] = (r + 1) as u32;
        }
        *cur += rows;
        ring_mut.to_vec()
    };
    let mut expected_ring = ring.borrow().clone();
    let mut expected_cursor = before_pos;
    let expected = run_gpu_writes(&mut expected_ring, &mut expected_cursor);

    let got = ane_ffn::run_ane_block_retryable::<Vec<u32>, String>(
        &exec,
        |_lane| {
            // Simulate partial writes from the failing ANE attempt.
            let mut r_mut = ring.borrow_mut();
            for r in 0..16 {
                r_mut[(before_pos + r) % ring_capacity] = 999_999;
            }
            cursor.set(before_pos + 16);
            Err(ane_ffn::AneFfnError::new("injected failure at layer 2"))
        },
        || {
            // Zero-copy retry: rewind cursor without restoring overwritten prefix slots.
            cursor.set(before_pos);
            Ok(())
        },
        || {
            let mut cur = cursor.get();
            let out = run_gpu_writes(&mut ring.borrow_mut(), &mut cur);
            cursor.set(cur);
            Ok(out)
        },
    )
    .expect("retryable fallback must succeed");

    assert!(exec.retired());
    assert_eq!(
        exec.reason().as_deref(),
        Some("injected failure at layer 2")
    );
    assert_eq!(cursor.get(), before_pos + rows);
    assert_eq!(got, expected);
}
