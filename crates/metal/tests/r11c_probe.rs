//! Temporary R11c probe: are the decode's kernels deterministic on the device?
//! Not part of the deliverable; deleted before the fix.

#![cfg(feature = "device-tests")]

use metal::nn::Device;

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
fn weight(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let mut packed = Vec::with_capacity(out_features * in_features / 8);
    let mut scales = Vec::with_capacity(out_features * in_features / 64);
    let mut biases = Vec::with_capacity(out_features * in_features / 64);
    for row in 0..out_features {
        for group in 0..in_features / 64 {
            let mut words = [0u32; 4];
            for (index, word) in words.iter_mut().enumerate() {
                for nibble in 0..8 {
                    let value = ((row + group + index + nibble) % 16) as u32;
                    *word |= value << (nibble * 4);
                }
            }
            packed.extend_from_slice(&words);
            scales.push(((row % 251) as u16) << 4);
            biases.push((row % 97) as u16);
        }
    }
    (packed, scales, biases)
}

fn compare(label: &str, first: &[f32], second: &[f32]) {
    let mut worst = 0.0f32;
    let mut worst_index = 0usize;
    let mut differing = 0usize;
    for (index, (a, b)) in first.iter().zip(second.iter()).enumerate() {
        if a != b {
            differing += 1;
            let diff = (a - b).abs();
            if diff > worst {
                worst = diff;
                worst_index = index;
            }
        }
    }
    println!(
        "{label}: differing {differing} of {}, worst {worst:.9} at {worst_index}",
        first.len()
    );
}

#[test]
fn probe_kernel_determinism() {
    let device = Device::open(&["rmsnorm", "embed_q4", metal::nn::Q4_ROW_KERNEL])
        .expect("the device opened");

    // The RMS norm over the decode's hidden row.
    for width in [5120usize, 128] {
        let mut x = device.buffer(width * 4).expect("the buffer");
        let mut weight = device.buffer(width * 4).expect("the buffer");
        let out = device.buffer(width * 4).expect("the buffer");
        x.write_f32(&values(width, 1)).expect("the write");
        weight.write_f32(&values(width, 2)).expect("the write");
        let mut first: Option<Vec<f32>> = None;
        for round in 0..4 {
            let encoder = device.encode().expect("the encoder");
            metal::nn::encode_rmsnorm(&encoder, &x, &weight, &out, width, 1, 1e-6)
                .expect("the norm");
            encoder.finish().expect("the commit");
            let data = out.read_f32().expect("the readback");
            match &first {
                None => first = Some(data),
                Some(previous) => {
                    compare(&format!("rmsnorm {width} round {round}"), previous, &data)
                }
            }
        }
    }

    // The decode's affine 4-bit matmul.
    for (out_features, in_features) in [(5120usize, 5120usize), (1024, 5120), (48, 5120)] {
        let (packed, scales, biases) = weight(out_features, in_features);
        let mut packed_buffer = device.buffer(packed.len() * 4).expect("the buffer");
        let mut scales_buffer = device.buffer(scales.len() * 2).expect("the buffer");
        let mut biases_buffer = device.buffer(biases.len() * 2).expect("the buffer");
        packed_buffer.write_u32(&packed).expect("the write");
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bias_bytes: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
        scales_buffer.write_bytes(&scale_bytes).expect("the write");
        biases_buffer.write_bytes(&bias_bytes).expect("the write");
        let mut x = device.buffer(in_features * 4).expect("the buffer");
        x.write_f32(&values(in_features, 3)).expect("the write");
        let out = device.buffer(out_features * 4).expect("the buffer");
        let mut first: Option<Vec<f32>> = None;
        for round in 0..4 {
            let encoder = device.encode().expect("the encoder");
            metal::nn::encode_q4_matmul_row(
                &encoder,
                out_features,
                in_features,
                &x,
                &packed_buffer,
                &scales_buffer,
                &biases_buffer,
                &out,
            )
            .expect("the matmul");
            encoder.finish().expect("the commit");
            let data = out.read_f32().expect("the readback");
            match &first {
                None => first = Some(data),
                Some(previous) => compare(
                    &format!("q4_matmul_row {out_features}x{in_features} round {round}"),
                    previous,
                    &data,
                ),
            }
        }
    }

    // The embedding gather.
    let hidden = 5120usize;
    let (packed, scales, biases) = weight(4096, hidden);
    let mut packed_buffer = device.buffer(packed.len() * 4).expect("the buffer");
    let mut scales_buffer = device.buffer(scales.len() * 2).expect("the buffer");
    let mut biases_buffer = device.buffer(biases.len() * 2).expect("the buffer");
    packed_buffer.write_u32(&packed).expect("the write");
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias_bytes: Vec<u8> = biases.iter().flat_map(|v| v.to_le_bytes()).collect();
    scales_buffer.write_bytes(&scale_bytes).expect("the write");
    biases_buffer.write_bytes(&bias_bytes).expect("the write");
    let mut token = device.buffer(4).expect("the buffer");
    token.write_u32(&[198]).expect("the write");
    let out = device.buffer(hidden * 4).expect("the buffer");
    let mut first: Option<Vec<f32>> = None;
    for round in 0..4 {
        let encoder = device.encode().expect("the encoder");
        encoder.bind(0, &packed_buffer);
        encoder.bind(1, &scales_buffer);
        encoder.bind(2, &biases_buffer);
        encoder.bind(3, &token);
        encoder.bind(4, &out);
        encoder.set_u32x3(5, [1, hidden as u32, (hidden / 64) as u32]);
        encoder
            .dispatch("embed_q4", hidden, 1, 1)
            .expect("the gather");
        encoder.finish().expect("the commit");
        let data = out.read_f32().expect("the readback");
        match &first {
            None => first = Some(data),
            Some(previous) => compare(&format!("embed_q4 round {round}"), previous, &data),
        }
    }

    // The RMS norm's lane sweep: the same row, folded by different lane counts.
    for lanes in [32usize, 64, 128, 256, 512] {
        let width = 5120usize;
        let mut x = device.buffer(width * 4).expect("the buffer");
        let mut weight = device.buffer(width * 4).expect("the buffer");
        let out = device.buffer(width * 4).expect("the buffer");
        x.write_f32(&values(width, 1)).expect("the write");
        weight.write_f32(&values(width, 2)).expect("the write");
        let mut first: Option<Vec<f32>> = None;
        for round in 0..4 {
            let encoder = device.encode().expect("the encoder");
            encoder.bind(0, &x);
            encoder.bind(1, &weight);
            encoder.bind(2, &out);
            encoder.set_u32x2(3, [width as u32, 1]);
            encoder.set_f32(4, 1e-6);
            encoder
                .dispatch_threadgroups("rmsnorm", 1, 1, lanes)
                .expect("the norm");
            encoder.finish().expect("the commit");
            let data = out.read_f32().expect("the readback");
            match &first {
                None => first = Some(data),
                Some(previous) => compare(
                    &format!("rmsnorm width {width} lanes {lanes} round {round}"),
                    previous,
                    &data,
                ),
            }
        }
    }
}
