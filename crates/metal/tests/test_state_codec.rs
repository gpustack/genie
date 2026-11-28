//! Numerical parity, edge-case, and negative tests for `nn_state_codec.metal`.

use metal::nn::{
    encode_state_codec_bf16_to_f32, encode_state_codec_dequantize_i8_b32,
    encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
    state_codec_i8_b32_layer_bytes, Device, GpuError, StateCodecShape, STATE_CODEC_BLOCK,
    STATE_CODEC_KERNELS,
};

fn f32_to_bf16_cpu(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) | u32::from((bits & 0x007F_FFFF) != 0)) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

fn bf16_to_f32_cpu(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn quantize_i8_b32_cpu(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % STATE_CODEC_BLOCK, 0);
    let blocks = src.len() / STATE_CODEC_BLOCK;
    let mut out = vec![0u8; state_codec_i8_b32_layer_bytes(src.len())];
    let (codes, scales) = out.split_at_mut(src.len());
    for (b, block) in src.as_chunks::<STATE_CODEC_BLOCK>().0.iter().enumerate() {
        let mut amax = 0u32;
        for &v in block {
            amax = amax.max(v.to_bits() & 0x7FFF_FFFF);
        }
        let scale_bits = if amax >= 0x7F80_0000 {
            0x7FC0u16
        } else {
            f32_to_bf16_cpu(f32::from_bits(amax) * (1.0f32 / 127.0f32))
        };
        scales[b * 2..b * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
        let scale = bf16_to_f32_cpu(scale_bits);
        for (i, &v) in block.iter().enumerate() {
            let code = if scale > 0.0 {
                (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            codes[b * STATE_CODEC_BLOCK + i] = code as u8;
        }
    }
    debug_assert_eq!(scales.len(), blocks * 2);
    out
}

fn dequantize_i8_b32_cpu(encoded: &[u8], elements: usize) -> Vec<f32> {
    assert_eq!(encoded.len(), state_codec_i8_b32_layer_bytes(elements));
    let (codes, scales) = encoded.split_at(elements);
    let mut out = vec![0.0f32; elements];
    for (b, block_out) in out
        .as_chunks_mut::<STATE_CODEC_BLOCK>()
        .0
        .iter_mut()
        .enumerate()
    {
        let scale_bits = u16::from_le_bytes([scales[b * 2], scales[b * 2 + 1]]);
        let scale = bf16_to_f32_cpu(scale_bits);
        for (i, slot) in block_out.iter_mut().enumerate() {
            let code = codes[b * STATE_CODEC_BLOCK + i] as i8;
            *slot = f32::from(code) * scale;
        }
    }
    out
}

#[test]
fn i8_b32_quantize_and_dequantize_match_cpu_reference_and_edges() {
    let device = Device::open(STATE_CODEC_KERNELS).expect("metal device opens");
    let layers = 3usize;
    let elements_per_layer = 32 * 64; // 2048 elements = 64 blocks per layer
    let shape = StateCodecShape::packed_i8_b32(layers, elements_per_layer).expect("valid shape");

    let mut host = vec![0.0f32; layers * elements_per_layer];
    for (idx, val) in host.iter_mut().enumerate() {
        // Deterministic spread across magnitudes and signs.
        let phase = (idx as f32) * 0.037;
        *val = phase.sin() * (1.0 + ((idx % 17) as f32) * 0.25);
    }
    // Block 0 (layer 0): exact zeros and -0.0.
    for v in &mut host[0..32] {
        *v = -0.0f32;
    }
    // Block 1 (layer 0): NaN in one lane must poison the whole block scale to NaN.
    host[32..64].fill(1.0);
    host[45] = f32::NAN;
    // Block 2 (layer 0): +Inf in one lane must also produce NaN scale.
    host[64..96].fill(2.0);
    host[70] = f32::INFINITY;

    let src_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let src_buf = device.buffer_from_bytes(&src_bytes).expect("src buffer");
    let codes_buf = device
        .buffer(layers * shape.encoded_layer_bytes)
        .expect("codes buffer");
    let dst_buf = device.buffer(src_bytes.len()).expect("dst buffer");

    let encoder = device.encode().expect("encoder");
    encode_state_codec_quantize_i8_b32(&encoder, shape, &src_buf, 0, &codes_buf, 0)
        .expect("encode quantize");
    encode_state_codec_dequantize_i8_b32(&encoder, shape, &codes_buf, 0, &dst_buf, 0)
        .expect("encode dequantize");
    encoder.finish().expect("finish");

    let gpu_codes = codes_buf.read_bytes();
    let gpu_restored = dst_buf.read_f32().expect("read_f32");

    for layer in 0..layers {
        let src_layer = &host[layer * elements_per_layer..(layer + 1) * elements_per_layer];
        let cpu_codes = quantize_i8_b32_cpu(src_layer);
        let gpu_layer_codes =
            &gpu_codes[layer * shape.encoded_layer_bytes..(layer + 1) * shape.encoded_layer_bytes];
        assert_eq!(
            gpu_layer_codes,
            cpu_codes.as_slice(),
            "layer {layer} codes+scales must match CPU IEEE reference bit-for-bit"
        );

        let cpu_restored = dequantize_i8_b32_cpu(&cpu_codes, elements_per_layer);
        let gpu_layer_restored =
            &gpu_restored[layer * elements_per_layer..(layer + 1) * elements_per_layer];
        for i in 0..elements_per_layer {
            let want = cpu_restored[i];
            let got = gpu_layer_restored[i];
            if want.is_nan() {
                assert!(got.is_nan(), "layer {layer} elem {i}: expected NaN");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "layer {layer} elem {i}: got {got}, want {want}"
                );
            }
        }
    }

    // Verify finite blocks stay within 1/127 quantization step + bf16 scale rounding.
    for (idx, (&orig, &restored)) in host[96..].iter().zip(gpu_restored[96..].iter()).enumerate() {
        let block_idx = (idx + 96) / STATE_CODEC_BLOCK;
        let block_start = block_idx * STATE_CODEC_BLOCK;
        let block_max = host[block_start..block_start + STATE_CODEC_BLOCK]
            .iter()
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        let tol = (block_max / 127.0) * 0.65 + 1e-6;
        assert!(
            (orig - restored).abs() <= tol,
            "idx {}: orig={orig}, restored={restored}, tol={tol}",
            idx + 96
        );
    }
}

#[test]
fn bf16_encode_and_decode_match_cpu_rne_reference() {
    let device = Device::open(STATE_CODEC_KERNELS).expect("metal device opens");
    let layers = 2usize;
    let elements_per_layer = 1024usize;
    let shape = StateCodecShape::packed_bf16(layers, elements_per_layer).expect("valid shape");

    let mut host: Vec<f32> = (0..layers * elements_per_layer)
        .map(|i| ((i as f32) * 0.13 - 40.0) * 0.75)
        .collect();
    host[0] = 0.0;
    host[1] = -0.0;
    host[2] = f32::from_bits(0x3F80_8000); // tie-to-even -> 0x3F80
    host[3] = f32::from_bits(0x3F81_8000); // tie-to-even -> 0x3F82
    host[4] = f32::from_bits(0x7F80_0001); // signaling NaN must stay NaN
    host[5] = f32::INFINITY;
    host[6] = f32::NEG_INFINITY;

    let src_bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let src_buf = device.buffer_from_bytes(&src_bytes).expect("src buffer");
    let bf16_buf = device
        .buffer(layers * shape.encoded_layer_bytes)
        .expect("bf16 buffer");
    let dst_buf = device.buffer(src_bytes.len()).expect("dst buffer");

    let encoder = device.encode().expect("encoder");
    encode_state_codec_f32_to_bf16(&encoder, shape, &src_buf, 0, &bf16_buf, 0)
        .expect("encode bf16");
    encode_state_codec_bf16_to_f32(&encoder, shape, &bf16_buf, 0, &dst_buf, 0)
        .expect("decode bf16");
    encoder.finish().expect("finish");

    let gpu_bf16 = bf16_buf.read_bytes();
    let cpu_bf16: Vec<u8> = host
        .iter()
        .flat_map(|&v| f32_to_bf16_cpu(v).to_le_bytes())
        .collect();
    assert_eq!(
        gpu_bf16, cpu_bf16,
        "GPU RNE bf16 must match CPU bit-for-bit"
    );

    let gpu_f32 = dst_buf.read_f32().expect("read_f32");
    for (i, (&got, &orig)) in gpu_f32.iter().zip(host.iter()).enumerate() {
        let want = bf16_to_f32_cpu(f32_to_bf16_cpu(orig));
        if want.is_nan() {
            assert!(got.is_nan(), "elem {i} expected NaN");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "elem {i} mismatch");
        }
    }
}

#[test]
fn state_codec_refuses_misaligned_and_out_of_bounds_inputs() {
    let device = Device::open(STATE_CODEC_KERNELS).expect("metal device opens");
    assert!(matches!(
        StateCodecShape::packed_i8_b32(1, 24),
        Err(GpuError::Encode(_))
    ));
    let shape = StateCodecShape::packed_i8_b32(1, 64).expect("valid shape");
    let tiny = device.buffer(16).expect("tiny buffer");
    let ok_src = device.buffer(64 * 4).expect("src");
    let ok_dst = device.buffer(shape.encoded_layer_bytes).expect("dst");
    let encoder = device.encode().expect("encoder");
    assert!(matches!(
        encode_state_codec_quantize_i8_b32(&encoder, shape, &ok_src, 0, &tiny, 0),
        Err(GpuError::RangeOutOfBounds { .. })
    ));
    assert!(matches!(
        encode_state_codec_quantize_i8_b32(&encoder, shape, &ok_src, 2, &ok_dst, 0),
        Err(GpuError::Encode(_))
    ));
    let _ = encoder.finish();
}
