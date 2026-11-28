//! The quantized matmul, on the device, against a host reference.
//!
//! The kernels are one thread per output element, so the reference here is the
//! same loop written out in Rust. If the device and the host disagree, the
//! packing or the restore is wrong, and nothing above this kernel can be
//! trusted.
//!
//! # Device required
//!
//! These dispatch on the real default Metal device, so they need a machine
//! with one. They are the check that must pass before the engine is trusted.

// Every test in this file reaches a real Metal device, so the whole file is
// behind the device-test feature. A host without a device compiles it out
// rather than failing it.
#![cfg(feature = "device-tests")]
use metal::identity::DEFAULT_SCALE;
use metal::nn::{encode_rmsnorm, Buffer, Device, GpuError};

/// Every kernel the library provides.
///
/// Complete on purpose. A fixture that wants the drafter's walk, the few-row
/// matmul or one sampling stage must not have to edit this list before it can
/// load one: a name missing here fails at [`Device::open`], far from the
/// dispatch that needed it.
///
/// The set is the `kernel` entry points in `crates/metal/kernels`, which is
/// what the metallib is built from. Keeping it complete also means a kernel
/// added to a shader without being listed here shows up as a load failure
/// rather than as a kernel nothing dispatches.
pub const KERNELS: &[&str] = &[
    // Embedding.
    "embed",
    "embed_q4",
    "embed_gather_q6",
    "embed_gather_q8",
    "embed_gather_bf16",
    "write_pattern",
    // Elementwise.
    "add",
    "scale_add",
    "swiglu_mul",
    "mul_sigmoid",
    "rmsnorm",
    "bitonic_step",
    // Reductions over the vocabulary.
    "sample_block_sums",
    "sample_max_partial",
    "sample_max_final",
    // Matmul, including the narrow-row path and the drafter's formats.
    "q4_matmul",
    "q4_matmul_wide",
    "q4_matmul_split",
    "q4_matmul_split_reduce",
    "q4_matmul_few_rows_partial",
    "q4_matmul_few_rows_reduce",
    "q6_matmul",
    "q6_matmul_row",
    "q6_matmul_mma",
    "q8_matmul",
    "q8_matmul_row",
    "q8_matmul_mma",
    "f8e4m3_block_matmul",
    "bf16_matmul",
    // Attention and position.
    "split_qgate",
    "rope_q",
    "rope_k",
    "cache_write_v",
    "attention",
    "attention_split",
    "attention_split_online",
    "attention_combine",
    "normalize_qk",
    // Gated delta.
    "conv1d_silu",
    "gdn_gates",
    "gdn_step",
    "gdn_norm_gate",
    // Sampling.
    "argmax_partial",
    "argmax_final",
    "sample_prepare",
    "sample_temperature",
    "sample_penalties",
    "sample_nucleus",
    "sample_minp",
    "sample_threshold",
    "sample_rank_cutoff",
    "sample_count_update",
    "sample_valid_partial",
    "sample_valid_final",
    "sample_draw",
    // Drafter: convolutions, projections, attention, context, and selection.
    "dflash_conv_stage",
    "dflash_conv_stage_residual",
    "dflash_draft_split_qkv",
    "dflash_draft_norm",
    "dflash_draft_rope",
    "dflash_draft_attention",
    "dflash_draft_context_kv",
    "dflash_draft_ring_write",
    "dflash_select_candidates",
    "dflash_select_edges",
    "dflash_select_walk",
    "dflash_capture_gather",
];

const GROUP: usize = 64;

/// Pack one logical row of 4-bit values, eight to a word, low nibble first.
fn pack(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 8, 0);
    values
        .chunks(8)
        .map(|chunk| {
            let mut word = 0u32;
            for (i, value) in chunk.iter().enumerate() {
                word |= u32::from(*value & 0xF) << (i * 4);
            }
            word
        })
        .collect()
}

fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Build a small weight whose restored values are known exactly.
struct Case {
    packed: Vec<u8>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    logical: Vec<f32>,
    out_features: usize,
    in_features: usize,
}

fn case(out_features: usize, in_features: usize, seed: u32) -> Case {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1u32 << 24) as f32
    };

    let mut packed = Vec::with_capacity(out_features * in_features);
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut logical = vec![0.0f32; out_features * in_features];

    for row in 0..out_features {
        for group in 0..in_features / GROUP {
            // The device reads the scale and the bias as bfloat16, so the
            // reference has to round-trip them the same way. Using the
            // unrounded f32 here would compare against values the kernel can
            // never see.
            let scale = f32::from_bits(u32::from(bf16(0.01 + next() * 0.05)) << 16);
            let bias = f32::from_bits(u32::from(bf16(next() * 0.2 - 0.1)) << 16);
            scales.push(scale);
            biases.push(bias);
            for item in 0..GROUP {
                let nibble = ((next() * 16.0) as u8) & 0xF;
                packed.push(nibble);
                let column = group * GROUP + item;
                logical[row * in_features + column] = f32::from(nibble) * scale + bias;
            }
        }
    }
    Case {
        packed,
        scales,
        biases,
        logical,
        out_features,
        in_features,
    }
}

fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    device.buffer_from_bytes(bytes).expect("buffer upload")
}

#[test]
fn q4_matmul_matches_a_host_reference() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let subject = case(6, 128, 7);
    let tokens = 3usize;
    let in_features = subject.in_features;
    let out_features = subject.out_features;

    // An input with a distinct value per element, so a wrong column would move
    // the answer rather than cancel out.
    let input: Vec<f32> = (0..tokens * in_features)
        .map(|i| ((i % 17) as f32) * 0.03 - 0.2)
        .collect();

    let packed_words: Vec<u32> = pack(&subject.packed);
    let scale_bits: Vec<u16> = subject.scales.iter().copied().map(bf16).collect();
    let bias_bits: Vec<u16> = subject.biases.iter().copied().map(bf16).collect();
    let dims = [tokens as u32, out_features as u32, in_features as u32];

    let input_buffer = upload(&device, &bytemuck_f32(&input));
    let packed_buffer = upload(&device, &bytemuck_u32(&packed_words));
    let scale_buffer = upload(&device, &bytemuck_u16(&scale_bits));
    let bias_buffer = upload(&device, &bytemuck_u16(&bias_bits));
    let output_buffer = device.buffer(tokens * out_features * 4)?;

    let encoder = device.encode()?;
    encoder.bind(0, &input_buffer);
    encoder.bind(1, &packed_buffer);
    encoder.bind(2, &scale_buffer);
    encoder.bind(3, &bias_buffer);
    encoder.bind(4, &output_buffer);
    encoder.set_u32x3(5, dims);
    encoder.dispatch("q4_matmul", out_features, tokens, 1)?;
    encoder.finish()?;

    let produced = output_buffer.read_f32()?;
    for t in 0..tokens {
        for n in 0..out_features {
            let mut want = 0.0f32;
            for k in 0..in_features {
                want += input[t * in_features + k] * subject.logical[n * in_features + k];
            }
            let got = produced[t * out_features + n];
            let tolerance = 2e-3 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "row {t} column {n}: device {got}, host {want}"
            );
        }
    }
    Ok(())
}

#[test]
fn rmsnorm_matches_a_host_reference() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let rows = 4usize;
    let width = 64usize;
    let eps = 1e-6f32;
    let input: Vec<f32> = (0..rows * width).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let weight: Vec<f32> = (0..width).map(|i| 1.0 + (i as f32) * 0.01).collect();

    let input_buffer = upload(&device, &bytemuck_f32(&input));
    let weight_buffer = upload(&device, &bytemuck_f32(&weight));
    let output_buffer = device.buffer(rows * width * 4)?;

    let encoder = device.encode()?;
    encode_rmsnorm(
        &encoder,
        &input_buffer,
        &weight_buffer,
        &output_buffer,
        width,
        rows,
        eps,
    )?;
    encoder.finish()?;

    let produced = output_buffer.read_f32()?;
    for row in 0..rows {
        let slice = &input[row * width..(row + 1) * width];
        let mean = slice.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for column in 0..width {
            let want = slice[column] * scale * weight[column];
            let got = produced[row * width + column];
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "row {row} column {column}: device {got}, host {want}"
            );
        }
    }
    Ok(())
}

#[test]
fn argmax_finds_the_largest_logit() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let count = 1000usize;
    let lanes = 64usize;
    let mut logits = vec![-10.0f32; count];
    logits[417] = 3.5;
    logits[999] = 1.25;

    let logits_buffer = upload(&device, &bytemuck_f32(&logits));
    let partial_values = device.buffer(lanes * 4)?;
    let partial_indices = device.buffer(lanes * 4)?;
    let best_index = device.buffer(4)?;
    let best_value = device.buffer(4)?;
    let shape = [count as u32, lanes as u32];

    let encoder = device.encode()?;
    encoder.bind(0, &logits_buffer);
    encoder.bind(1, &partial_values);
    encoder.bind(2, &partial_indices);
    encoder.set_u32x2(3, shape);
    encoder.dispatch("argmax_partial", lanes, 1, 1)?;
    encoder.bind(0, &partial_values);
    encoder.bind(1, &partial_indices);
    encoder.bind(2, &best_index);
    encoder.bind(3, &best_value);
    encoder.set_u32(4, lanes as u32);
    encoder.dispatch("argmax_final", 1, 1, 1)?;
    encoder.finish()?;

    let index = best_index.read_u32()?;
    let value = best_value.read_f32()?;
    assert_eq!(index[0], 417, "the largest logit wins");
    assert!((value[0] - 3.5).abs() < 1e-6);
    Ok(())
}

#[test]
fn argmax_breaks_ties_to_smallest_index_across_512_lanes() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let count = 5137usize;
    let lanes = 512usize;
    let mut logits = vec![-5.0f32; count];
    // Place identical maxima across both earlier and later strided lanes, plus inside
    // the same lane (`137 + 512 * 4 = 2185`), and verify exact smallest-index tie-break.
    logits[137] = 4.25;
    logits[137 + lanes * 4] = 4.25;
    logits[511] = 4.25;
    logits[5136] = 4.25;

    let logits_buffer = upload(&device, &bytemuck_f32(&logits));
    let partial_values = device.buffer(lanes * 4)?;
    let partial_indices = device.buffer(lanes * 4)?;
    let best_index = device.buffer(4)?;
    let best_value = device.buffer(4)?;
    let shape = [count as u32, lanes as u32];

    let encoder = device.encode()?;
    encoder.bind(0, &logits_buffer);
    encoder.bind(1, &partial_values);
    encoder.bind(2, &partial_indices);
    encoder.set_u32x2(3, shape);
    encoder.dispatch("argmax_partial", lanes, 1, 1)?;
    encoder.bind(0, &partial_values);
    encoder.bind(1, &partial_indices);
    encoder.bind(2, &best_index);
    encoder.bind(3, &best_value);
    encoder.set_u32(4, lanes as u32);
    encoder.dispatch("argmax_final", 1, 1, 1)?;
    encoder.finish()?;

    let index = best_index.read_u32()?;
    let value = best_value.read_f32()?;
    assert_eq!(index[0], 137, "smallest index must win exact ties");
    assert!((value[0] - 4.25).abs() < 1e-6);
    Ok(())
}

/// The scale the committed `scale_add` kernel runs with.
///
/// The kernel declares `constant float kScale [[function_constant(0)]]`, so a
/// pipeline for it can only be built from a specialized function. The value is
/// the committed default, the one the validation gate's reference computes
/// with.
const COMMITTED_SCALE: f32 = 0.5;

#[test]
fn scale_add_matches_a_host_reference() -> Result<(), GpuError> {
    // The scale is written out here rather than read from the crate, so the
    // check does not compare the device against the value it is checking. A
    // specialization that carried another scale would move every output.
    assert_eq!(
        DEFAULT_SCALE.to_bits(),
        COMMITTED_SCALE.to_bits(),
        "the committed default and the scale this test pins are one value"
    );

    let device = Device::open(KERNELS)?;
    let count = 64usize;
    let input: Vec<f32> = (0..count).map(|i| (i as f32) * 0.05 - 1.5).collect();

    let input_buffer = upload(&device, &bytemuck_f32(&input));
    let output_buffer = device.buffer(count * 4)?;

    let encoder = device.encode()?;
    encoder.bind(0, &input_buffer);
    encoder.bind(1, &output_buffer);
    encoder.dispatch_1d("scale_add", count)?;
    encoder.finish()?;

    // The kernel computes `input * kScale + 1.0`. Multiplying by the scale is
    // exact in binary floating point, and the addition rounds once whether or
    // not the device fuses the two into one operation, so the two answers are
    // the same bits rather than merely close.
    let produced = output_buffer.read_f32()?;
    for (index, value) in input.iter().enumerate() {
        let want = value * COMMITTED_SCALE + 1.0;
        assert_eq!(
            produced[index].to_bits(),
            want.to_bits(),
            "index {index}: device {}, host {want}",
            produced[index]
        );
    }
    Ok(())
}

#[test]
fn q6_q8_affine_suite_matches_cpu_f64_reference_and_rejects_perturbation() {
    let outcome = metal::validation::q6_q8_affine::verify_q6_q8_affine(false)
        .expect("q6_q8_affine verification suite must pass on Metal device");
    assert!(outcome.cases >= 100);
    assert!(outcome.max_abs <= outcome.tol_abs);
    assert!(outcome.max_rel <= outcome.tol_rel);

    let err = metal::validation::q6_q8_affine::verify_q6_q8_affine(true)
        .expect_err("negative-control perturbation must be rejected");
    assert!(
        err.contains("did not match reference"),
        "unexpected error: {err}"
    );
}

/// Reinterpret a typed slice as its little-endian bytes.
///
/// Only the three scalar shapes this file uploads are supported, and each is
/// widened one value at a time, so no padding is ever copied and the whole
/// helper stays inside the workspace `unsafe` ban.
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
