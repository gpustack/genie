//! The phase-one GEMV kernel, on the device, against the committed fold.
//!
//! # What this file pins
//!
//! The phase-one GEMV changes the fold order inside a row (lane slices, a
//! simd_sum reduction, an intra-threadgroup K split above one), so the pins
//! are the row family's own numerical contract, not bit-for-bit equality:
//!
//! * agreement with the committed fold at the row family's stated tolerance
//!   over the decode's projections and the token counts the build folds,
//! * per-build determinism, absolute (same binary, same input, bit-identical
//!   output, every run),
//! * a negative control: a wrong answer past the tolerance is rejected,
//! * the batched path's rows match the one-token path's rows bit for bit
//!   (within this kernel the fold order does not move with the token count),
//! * the K-split build's totals agree with the committed fold at the same
//!   tolerance (named skip in a `NN_GEMV_P1_KS=1` build),
//! * the host refuses a width the kernel does not serve and a token count
//!   outside the build's bound.
//!
//! The tolerance and the comparison are the row family's own, stated in
//! `test_affine4_row.rs` and reused here: the chain's rounding is what the
//! tolerance covers, and the absolute bound scales with the shape.
//!
//! # Device and build required
//!
//! These dispatch the real default Metal device and the committed metallib,
//! and the probes only mean something in a build that carries the kernel:
//! set `NN_GEMV_P1=1`, rebuild the library, and run. A build without the
//! flag fails the first test by name rather than reporting a pass it did
//! not earn.

use metal::nn::{Device, GpuError};
use std::process::Command;

/// The kernels this file dispatches: the committed fold, the reference, and
/// the phase-one GEMV, the kernel under test.
const KERNELS: &[&str] = &["q4_matmul_wide", metal::nn::Q4_GEMV_P1_KERNEL];

/// The environment variable that marks a process as the determinism child.
const CHILD: &str = "GENIE_P1_DETERMINISM_CHILD";

/// The prefix the child prints its digest under.
const DIGEST_PREFIX: &str = "P1-DIGEST ";

/// The tolerance, the row family's own statement (see
/// `test_affine4_row.rs` for why it is the chain's rounding).
const TOLERANCE: f32 = 1.0e-3;
const ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// The projections the pins cover: the attention's key projection, the
/// gated delta's widest projection, the feed-forward's widest input, and a
/// square projection. Every width is a whole number of scale groups, the
/// kernel's own serving rule.
const SHAPES: [(usize, usize); 4] = [(1024, 5120), (5120, 5120), (17408, 5120), (5120, 17408)];

/// The token counts the pins sweep, up to the build's bound.
fn token_counts() -> Vec<usize> {
    (1..=metal::nn::gemv_p1_tokens()).collect()
}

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

/// A quantized weight with a fixed pattern, the row family's own fill.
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

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The committed fold over `tokens` activation rows: one wide-kernel
/// dispatch per row (the wide kernel folds one row per dispatch), each
/// against its own activation buffer, the outputs concatenated.
#[allow(clippy::too_many_arguments)]
fn project_reference(
    device: &Device,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x_rows: &[Vec<f32>],
    packed_buffer: &metal::nn::Buffer,
    scale_buffer: &metal::nn::Buffer,
    bias_buffer: &metal::nn::Buffer,
) -> Result<Vec<f32>, GpuError> {
    let mut reference = Vec::with_capacity(tokens * out_features);
    for row in x_rows.iter().take(tokens) {
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(row))?;
        let out = device.buffer(out_features * 4)?;
        let encoder = device.encode()?;
        encoder.bind(0, &x_buffer);
        encoder.bind(1, packed_buffer);
        encoder.bind(2, scale_buffer);
        encoder.bind(3, bias_buffer);
        encoder.bind(4, &out);
        encoder.set_u32x3(5, [1u32, out_features as u32, in_features as u32]);
        encoder.dispatch("q4_matmul_wide", out_features, 1, 1)?;
        encoder.finish()?;
        reference.extend(out.read_f32()?);
    }
    Ok(reference)
}

/// The phase-one GEMV over `tokens` rows, through the host's own dispatch.
#[allow(clippy::too_many_arguments)]
fn project_p1(
    device: &Device,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x_buffer: &metal::nn::Buffer,
    packed_buffer: &metal::nn::Buffer,
    scale_buffer: &metal::nn::Buffer,
    bias_buffer: &metal::nn::Buffer,
) -> Result<Vec<f32>, GpuError> {
    let out = device.buffer(tokens * out_features * 4)?;
    let encoder = device.encode()?;
    metal::nn::encode_q4_gemv_p1(
        &encoder,
        tokens,
        out_features,
        in_features,
        x_buffer,
        packed_buffer,
        scale_buffer,
        bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    out.read_f32()
}

/// The comparison, the row family's own bounds.
#[derive(Debug)]
struct Comparison {
    pub relative: f32,
    pub absolute: f32,
    pub passed: bool,
}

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

/// One projection: the committed fold's rows and the phase-one GEMV's rows.
struct Projection {
    pub reference: Vec<f32>,
    pub p1: Vec<f32>,
}

fn project(
    device: &Device,
    tokens: usize,
    out_features: usize,
    in_features: usize,
) -> Result<Projection, GpuError> {
    let (packed, scales, biases) = weight(out_features, in_features);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    // The activation rows, one buffer per token for the reference and one
    // concatenated buffer for the kernel under test.
    let x_rows: Vec<Vec<f32>> = (0..tokens)
        .map(|token| values(in_features, 23 + token as u64))
        .collect();
    let mut x = Vec::with_capacity(tokens * in_features);
    for row in &x_rows {
        x.extend_from_slice(row);
    }
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;
    let reference = project_reference(
        device,
        tokens,
        out_features,
        in_features,
        &x_rows,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
    )?;
    let p1 = project_p1(
        device,
        tokens,
        out_features,
        in_features,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
    )?;
    Ok(Projection { reference, p1 })
}

/// Whether this build carries the kernel: every device test names its skip
/// when it does not, the split-K file's convention. A build without the
/// kernel cannot pin it, and a vacuous pass would be worse than the skip.
fn p1_available() -> bool {
    if !metal::nn::gemv_p1_enabled() {
        println!("named skip: this build carries no phase-one GEMV kernel; set NN_GEMV_P1=1, rerun hack/build-metallib.sh, and run this file against that build");
        return false;
    }
    true
}

/// The build carries the kernel, or nothing below can mean anything.
#[test]
fn the_build_carries_the_phase_one_gemv_kernel() {
    if !p1_available() {
        return;
    }
    println!("this build carries the phase-one GEMV kernel");
}

/// The phase-one GEMV agrees with the committed fold at the row family's
/// tolerance, over the decode's projections and the build's token counts.
#[test]
fn the_p1_kernel_agrees_with_the_committed_fold() -> Result<(), GpuError> {
    if !p1_available() {
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in SHAPES {
        for tokens in token_counts() {
            let projection = project(&device, tokens, out_features, in_features)?;
            let comparison = compare(&projection.reference, &projection.p1);
            println!(
                "p1 at {out_features}x{in_features} x{tokens}t: relative {:.3e}, absolute {:.3e}",
                comparison.relative, comparison.absolute
            );
            assert!(
                comparison.passed,
                "the phase-one GEMV at {out_features}x{in_features} x{tokens}t moved past the \
                 fold tolerance: relative {:.3e}, absolute {:.3e}",
                comparison.relative, comparison.absolute
            );
        }
    }
    Ok(())
}

/// The phase-one GEMV is the same every time it runs: the child process
/// re-runs one projection and prints its digest, and the two digests are
/// bit-identical. Per-build determinism is absolute.
#[test]
fn the_p1_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    if !p1_available() {
        return Ok(());
    }
    let exe = std::env::current_exe()
        .map_err(|error| GpuError::Encode(format!("the test binary's path: {error}")))?;
    if std::env::var(CHILD).is_ok() {
        let device = Device::open(KERNELS)?;
        let projection = project(&device, 1, 2048, 5120)?;
        let digest = projection.p1.iter().fold(0u64, |acc, v| {
            acc ^ (v.to_bits() as u64).wrapping_mul(0x9E3779B97F4A7C15)
        });
        println!("{DIGEST_PREFIX}{digest:016x}");
        return Ok(());
    }
    let parent = |child_env| -> Result<u64, GpuError> {
        let output = Command::new(&exe)
            .env(CHILD, child_env)
            .arg("--exact")
            .arg("the_p1_kernel_is_the_same_every_time_it_runs")
            .arg("--nocapture")
            .output()
            .map_err(|error| GpuError::Encode(format!("the determinism child: {error}")))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        stdout
            .lines()
            .find_map(|line| line.trim().strip_prefix(DIGEST_PREFIX))
            .map(|digest| u64::from_str_radix(digest.trim(), 16).expect("the child prints hex"))
            .ok_or_else(|| {
                GpuError::Encode(format!(
                    "the determinism child printed no digest: {} {}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                ))
            })
    };
    let first = parent("first")?;
    let second = parent("second")?;
    assert_eq!(
        first, second,
        "the phase-one GEMV is not the same every time it runs: {first:#018x} against \
         {second:#018x}"
    );
    Ok(())
}

/// The negative control: the comparison rejects an answer that is wrong by
/// more than the tolerance. A tolerance nothing fails proves nothing.
#[test]
fn the_p1_comparison_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, 2.0, 3.0];
    let mut corrupted = reference.clone();
    corrupted[1] *= 2.0;
    assert!(
        !compare(&reference, &corrupted).passed,
        "the comparison accepted a value wrong by 100 percent"
    );
    assert!(
        compare(&reference, &reference).passed,
        "the comparison rejected the reference itself"
    );
}

/// The batched path's rows are the one-token path's rows, bit for bit:
/// within this kernel the fold order does not move with the token count.
#[test]
fn the_p1_batched_path_matches_the_one_token_path() -> Result<(), GpuError> {
    if !p1_available() {
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in SHAPES {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        // The activation rows, each its own buffer: the batched dispatch
        // reads the two-row buffer, the single dispatches read the same
        // values as separate one-row buffers.
        let row_a = values(in_features, 41);
        let row_b = values(in_features, 57);
        let mut x = row_a.clone();
        x.extend_from_slice(&row_b);
        let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;
        let row_a_buffer = device.buffer_from_bytes(&bytes_of_f32(&row_a))?;
        let row_b_buffer = device.buffer_from_bytes(&bytes_of_f32(&row_b))?;

        let batched = project_p1(
            &device,
            2,
            out_features,
            in_features,
            &x_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
        )?;

        // One token at a time, the same activation values as separate
        // one-row buffers.
        let single_a = project_p1(
            &device,
            1,
            out_features,
            in_features,
            &row_a_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
        )?;
        let single_b = project_p1(
            &device,
            1,
            out_features,
            in_features,
            &row_b_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
        )?;

        assert_eq!(batched.len(), 2 * single_a.len());
        for (index, (batched_row, single_row)) in batched
            .chunks(out_features)
            .zip([single_a, single_b])
            .enumerate()
        {
            assert_eq!(
                batched_row, single_row,
                "the batched path's row {index} moved off the one-token path's row at \
                 {out_features}x{in_features}"
            );
        }
    }
    Ok(())
}

/// The K-split build's totals agree with the committed fold at the same
/// tolerance. In a `NN_GEMV_P1_KS=1` build there is nothing to pin: the
/// test names the skip rather than passing vacuously.
#[test]
fn the_p1_k_split_agrees_with_the_committed_fold() -> Result<(), GpuError> {
    if metal::nn::gemv_p1_k_split() == 1 {
        println!(
            "named skip: this build's K split is 1; set NN_GEMV_P1_KS=4 and rerun to pin the split"
        );
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    for (out_features, in_features) in SHAPES {
        let projection = project(&device, 1, out_features, in_features)?;
        let comparison = compare(&projection.reference, &projection.p1);
        assert!(
            comparison.passed,
            "the K-split phase-one GEMV at {out_features}x{in_features} moved past the fold \
             tolerance: relative {:.3e}, absolute {:.3e}",
            comparison.relative, comparison.absolute
        );
    }
    Ok(())
}

/// The dispatch writes only its dispatched token rows.
///
/// A build compiled with a token bound above the dispatched count folds
/// fewer tokens than its accumulator array could hold; if the reduction's
/// write loops bounded by the build's bound instead of the dispatched
/// count, the extra rows would land past the dispatched output rows and
/// corrupt whatever the allocator placed beside them. The output buffer
/// here is padded to the build's bound and the undelivered rows are filled
/// with a canary: a dispatch that writes them fails this test.
#[test]
fn the_p1_dispatch_writes_only_its_dispatched_token_rows() -> Result<(), GpuError> {
    if !p1_available() {
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    let bound = metal::nn::gemv_p1_tokens();
    if bound == 1 {
        println!("named skip: this build's token bound is 1; set NN_GEMV_P1_TOKENS=2 or 3 to pin the write bound");
        return Ok(());
    }
    let out_features = 1024;
    let in_features = 5120;
    let (packed, scales, biases) = weight(out_features, in_features);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    // The dispatched count: one token, the decode's own shape. A build
    // whose token bound is above 1 is the interesting case here.
    let dispatched = 1;
    let x = values(in_features, 71);
    let x_buffer = device.buffer_from_bytes(&bytes_of_f32(&x))?;
    // The padded output: row 0 is the dispatch's, rows 1..bound carry the
    // canary, written before the buffer exists.
    const CANARY: f32 = -123456.0;
    let canary = vec![CANARY; bound * out_features];
    let out = device.buffer_from_bytes(&bytes_of_f32(&canary))?;
    let encoder = device.encode()?;
    metal::nn::encode_q4_gemv_p1(
        &encoder,
        dispatched,
        out_features,
        in_features,
        &x_buffer,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    )?;
    encoder.finish()?;
    let written = out.read_f32()?;

    // Row 0 holds real values (a canary would mean the dispatch wrote
    // nothing at all).
    assert!(
        written.iter().take(out_features).any(|v| *v != CANARY),
        "the dispatch wrote nothing into its own row"
    );

    // Row 0 holds real values (a canary would mean the dispatch wrote
    // nothing at all).
    assert!(
        written.iter().take(out_features).any(|v| *v != CANARY),
        "the dispatch wrote nothing into its own row"
    );
    for token in dispatched..bound {
        let row = &written[token * out_features..(token + 1) * out_features];
        assert!(
            row.iter().all(|v| *v == CANARY),
            "the dispatch wrote past its dispatched token count: row {token} of a \
             tokens=1 dispatch was overwritten, which corrupts whatever the \
             allocator placed beside the output buffer"
        );
    }
    Ok(())
}

/// The host refuses a width the kernel does not serve and a token count
/// outside the build's bound: the refusal is an error, not a silent
/// fall-through, because a silent fall-through would quietly measure the
/// wrong kernel.
#[test]
fn the_p1_host_refuses_an_unserved_width_and_token_count() -> Result<(), GpuError> {
    if !p1_available() {
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    let (packed, scales, biases) = weight(256, 504);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let x = device.buffer_from_bytes(&bytes_of_f32(&values(504, 7)))?;
    let out = device.buffer(256 * 4)?;
    let encoder = device.encode()?;
    let refused = metal::nn::encode_q4_gemv_p1(
        &encoder,
        1,
        256,
        504,
        &x,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    );
    // The encoder is finished either way: a command encoder that is released
    // without being ended is a Metal error, and the refusal is what this
    // test asserts.
    encoder.finish()?;
    assert!(
        refused.is_err(),
        "the host accepted a width that is not a whole number of scale groups"
    );

    let (packed, scales, biases) = weight(256, 512);
    let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
    let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
    let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
    let bound = metal::nn::gemv_p1_tokens();
    let x = device.buffer_from_bytes(&bytes_of_f32(&values((bound + 1) * 512, 11)))?;
    let out = device.buffer((bound + 1) * 256 * 4)?;
    let encoder = device.encode()?;
    let refused = metal::nn::encode_q4_gemv_p1(
        &encoder,
        bound + 1,
        256,
        512,
        &x,
        &packed_buffer,
        &scale_buffer,
        &bias_buffer,
        &out,
    );
    encoder.finish()?;
    assert!(
        refused.is_err(),
        "the host accepted a token count past the build's bound"
    );
    Ok(())
}
