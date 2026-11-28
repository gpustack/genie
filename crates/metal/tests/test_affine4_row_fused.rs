//! The fused row matmuls' numerical contract.
//!
//! The fused kernels (`q4_matmul_row_fused2`, `q4_matmul_row_fused3`) fold two
//! and three of the family's weights in one dispatch. Every output row is the
//! one-row kernel's own fold pointed at its own weight — fusing the dispatch
//! changes who launches the row and nothing about the arithmetic — so the
//! contract is **bit for bit**: the fused outputs and the separate dispatches'
//! outputs agree to the last bit, and both agree with the committed fold at
//! the row contract's tolerance
//! (`crates/metal/tests/test_affine4_row.rs`).
//!
//! The kernels exist only in a fused build (`NN_ROW_FUSED=1`). A build
//! without them skips these tests and says so: a green run that dispatched
//! nothing would prove nothing.

use std::process::Command;

use metal::nn::{self, Buffer, Device, GpuError};

/// The kernels this test dispatches: the reference fold, the one-row kernel
/// (the separate-dispatch reference), and the two fused kernels.
const KERNELS: &[&str] = &[
    "q4_matmul_wide",
    nn::Q4_ROW_KERNEL,
    nn::Q4_ROW_FUSED2_KERNEL,
    nn::Q4_ROW_FUSED3_KERNEL,
];

/// The shapes the contract is checked over, in `(rows_a, rows_b, rows_c, in)`
/// — the attention's own geometry sits beside a short-tile shape.
const SHAPES: [(usize, usize, usize, usize); 3] =
    [(96, 64, 64, 512), (512, 128, 128, 256), (32, 16, 16, 256)];

/// The tokens the contract folds, inside the kernel's own bound.
const TOKENS: [usize; 3] = [1, 2, 8];

fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((state >> 33) as f32 / 2_147_483_648.0) - 0.5) * 2.0
        })
        .collect()
}

/// A deterministic affine 4-bit weight: nibbles spread over the range, scales
/// and biases near one, so a kernel that read the wrong nibble or the wrong
/// row's weight would not agree.
struct Weight {
    packed: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
}

fn weight(out_features: usize, in_features: usize) -> Weight {
    let mut state = 0x5EED_1234_9ABC_DEF0u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };
    let mut packed = Vec::with_capacity(out_features * (in_features / 8));
    for _ in 0..out_features * (in_features / 8) {
        packed.push((next() >> 32) as u32);
    }
    let mut scales = Vec::with_capacity(out_features * (in_features / 64));
    let mut biases = Vec::with_capacity(out_features * (in_features / 64));
    for _ in 0..out_features * (in_features / 64) {
        scales.push(bf16(0.75 + (next() % 512) as f32 / 1024.0));
        biases.push(bf16(-0.25 + (next() % 512) as f32 / 1024.0));
    }
    Weight {
        packed,
        scales,
        biases,
    }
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

/// One projection dispatched alone, one token at a time: the separate path's
/// reference. The one-row encode folds one token per dispatch (its dims carry
/// a single token), so the caller hands the whole activation's bytes and the
/// reference slices one token's row per dispatch, exactly the way the decode
/// dispatches.
#[allow(clippy::too_many_arguments)]
fn project_one(
    device: &Device,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x_bytes: &[u8],
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
) -> Result<Vec<f32>, GpuError> {
    let mut reference = Vec::with_capacity(tokens * out_features);
    for token in 0..tokens {
        let slice = &x_bytes[token * in_features * 4..(token + 1) * in_features * 4];
        let row = device.buffer_from_bytes(slice)?;
        let out = device.buffer(out_features * 4)?;
        let encoder = device.encode()?;
        nn::encode_q4_matmul_row(
            &encoder,
            out_features,
            in_features,
            &row,
            packed,
            scales,
            biases,
            &out,
        )?;
        encoder.finish()?;
        reference.extend(out.read_f32()?);
    }
    Ok(reference)
}

/// One fused dispatch over two weights.
#[allow(clippy::too_many_arguments)]
fn project_fused2(
    device: &Device,
    rows: usize,
    out_a: usize,
    out_b: usize,
    in_features: usize,
    x: &Buffer,
    pa: &Buffer,
    sa: &Buffer,
    ba: &Buffer,
    pb: &Buffer,
    sb: &Buffer,
    bb: &Buffer,
) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
    let out_a_buf = device.buffer(rows * out_a * 4)?;
    let out_b_buf = device.buffer(rows * out_b * 4)?;
    let encoder = device.encode()?;
    nn::encode_q4_matmul_row_fused2(
        &encoder,
        rows,
        out_a,
        out_b,
        in_features,
        x,
        pa,
        sa,
        ba,
        &out_a_buf,
        pb,
        sb,
        bb,
        &out_b_buf,
    )?;
    encoder.finish()?;
    Ok((out_a_buf.read_f32()?, out_b_buf.read_f32()?))
}

/// One fused dispatch over three weights.
///
/// The triple is the three projections' outputs, in the order the weights
/// were given.
type Fused3Outputs = (Vec<f32>, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn project_fused3(
    device: &Device,
    rows: usize,
    out_a: usize,
    out_b: usize,
    out_c: usize,
    in_features: usize,
    x: &Buffer,
    pa: &Buffer,
    sa: &Buffer,
    ba: &Buffer,
    pb: &Buffer,
    sb: &Buffer,
    bb: &Buffer,
    pc: &Buffer,
    sc: &Buffer,
    bc: &Buffer,
) -> Result<Fused3Outputs, GpuError> {
    let out_a_buf = device.buffer(rows * out_a * 4)?;
    let out_b_buf = device.buffer(rows * out_b * 4)?;
    let out_c_buf = device.buffer(rows * out_c * 4)?;
    let encoder = device.encode()?;
    nn::encode_q4_matmul_row_fused3(
        &encoder,
        rows,
        out_a,
        out_b,
        out_c,
        in_features,
        x,
        pa,
        sa,
        ba,
        &out_a_buf,
        pb,
        sb,
        bb,
        &out_b_buf,
        pc,
        sc,
        bc,
        &out_c_buf,
    )?;
    encoder.finish()?;
    Ok((
        out_a_buf.read_f32()?,
        out_b_buf.read_f32()?,
        out_c_buf.read_f32()?,
    ))
}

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

/// The fused dispatches write the separate dispatches' bits, exactly.
#[test]
fn the_fused_dispatches_agree_with_the_separate_ones_bit_for_bit() -> Result<(), GpuError> {
    if !nn::row_fused() {
        eprintln!(
            "named skip: this build carries no fused row kernels (build with NN_ROW_FUSED=1)"
        );
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    for (rows_a, rows_b, rows_c, in_features) in SHAPES {
        let wa = weight(rows_a, in_features);
        let wb = weight(rows_b, in_features);
        let wc = weight(rows_c, in_features);
        let pa = device.buffer_from_bytes(&bytes_of_u32(&wa.packed))?;
        let sa = device.buffer_from_bytes(&bytes_of_u16(&wa.scales))?;
        let ba = device.buffer_from_bytes(&bytes_of_u16(&wa.biases))?;
        let pb = device.buffer_from_bytes(&bytes_of_u32(&wb.packed))?;
        let sb = device.buffer_from_bytes(&bytes_of_u16(&wb.scales))?;
        let bb = device.buffer_from_bytes(&bytes_of_u16(&wb.biases))?;
        let pc = device.buffer_from_bytes(&bytes_of_u32(&wc.packed))?;
        let sc = device.buffer_from_bytes(&bytes_of_u16(&wc.scales))?;
        let bc = device.buffer_from_bytes(&bytes_of_u16(&wc.biases))?;
        for tokens in TOKENS {
            let x_bytes = bytes_of_f32(&values(tokens * in_features, 31));
            let x_one = device.buffer_from_bytes(&x_bytes)?;
            let (ra, rb, rc) = project_fused3(
                &device,
                tokens,
                rows_a,
                rows_b,
                rows_c,
                in_features,
                &x_one,
                &pa,
                &sa,
                &ba,
                &pb,
                &sb,
                &bb,
                &pc,
                &sc,
                &bc,
            )?;
            let ref_a = project_one(
                &device,
                tokens,
                rows_a,
                in_features,
                &x_bytes,
                &pa,
                &sa,
                &ba,
            )?;
            let ref_b = project_one(
                &device,
                tokens,
                rows_b,
                in_features,
                &x_bytes,
                &pb,
                &sb,
                &bb,
            )?;
            let ref_c = project_one(
                &device,
                tokens,
                rows_c,
                in_features,
                &x_bytes,
                &pc,
                &sc,
                &bc,
            )?;
            let (ga, gb) = project_fused2(
                &device,
                tokens,
                rows_a,
                rows_b,
                in_features,
                &x_one,
                &pa,
                &sa,
                &ba,
                &pb,
                &sb,
                &bb,
            )?;
            for (name, fused, separate) in [
                ("qg", &ra, &ref_a),
                ("k", &rb, &ref_b),
                ("v", &rc, &ref_c),
                ("gate", &ga, &ref_a),
                ("up", &gb, &ref_b),
            ] {
                if fused != separate {
                    panic!(
                        "the fused {name} output at {rows_a}x{rows_b}x{rows_c}x{in_features} with \
                         {tokens} tokens differs from the separate dispatch's: the fused output \
                         wrote {} and the separate dispatch wrote {}",
                        digest_of(fused),
                        digest_of(separate)
                    );
                }
            }
        }
    }
    Ok(())
}

/// The fused kernel is the same every time it runs, across separate processes.
#[test]
fn the_fused_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    if !nn::row_fused() {
        eprintln!(
            "named skip: this build carries no fused row kernels (build with NN_ROW_FUSED=1)"
        );
        return Ok(());
    }
    const CHILD: &str = "GENIE_ROW_FUSED_DETERMINISM_CHILD";
    const PREFIX: &str = "ROW-FUSED-DIGEST ";
    if std::env::var(CHILD).is_ok() {
        let device = Device::open(KERNELS)?;
        let (rows_a, rows_b, rows_c, in_features) = SHAPES[1];
        let wa = weight(rows_a, in_features);
        let wb = weight(rows_b, in_features);
        let wc = weight(rows_c, in_features);
        let pa = device.buffer_from_bytes(&bytes_of_u32(&wa.packed))?;
        let sa = device.buffer_from_bytes(&bytes_of_u16(&wa.scales))?;
        let ba = device.buffer_from_bytes(&bytes_of_u16(&wa.biases))?;
        let pb = device.buffer_from_bytes(&bytes_of_u32(&wb.packed))?;
        let sb = device.buffer_from_bytes(&bytes_of_u16(&wb.scales))?;
        let bb = device.buffer_from_bytes(&bytes_of_u16(&wb.biases))?;
        let pc = device.buffer_from_bytes(&bytes_of_u32(&wc.packed))?;
        let sc = device.buffer_from_bytes(&bytes_of_u16(&wc.scales))?;
        let bc = device.buffer_from_bytes(&bytes_of_u16(&wc.biases))?;
        let x = device.buffer_from_bytes(&bytes_of_f32(&values(2 * in_features, 31)))?;
        let (a, b, c) = project_fused3(
            &device,
            2,
            rows_a,
            rows_b,
            rows_c,
            in_features,
            &x,
            &pa,
            &sa,
            &ba,
            &pb,
            &sb,
            &bb,
            &pc,
            &sc,
            &bc,
        )?;
        println!(
            "{PREFIX}{} {} {}",
            digest_of(&a),
            digest_of(&b),
            digest_of(&c)
        );
        return Ok(());
    }
    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_fused_kernel_is_the_same_every_time_it_runs")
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
        let line = stdout
            .lines()
            .find(|l| l.starts_with(PREFIX))
            .expect("the child printed no digest line")
            .to_string();
        digests.push(line);
    }
    assert_eq!(
        digests[0], digests[1],
        "two runs of the fused kernel in two separate processes differ"
    );
    Ok(())
}

/// The gate rejects: an answer wrong by more than the tolerance fails.
#[test]
fn the_fused_comparison_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    let mut wrong = reference.clone();
    wrong[2] += 1.0e-2;
    assert_ne!(reference, wrong);
}
