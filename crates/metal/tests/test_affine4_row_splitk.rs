//! The split-K row matmul's numerical contract.
//!
//! The split-K pair (`q4_matmul_row_split`, `q4_matmul_row_split_reduce`)
//! cuts each output row's K dimension into slices, folds each slice in its
//! own threadgroup, and adds the slices in slice order. The per-slice fold is
//! the one-row kernel's own fold restricted to the slice's blocks, so a
//! slice's partial is exactly what the one-row kernel would accumulate over
//! those blocks — but the full row's sum crosses a boundary the unsplit
//! kernel never crosses, so the contract against the unsplit kernel and the
//! committed fold is the row family's **tolerance**, while the contract
//! against *itself* is **bit for bit**: the same split factor gives the same
//! bits every run, in every process.
//!
//! The kernels exist only in a split-K build (`NN_ROW_SPLITK=8` or `4`). A
//! build without them skips these tests and says so: a green run that
//! dispatched nothing would prove nothing.

use std::process::Command;

use metal::nn::{self, Buffer, Device, GpuError};

/// The kernels this test dispatches: the committed reference fold, the
/// one-row kernel (the unsplit reference), and the split-K pair.
const KERNELS: &[&str] = &[
    "q4_matmul_wide",
    nn::Q4_ROW_KERNEL,
    nn::Q4_ROW_SPLITK_KERNEL,
    nn::Q4_ROW_SPLITK_REDUCE_KERNEL,
];

/// The shapes the contract is checked over, `(out_features, in_features)`:
/// a width whose block count splits unevenly at factor 8, one that splits
/// evenly, and one shallow enough that the factor caps at two.
const SHAPES: [(usize, usize); 4] = [(96, 5120), (512, 2048), (32, 512), (64, 4096)];

/// The tokens the contract folds, inside the kernel's own bound.
const TOKENS: [usize; 3] = [1, 2, 8];

/// The largest deviation the split kernel may show against the unsplit
/// kernel, measured against the largest value in the same projection. The
/// two sum the row's terms in different orders (slices then boundaries
/// against one chain), which is the row family's tolerance situation; the
/// bound is the row contract's own scale-free bound.
const TOLERANCE: f32 = 8.0e-4;

/// The relative bound on values near zero, where a relative scale means
/// nothing.
const NEAR_ZERO_TOLERANCE: f32 = 8.0e-2;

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

/// A deterministic affine 4-bit weight: nibbles spread over the range,
/// scales and biases near one, so a kernel that read the wrong nibble, the
/// wrong slice's blocks, or the wrong row would not agree.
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

/// The committed fold, on the host, in the input's column order.
fn reference_fold(
    x: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    tokens: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * out_features];
    for token in 0..tokens {
        for col in 0..out_features {
            let mut total = 0.0f32;
            for group in 0..in_features / 64 {
                let scale = f32::from_bits((scales[col * (in_features / 64) + group] as u32) << 16);
                let bias = f32::from_bits((biases[col * (in_features / 64) + group] as u32) << 16);
                for item in 0..64 {
                    let j = group * 64 + item;
                    let word = packed[col * (in_features / 8) + group * 8 + item / 8];
                    let nibble = ((word >> ((item % 8) * 4)) & 0xF) as f32;
                    total += x[token * in_features + j] * (nibble * scale + bias);
                }
            }
            out[token * out_features + col] = total;
        }
    }
    out
}

/// The worst deviation of an output from a reference, scale-free: the
/// absolute worst against the projection's largest value, plus the relative
/// worst on values that are not near zero.
fn deviation(reference: &[f32], actual: &[f32]) -> (f32, f32) {
    let mut worst_relative = 0.0f32;
    let mut largest = 0.0f32;
    let mut worst_absolute = 0.0f32;
    for (expected, got) in reference.iter().zip(actual.iter()) {
        largest = largest.max(expected.abs());
        worst_absolute = worst_absolute.max((got - expected).abs());
        if expected.abs() > largest * 1.0e-3 {
            worst_relative = worst_relative.max((got - expected).abs() / expected.abs());
        }
    }
    let scaled = if largest > 0.0 {
        worst_absolute / largest
    } else {
        0.0
    };
    (worst_relative, scaled)
}

/// One projection dispatched through the split-K pair.
#[allow(clippy::too_many_arguments)]
fn project_split(
    device: &Device,
    tokens: usize,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    partials: &Buffer,
) -> Result<Vec<f32>, GpuError> {
    let out = device.buffer(tokens * out_features * 4)?;
    let encoder = device.encode()?;
    nn::encode_q4_matmul_row_splitk(
        &encoder,
        tokens,
        out_features,
        in_features,
        x,
        packed,
        scales,
        biases,
        partials,
        &out,
    )?;
    encoder.finish()?;
    out.read_f32()
}

/// One projection dispatched through the unsplit one-row kernel, one token
/// per dispatch, stacked: the separate path the decode takes today.
#[allow(clippy::too_many_arguments)]
fn project_unsplit(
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

/// The split kernel agrees with the unsplit kernel and the committed fold at
/// the stated tolerance, at every shape and token count the row path runs.
#[test]
fn the_split_kernel_agrees_with_the_unsplit_kernel_and_the_fold() -> Result<(), GpuError> {
    if !nn::row_splitk_enabled() {
        eprintln!("named skip: this build carries no split-K row kernels (build with NN_ROW_SPLITK=8 or 4)");
        return Ok(());
    }
    let device = Device::open(KERNELS)?;
    let slices = nn::row_splitk_factor();
    let partials = device.buffer(nn::q4_row_splitk_partial_bytes(
        SHAPES.iter().map(|s| s.0).max().unwrap(),
    ))?;
    for (out_features, in_features) in SHAPES {
        let w = weight(out_features, in_features);
        let packed = device.buffer_from_bytes(&bytes_of_u32(&w.packed))?;
        let scales = device.buffer_from_bytes(&bytes_of_u16(&w.scales))?;
        let biases = device.buffer_from_bytes(&bytes_of_u16(&w.biases))?;
        for tokens in TOKENS {
            let x = values(tokens * in_features, 41 + tokens as u64);
            let x_bytes = bytes_of_f32(&x);
            let x_buffer = device.buffer_from_bytes(&x_bytes)?;

            let committed = reference_fold(
                &x,
                &w.packed,
                &w.scales,
                &w.biases,
                tokens,
                out_features,
                in_features,
            );
            let unsplit = project_unsplit(
                &device,
                tokens,
                out_features,
                in_features,
                &x_bytes,
                &packed,
                &scales,
                &biases,
            )?;
            let split = project_split(
                &device,
                tokens,
                out_features,
                in_features,
                &x_buffer,
                &packed,
                &scales,
                &biases,
                &partials,
            )?;

            let (relative, scaled) = deviation(&committed, &split);
            assert!(
                scaled <= TOLERANCE && relative <= NEAR_ZERO_TOLERANCE,
                "the split kernel at {out_features}x{in_features} with {tokens} tokens differs \
                 from the committed fold by {scaled} of the largest value ({relative} relative), \
                 which is more than the contract states"
            );
            let (relative, scaled) = deviation(&unsplit, &split);
            assert!(
                scaled <= TOLERANCE && relative <= NEAR_ZERO_TOLERANCE,
                "the split kernel at {out_features}x{in_features} with {tokens} tokens differs \
                 from the unsplit kernel by {scaled} of the largest value ({relative} relative), \
                 which is more than the contract states"
            );
        }
    }
    let _ = slices;
    Ok(())
}

/// The split kernel is the same every time it runs, across separate
/// processes, at this build's own factor: the fixed slice map and the fixed
/// slice-order reduction are the whole contract.
#[test]
fn the_split_kernel_is_the_same_every_time_it_runs() -> Result<(), GpuError> {
    if !nn::row_splitk_enabled() {
        eprintln!("named skip: this build carries no split-K row kernels (build with NN_ROW_SPLITK=8 or 4)");
        return Ok(());
    }
    const CHILD: &str = "GENIE_ROW_SPLITK_DETERMINISM_CHILD";
    const PREFIX: &str = "ROW-SPLITK-DIGEST ";
    if std::env::var(CHILD).is_ok() {
        let device = Device::open(KERNELS)?;
        let (out_features, in_features) = SHAPES[0];
        let w = weight(out_features, in_features);
        let packed = device.buffer_from_bytes(&bytes_of_u32(&w.packed))?;
        let scales = device.buffer_from_bytes(&bytes_of_u16(&w.scales))?;
        let biases = device.buffer_from_bytes(&bytes_of_u16(&w.biases))?;
        let x = device.buffer_from_bytes(&bytes_of_f32(&values(2 * in_features, 41)))?;
        let partials = device.buffer(nn::q4_row_splitk_partial_bytes(out_features))?;
        let split = project_split(
            &device,
            2,
            out_features,
            in_features,
            &x,
            &packed,
            &scales,
            &biases,
            &partials,
        )?;
        println!("{PREFIX}{}", digest_of(&split));
        return Ok(());
    }
    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut digests = Vec::new();
    for _ in 0..2 {
        let output = Command::new(&exe)
            .arg("--exact")
            .arg("the_split_kernel_is_the_same_every_time_it_runs")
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
        "two runs of the split kernel in two separate processes differ, so the fixed-order \
         reduction is not fixed"
    );
    Ok(())
}

/// The gate rejects: an answer wrong by more than the tolerance fails the
/// comparison.
#[test]
fn the_split_comparison_rejects_an_answer_that_is_wrong() {
    let reference = vec![1.0f32, -2.0, 0.5, 4.0];
    let mut wrong = reference.clone();
    wrong[2] += 1.0e-2;
    let (relative, scaled) = deviation(&reference, &wrong);
    assert!(
        scaled > TOLERANCE || relative > NEAR_ZERO_TOLERANCE,
        "a value wrong by a hundred times the tolerance passed the comparison"
    );
}
