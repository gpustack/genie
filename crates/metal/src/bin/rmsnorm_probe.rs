//! The RMS norm probe.
//!
//! The program measures the RMS norm over the shapes a decode dispatches it
//! at, and prints the measurement as JSON on standard output, so two machines
//! can be compared without a bespoke parser.
//!
//! # What the shapes are
//!
//! Every shape in the list is a norm the model runs for one decoded token,
//! with the row's width and the row count the model's checkpoint stores. The
//! count says how many times a decode dispatches that norm. The last shape is
//! a block's rows rather than a token's, because the prefill runs the same
//! norm over a block.
//!
//! # What the numbers mean
//!
//! The reported time is the smallest of the measured iterations' GPU
//! durations. The device lowers its clock when it has nothing to do, so a
//! sample that caught the device in that state is the device's power state and
//! not the kernel's cost; the smallest sample is the one that measures the
//! kernel.
//!
//! Every repeat of a measurement reads a slab of its own, so the measurement
//! reads the memory rather than the cache.
//!
//! # The kernel's own numbers
//!
//! The kernel folds a row's terms in the threadgroup's order rather than the
//! input's, so it agrees with the host's fold to a tolerance rather than bit
//! for bit. The probe reports the deviation and the tolerance it is held to.
//!
//! # The width the row is folded by
//!
//! The row is folded by the threadgroup the host's rule names, and the probe
//! reports that width. A caller can name another width with
//! `RMSNORM_PROBE_LANES`, which is how a kernel is measured at a width other
//! than the one the host picks.

use std::process::ExitCode;

use metal::nn::{rmsnorm_lanes, Buffer, Device, Encoder};
use serde::Serialize;

/// The shapes a decode dispatches the norm at.
///
/// The comment names the norm, and the count says how many times a decode
/// dispatches it.
const SHAPES: &[(&str, usize, usize, usize)] = &[
    ("text.norm", 5120, 1, 65),
    ("self_attn.q_norm", 256, 24, 16),
    ("self_attn.k_norm", 256, 4, 16),
    ("prefill.block", 5120, 64, 1),
];

/// The largest relative deviation the kernel may show against the host's fold.
const RELATIVE_TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the kernel may show against the host's fold.
///
/// The bound is scaled by the largest output, so it is a statement about the
/// shape rather than about a constant.
const ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// How many warmup iterations run.
const WARMUP_ITERATIONS: usize = 3;

/// How many measured iterations run.
const MEASURED_ITERATIONS: usize = 20;

/// The bytes the probe's repeated reads should move together.
///
/// The device's cache holds part of a slab, so a probe that reads the same
/// slab several times measures the cache and not the memory. The probe
/// therefore gives each repeat a slab of its own, and the slabs together are
/// larger than any cache the device is likely to hold.
const POOL_BYTES: u64 = 512 * 1024 * 1024;

/// The largest number of repeats one measurement carries.
///
/// The bound keeps the pool's allocation finite when a shape's slab is small.
const MAX_REPEATS: usize = 32768;

/// The norm's epsilon.
const EPS: f32 = 1.0e-6;

/// One measured shape.
#[derive(Debug, Serialize)]
struct Record {
    /// Which norm the shape is.
    pub shape: &'static str,
    /// How many times a decode dispatches the norm.
    pub dispatches: usize,
    /// The threads one row was folded by.
    pub lanes: usize,
    /// The smallest GPU duration, in seconds.
    pub seconds: f64,
    /// The duration in microseconds.
    pub microseconds: f64,
    /// The row's width.
    pub width: usize,
    /// The row count.
    pub rows: usize,
    /// The kernel's largest relative deviation from the host's fold.
    pub relative_deviation: f32,
    /// The kernel's largest absolute deviation from the host's fold.
    pub absolute_deviation: f32,
    /// Whether the deviation is inside the tolerance.
    pub within_tolerance: bool,
}

/// The whole payload.
#[derive(Debug, Serialize)]
struct Payload {
    /// The device the measurement ran on.
    pub device: String,
    /// The measured records.
    pub records: Vec<Record>,
}

fn main() -> ExitCode {
    match run() {
        Ok((payload, failed)) => {
            println!("{payload}");
            if failed {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(message) => {
            eprintln!("rmsnorm-probe: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the probe and render its payload.
fn run() -> Result<(String, bool), String> {
    let device = Device::open(&["rmsnorm"]).map_err(|error| error.to_string())?;
    let name = device.name();

    let mut records = Vec::new();
    let mut failed = false;

    for &(shape, width, rows, dispatches) in SHAPES {
        // Every repeat reads a slab of its own, and the slabs together are
        // larger than the cache, so the repeats read the memory.
        let slab_values = width * rows;
        let slab_bytes = (slab_values * 4) as u64;
        let repeats = ((pool_bytes() / slab_bytes.max(1)) as usize).clamp(1, max_repeats());

        let pool_values = values(slab_values * repeats, 7);
        let pool = device
            .buffer_from_bytes(&bytes_of_f32(&pool_values))
            .map_err(|error| error.to_string())?;
        let weight = values(width, 29);
        let weight_buffer = device
            .buffer_from_bytes(&bytes_of_f32(&weight))
            .map_err(|error| error.to_string())?;
        let out = device
            .buffer(slab_values * 4)
            .map_err(|error| error.to_string())?;

        let seconds = measure(&device, width, rows, &pool, &weight_buffer, &out, repeats)?;

        // The last repeat's slab is the one the output holds, and the host's
        // fold of that slab is the reference.
        let reference = fold(&pool_values, repeats - 1, width, rows, &weight);
        let measured = out.read_f32().map_err(|error| error.to_string())?;
        let (relative, absolute, within) = compare(&reference, &measured);
        if !within {
            failed = true;
            eprintln!("rmsnorm-probe: {shape}: the deviation is outside the tolerance");
        }
        eprintln!(
            "rmsnorm-probe: {shape} {width}x{rows}, {} lanes: {:.3} us",
            lanes(width),
            seconds * 1.0e6
        );

        records.push(Record {
            shape,
            dispatches,
            lanes: lanes(width),
            seconds,
            microseconds: seconds * 1.0e6,
            width,
            rows,
            relative_deviation: relative,
            absolute_deviation: absolute,
            within_tolerance: within,
        });
    }

    let payload = Payload {
        device: name,
        records,
    };
    let rendered = serde_json::to_string_pretty(&payload).map_err(|error| error.to_string())?;
    Ok((rendered, failed))
}

/// Measure the norm at one shape.
fn measure(
    device: &Device,
    width: usize,
    rows: usize,
    pool: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    repeats: usize,
) -> Result<f64, String> {
    let mut samples = Vec::with_capacity(MEASURED_ITERATIONS);
    for iteration in 0..(WARMUP_ITERATIONS + MEASURED_ITERATIONS) {
        // The repeats go into one command buffer, so the buffer's own cost is
        // paid once rather than once per dispatch.
        let encoder = device.encode().map_err(|error| error.to_string())?;
        for slab in 0..repeats {
            dispatch(
                &encoder,
                width,
                rows,
                pool,
                weight,
                out,
                slab * slab_values(width, rows) * 4,
            )?;
        }
        let timing = encoder.finish_timed().map_err(|error| error.to_string())?;
        if iteration >= WARMUP_ITERATIONS {
            let seconds = (timing.gpu_end_seconds - timing.gpu_start_seconds) / repeats as f64;
            if seconds > 0.0 {
                samples.push(seconds);
            }
        }
    }
    if samples.is_empty() {
        return Err("the device reported no usable duration".to_owned());
    }
    // The smallest sample is the kernel's cost at the clock the device runs
    // the decode at. A sample that caught the device in a low-power state is
    // the device's power state and not the kernel's cost.
    samples.sort_by(|left, right| left.total_cmp(right));
    Ok(samples[0])
}

/// Bind and dispatch the norm over one slab.
///
/// The dispatch is the production one: the same kernel, the same threadgroup
/// width the host's rule names. The buffer is bound at an offset rather than
/// through `encode_rmsnorm`, because the probe reads a different slab on
/// every repeat.
fn dispatch(
    encoder: &Encoder<'_>,
    width: usize,
    rows: usize,
    pool: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    offset: usize,
) -> Result<(), String> {
    encoder.bind_at(0, pool, offset);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [width as u32, rows as u32]);
    encoder.set_f32(4, EPS);
    encoder
        .dispatch_threadgroups(metal::nn::RMSNORM_KERNEL, rows, 1, lanes(width))
        .map_err(|error| error.to_string())?;
    Ok(())
}

/// The threads one row is folded by.
///
/// The host's rule names the width, and a caller can name another one.
fn lanes(width: usize) -> usize {
    match std::env::var("RMSNORM_PROBE_LANES") {
        Ok(value) => value.parse().unwrap_or_else(|_| rmsnorm_lanes(width)),
        Err(_) => rmsnorm_lanes(width),
    }
}

/// The number of floats one slab holds.
fn slab_values(width: usize, rows: usize) -> usize {
    width * rows
}

/// The pool the probe reads from, in bytes, when the caller names one.
fn pool_bytes() -> u64 {
    match std::env::var("RMSNORM_POOL_BYTES") {
        Ok(value) => value.parse().unwrap_or(POOL_BYTES),
        Err(_) => POOL_BYTES,
    }
}

/// The largest number of repeats one measurement carries, when the caller
/// names one.
fn max_repeats() -> usize {
    match std::env::var("RMSNORM_MAX_REPEATS") {
        Ok(value) => value.parse().unwrap_or(MAX_REPEATS),
        Err(_) => MAX_REPEATS,
    }
}

/// The host's fold of one slab's rows.
///
/// The reference sums the row's terms in the input's order, one `fma` at a
/// time, so it is the order the kernel used before it took a threadgroup.
fn fold(pool: &[f32], slab: usize, width: usize, rows: usize, weight: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(width * rows);
    let base = slab * width * rows;
    for row in 0..rows {
        let src = &pool[base + row * width..base + (row + 1) * width];
        let mut total = 0.0f32;
        for value in src {
            total = (*value).mul_add(*value, total);
        }
        let scale = 1.0f32 / (total / width as f32 + EPS).sqrt();
        for (index, value) in src.iter().enumerate() {
            out.push(value * scale * weight[index]);
        }
    }
    out
}

/// The comparison between the host's fold and the kernel's output.
///
/// The bounds are the contract's: a value passes when its absolute error is
/// within the absolute bound **or** its relative error is within the relative
/// bound. The absolute bound is scaled by the largest output, so it is a
/// statement about the shape rather than about a constant.
fn compare(reference: &[f32], measured: &[f32]) -> (f32, f32, bool) {
    let largest = reference.iter().fold(0.0f32, |most, v| most.max(v.abs()));
    let bound = ABSOLUTE_TOLERANCE * largest.max(1.0);
    let mut relative = 0.0f32;
    let mut absolute = 0.0f32;
    let mut passed = true;
    for (expected, got) in reference.iter().zip(measured.iter()) {
        let error = (got - expected).abs();
        absolute = absolute.max(error);
        if expected.abs() > largest * 1.0e-3 {
            relative = relative.max(error / expected.abs());
        }
        let value_relative = error / expected.abs().max(f32::MIN_POSITIVE);
        if error > bound && value_relative > RELATIVE_TOLERANCE {
            passed = false;
        }
    }
    (relative, absolute, passed)
}

/// The values a slab holds.
///
/// The values are in minus one to one, so the fold's sum cannot overflow.
fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let raw = (state >> 8) as f32 / (1u32 << 24) as f32;
            raw * 2.0 - 1.0
        })
        .collect()
}

/// The bytes of a float array.
fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}
