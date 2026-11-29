//! The decode matmul probe.
//!
//! The program measures the one-row matmul kernels over the shapes a decode
//! actually runs and prints the measurement as JSON on standard output, so two
//! machines can be compared without a bespoke parser. With `--out` it writes the
//! same payload into a file, which is the record a measurement round keeps.
//!
//! # What the shapes are
//!
//! Every shape in the list is a projection the model runs for one decoded
//! token, with the output rows and the input width the model's checkpoint
//! stores. The list is the decode's whole matmul census: the dispatches the
//! shapes add up to are the `q4_matmul` dispatches a decode forward makes, so
//! the times measured here are the decode's matmul row.
//!
//! # What the two kernels are
//!
//! - `q4_matmul` — one lane per (output row, token), the weight read one
//!   32-bit word at a time.
//! - `q4_matmul_wide` — the same lane for the same job and the same order of
//!   the terms, with the weight read sixteen bytes at a time.
//!
//! # What the numbers mean
//!
//! The kernels compute the same product, so their times are comparable
//! directly, and the probe checks that they produce the same bits. The
//! reported time is the median of the measured iterations' GPU durations, so
//! the launch overhead and the host's scheduling do not enter it. The
//! **bandwidth** figure is the weight's bytes divided by the time, which is
//! what says whether a shape is moving memory at the device's rate.
//!
//! The simdgroup-per-row kernel sums the row's terms in the simdgroup's order
//! rather than the input's, so it agrees with the other two to a tolerance
//! rather than bit for bit, and the probe reports that deviation.
//!
//! A decode reads the whole weight for one token, so the weight's traffic is
//! the decode's traffic and the bandwidth figure is the decode's bandwidth.

use std::path::PathBuf;
use std::process::ExitCode;

use metal::nn::{self, Buffer, Device, Encoder};
use serde::Serialize;

/// The file the payload is written to when `--out` names a directory.
const PAYLOAD_NAME: &str = "decode-matmul-probe.json";

/// The shapes a decode runs, with the output rows and the input width.
///
/// Every entry is a projection in the model's checkpoint. The comment names it,
/// and the count says how many times a decode dispatches it.
const SHAPES: &[(&str, usize, usize, usize)] = &[
    ("mlp.gate_proj", 17408, 5120, 64),
    ("mlp.up_proj", 17408, 5120, 64),
    ("mlp.down_proj", 5120, 17408, 64),
    ("linear_attn.in_proj_qkv", 10240, 5120, 48),
    ("linear_attn.in_proj_z", 6144, 5120, 48),
    ("linear_attn.in_proj_a", 48, 5120, 48),
    ("linear_attn.in_proj_b", 48, 5120, 48),
    ("linear_attn.out_proj", 5120, 768, 48),
    ("self_attn.q_proj", 12288, 5120, 16),
    ("self_attn.k_proj", 1024, 5120, 16),
    ("self_attn.v_proj", 1024, 5120, 16),
    ("self_attn.o_proj", 5120, 6144, 16),
    ("lm_head", 248320, 5120, 1),
];

/// The kernels the probe compares.
const KERNELS: &[&str] = &[nn::Q4_WIDE_KERNEL, "q4_matmul", nn::Q4_ROW_KERNEL];

/// The largest relative deviation the simdgroup-per-row kernel may show
/// against the host's fold.
///
/// The host's fold sums a row's terms into one accumulator, one `fma` at a
/// time, so its own rounding grows with the row's length. The bound is the
/// chain's rounding at the model's widest input, and it is the bound the
/// numerical contract pins in `crates/metal/tests/test_affine4_row.rs`.
const ROW_RELATIVE_TOLERANCE: f32 = 1.0e-3;

/// The largest absolute deviation the simdgroup-per-row kernel may show.
///
/// The bound is scaled by the largest output, so it is a statement about the
/// shape rather than about a constant.
const ROW_ABSOLUTE_TOLERANCE: f32 = 1.0e-3;

/// How many warmup iterations run unless the caller says otherwise.
const DEFAULT_WARMUP_ITERATIONS: usize = 3;

/// How many measured iterations run unless the caller says otherwise.
const DEFAULT_MEASURED_ITERATIONS: usize = 10;

/// How many dispatches one command buffer carries.
///
/// The device's scheduling for a command buffer is not the kernel's cost, and
/// at these shapes it is the larger of the two. Repeating the dispatch inside
/// one buffer divides it out.
const DEFAULT_REPEATS: usize = 4;

/// The bytes the probe's repeated reads should move together.
///
/// The device's cache holds part of a weight, so a probe that reads the same
/// weight several times measures the cache and not the memory. The probe
/// therefore gives each repeat a slab of its own, and the slabs together are
/// larger than any cache the device is likely to hold, so every repeat reads
/// the memory.
const DEFAULT_POOL_BYTES: u64 = 512 * 1024 * 1024;

/// The widest shape the probe checks against a host reference.
///
/// A host reference folds the whole product on the CPU, so the probe only pays
/// for it where the product is small enough to fold in a reasonable time.
const HOST_REFERENCE_LIMIT: usize = 200_000_000;

/// One measured kernel at one shape.
#[derive(Debug, Serialize)]
struct Record {
    /// Which projection the shape is.
    pub tensor: &'static str,
    /// Which kernel ran.
    pub kernel: &'static str,
    /// How many times a decode dispatches the projection.
    pub dispatches: usize,
    /// The median GPU duration, in seconds.
    pub seconds: f64,
    /// The weight's bytes divided by the time, in bytes per second.
    pub bytes_per_second: f64,
    /// The weight's bytes, with the scales and the biases.
    pub bytes: u64,
    /// The output rows the weight had.
    pub out_features: usize,
    /// The input width one row was.
    pub in_features: usize,
}

/// The comparison between the two kernels at one shape.
#[derive(Debug, Serialize)]
struct Agreement {
    /// Which projection the shape is.
    pub tensor: &'static str,
    /// Whether the two kernels produced the same bits.
    pub bit_for_bit: bool,
    /// The first output element that differed, when one did.
    pub first_difference: Option<usize>,
    /// The number of output elements compared.
    pub compared: usize,
    /// Whether the host's own fold agrees with the kernels.
    pub host_agrees: Option<bool>,
    /// The simdgroup-per-row kernel's largest relative deviation from the
    /// host's fold, when the host's fold was computed.
    pub row_relative_deviation: Option<f32>,
    /// The simdgroup-per-row kernel's largest absolute deviation from the
    /// host's fold, when the host's fold was computed.
    pub row_absolute_deviation: Option<f32>,
    /// Whether the simdgroup-per-row kernel is inside the pinned tolerance.
    pub row_within_tolerance: Option<bool>,
}

/// The whole payload.
#[derive(Debug, Serialize)]
struct Payload {
    /// The device the measurement ran on.
    pub device: String,
    /// The measured records.
    pub records: Vec<Record>,
    /// The comparisons between the kernels.
    pub agreements: Vec<Agreement>,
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
            eprintln!("decode-matmul-probe: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the probe and render its payload.
fn run() -> Result<(String, bool), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let device = Device::open(KERNELS).map_err(|error| error.to_string())?;
    let name = device.name();

    let mut records = Vec::new();
    let mut agreements = Vec::new();
    let mut failed = false;

    for &(tensor, out_features, in_features, dispatches) in SHAPES {
        let (packed, scales, biases) = weight(out_features, in_features);
        let packed_bytes = bytes_of_u32(&packed);
        let scale_bytes = bytes_of_u16(&scales);
        let bias_bytes = bytes_of_u16(&biases);

        // Every repeat reads a slab of its own, so the repeats together move
        // more than the cache holds and each of them reads the memory.
        let slab_bytes = (packed_bytes.len() + scale_bytes.len() + bias_bytes.len()) as u64;
        let repeats = arguments
            .repeats
            .min(((DEFAULT_POOL_BYTES / slab_bytes.max(1)) as usize).max(1));

        let packed_buffer =
            pool(&device, &packed_bytes, repeats).map_err(|error| error.to_string())?;
        let scale_buffer =
            pool(&device, &scale_bytes, repeats).map_err(|error| error.to_string())?;
        let bias_buffer = pool(&device, &bias_bytes, repeats).map_err(|error| error.to_string())?;

        let x = values(in_features, 23);
        let x_buffer = device
            .buffer_from_bytes(&bytes_of_f32(&x))
            .map_err(|error| error.to_string())?;
        let out = device
            .buffer(out_features * 4)
            .map_err(|error| error.to_string())?;

        let bytes = (packed_bytes.len() + scale_bytes.len() + bias_bytes.len()) as u64;
        let mut outputs = Vec::new();
        for kernel in KERNELS {
            // The first pass warms the device's clocks and the shape's pages,
            // and the second pass is the one that is recorded.
            let _ = measure(
                &device,
                kernel,
                out_features,
                in_features,
                &x_buffer,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out,
                arguments.warmup_iterations,
                arguments.measured_iterations,
                repeats,
            );
            let seconds = match measure(
                &device,
                kernel,
                out_features,
                in_features,
                &x_buffer,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out,
                arguments.warmup_iterations,
                arguments.measured_iterations,
                repeats,
            ) {
                Ok(seconds) => seconds,
                Err(error) => {
                    eprintln!(
                        "decode-matmul-probe: {kernel} at {out_features}x{in_features}: {error}"
                    );
                    failed = true;
                    continue;
                }
            };
            records.push(Record {
                tensor,
                kernel,
                dispatches,
                seconds,
                bytes_per_second: bytes as f64 / seconds,
                bytes,
                out_features,
                in_features,
            });
            // The output is read here, before the next kernel overwrites it.
            let values = out.read_f32().map_err(|error| error.to_string())?;
            outputs.push((kernel, values));
        }

        // The two kernels have to produce the same bits. The comparison is on
        // the raw words, so a difference of one bit in the last place is a
        // difference and not a rounding.
        let mut agreement = Agreement {
            tensor,
            bit_for_bit: true,
            first_difference: None,
            compared: 0,
            host_agrees: None,
            row_relative_deviation: None,
            row_absolute_deviation: None,
            row_within_tolerance: None,
        };
        if let (Some((_, first)), Some((_, second))) = (outputs.first(), outputs.get(1)) {
            agreement.compared = first.len().min(second.len());
            for (index, (left, right)) in first.iter().zip(second.iter()).enumerate() {
                if left.to_bits() != right.to_bits() {
                    agreement.bit_for_bit = false;
                    agreement.first_difference = Some(index);
                    break;
                }
            }
            if !agreement.bit_for_bit {
                failed = true;
                eprintln!(
                    "decode-matmul-probe: {tensor}: the two kernels differ at output {index}",
                    index = agreement.first_difference.unwrap_or(0)
                );
            }
            if out_features * in_features <= HOST_REFERENCE_LIMIT {
                let reference = fold(&packed, &scales, &biases, &x, out_features, in_features);
                agreement.host_agrees = Some(
                    reference
                        .iter()
                        .zip(first.iter())
                        .all(|(left, right)| left.to_bits() == right.to_bits()),
                );
                if agreement.host_agrees == Some(false) {
                    failed = true;
                    eprintln!("decode-matmul-probe: {tensor}: the host's fold disagrees");
                }
                // The simdgroup-per-row kernel sums the row's terms in the
                // simdgroup's order, so it is compared against the host's fold
                // at the pinned tolerance rather than bit for bit.
                if let Some((_, row)) = outputs
                    .iter()
                    .find(|(kernel, _)| **kernel == nn::Q4_ROW_KERNEL)
                {
                    let (relative, absolute) = deviation(&reference, row);
                    let largest = reference
                        .iter()
                        .fold(0.0f32, |most, value| most.max(value.abs()));
                    let bound = ROW_ABSOLUTE_TOLERANCE * largest.max(1.0);
                    let within = relative <= ROW_RELATIVE_TOLERANCE || absolute <= bound;
                    agreement.row_relative_deviation = Some(relative);
                    agreement.row_absolute_deviation = Some(absolute);
                    agreement.row_within_tolerance = Some(within);
                    if !within {
                        failed = true;
                        eprintln!(
                            "decode-matmul-probe: {tensor}: the simdgroup-per-row kernel differs \
                             from the host's fold by {relative} relative and {absolute} absolute"
                        );
                    }
                }
            }
        }
        agreements.push(agreement);
    }

    let payload = Payload {
        device: name,
        records,
        agreements,
    };
    let rendered = serde_json::to_string_pretty(&payload)
        .map_err(|error| format!("cannot render the payload: {error}"))?;

    if let Some(directory) = arguments.out {
        std::fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
        let path = directory.join(PAYLOAD_NAME);
        std::fs::write(&path, format!("{rendered}\n"))
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    Ok((rendered, failed))
}

/// Measure one kernel at one shape, and return the median GPU duration.
#[allow(clippy::too_many_arguments)]
fn measure(
    device: &Device,
    kernel: &str,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    warmup: usize,
    iterations: usize,
    repeats: usize,
) -> Result<f64, String> {
    let mut samples = Vec::with_capacity(iterations);
    for iteration in 0..(warmup + iterations) {
        // The repeats go into one command buffer, so the buffer's own cost is
        // paid once rather than once per dispatch. A single dispatch's duration
        // carries the device's scheduling, which is not the kernel's cost and
        // which at these shapes is larger than the kernel's.
        let encoder = device.encode().map_err(|error| error.to_string())?;
        for slab in 0..repeats {
            dispatch(
                &encoder,
                kernel,
                out_features,
                in_features,
                x,
                packed,
                scales,
                biases,
                out,
                slab,
                repeats,
            )?;
        }
        let timing = encoder.finish_timed().map_err(|error| error.to_string())?;
        if iteration >= warmup {
            let seconds = (timing.gpu_end_seconds - timing.gpu_start_seconds) / repeats as f64;
            if seconds > 0.0 {
                samples.push(seconds);
            }
        }
    }
    if samples.is_empty() {
        return Err("the device reported no usable duration".to_owned());
    }
    samples.sort_by(|left, right| left.total_cmp(right));
    Ok(samples[samples.len() / 2])
}

/// Bind and dispatch one kernel.
#[allow(clippy::too_many_arguments)]
fn dispatch(
    encoder: &Encoder<'_>,
    kernel: &str,
    out_features: usize,
    in_features: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    slab: usize,
    slabs: usize,
) -> Result<(), String> {
    let packed_offset = slab * packed.len() / slabs;
    let scale_offset = slab * scales.len() / slabs;
    let bias_offset = slab * biases.len() / slabs;
    if kernel == nn::Q4_WIDE_KERNEL {
        encoder.bind(0, x);
        encoder.bind_at(1, packed, packed_offset);
        encoder.bind_at(2, scales, scale_offset);
        encoder.bind_at(3, biases, bias_offset);
        encoder.bind(4, out);
        encoder.set_u32x3(5, [1, out_features as u32, in_features as u32]);
        encoder
            .dispatch(nn::Q4_WIDE_KERNEL, out_features, 1, 1)
            .map_err(|error| error.to_string())?;
        return Ok(());
    }
    if kernel == nn::Q4_ROW_KERNEL {
        // The simdgroup-per-row kernel's grid is one threadgroup per output
        // row, and the threadgroup is one simdgroup.
        encoder.bind(0, x);
        encoder.bind_at(1, packed, packed_offset);
        encoder.bind_at(2, scales, scale_offset);
        encoder.bind_at(3, biases, bias_offset);
        encoder.bind(4, out);
        encoder.set_u32x3(5, [1, out_features as u32, in_features as u32]);
        encoder
            .dispatch_threadgroups(nn::Q4_ROW_KERNEL, out_features, 1, nn::Q4_ROW_LANES)
            .map_err(|error| error.to_string())?;
        return Ok(());
    }
    encoder.bind(0, x);
    encoder.bind_at(1, packed, packed_offset);
    encoder.bind_at(2, scales, scale_offset);
    encoder.bind_at(3, biases, bias_offset);
    encoder.bind(4, out);
    encoder.set_u32x3(5, [1, out_features as u32, in_features as u32]);
    encoder
        .dispatch("q4_matmul", out_features, 1, 1)
        .map_err(|error| error.to_string())?;
    Ok(())
}

/// A buffer holding the same bytes in every slab.
///
/// The probe gives each repeat a slab of its own, so the repeated reads move
/// more than the cache holds and each of them reads the memory.
fn pool(device: &Device, bytes: &[u8], slabs: usize) -> Result<Buffer, metal::nn::GpuError> {
    let mut buffer = device.buffer(bytes.len() * slabs)?;
    for slab in 0..slabs {
        let offset = slab * bytes.len();
        buffer.write_range(offset, bytes)?;
    }
    Ok(buffer)
}

/// Fold the product on the host, the way the kernels do.
///
/// The order is the kernels' order: the input's columns in order, one term
/// each, with the dequantised weight written out the way the kernels write
/// it.
fn fold(
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    x: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let words_per_row = in_features / 8;
    let groups_per_row = in_features / 64;
    let mut out = vec![0.0f32; out_features];
    for n in 0..out_features {
        let row = &packed[n * words_per_row..(n + 1) * words_per_row];
        let scale_row = &scales[n * groups_per_row..(n + 1) * groups_per_row];
        let bias_row = &biases[n * groups_per_row..(n + 1) * groups_per_row];
        let mut total = 0.0f32;
        for g in 0..groups_per_row {
            let scale = bf16_to_f32(scale_row[g]);
            let bias = bf16_to_f32(bias_row[g]);
            let base = g * 64;
            for e in 0..64 {
                let j = base + e;
                let word = row[j >> 3];
                let nibble = (word >> ((j & 7) * 4)) & 0xF_u32;
                total = x[j].mul_add(nibble as f32 * scale + bias, total);
            }
        }
        out[n] = total;
    }
    out
}

/// The worst deviation of one kernel's output from another's.
///
/// The relative deviation is measured over the values that have a scale, and
/// the absolute one over every value.
fn deviation(reference: &[f32], actual: &[f32]) -> (f32, f32) {
    let largest = reference
        .iter()
        .fold(0.0f32, |most, value| most.max(value.abs()));
    let mut relative = 0.0f32;
    let mut absolute = 0.0f32;
    for (expected, got) in reference.iter().zip(actual.iter()) {
        let error = (got - expected).abs();
        absolute = absolute.max(error);
        if expected.abs() > largest * 1.0e-3 {
            relative = relative.max(error / expected.abs());
        }
    }
    (relative, absolute)
}

/// A quantized weight with the shape the probe measures at.
fn weight(out_features: usize, in_features: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let words = out_features * (in_features / 8);
    let groups = out_features * (in_features / 64);
    let mut packed = Vec::with_capacity(words);
    for index in 0..words {
        let mut word = 0u32;
        for nibble in 0..8u32 {
            let value = ((index as u64 * 7 + nibble as u64 * 13) % 16) as u32;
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

/// The bfloat16 the device reads for a float.
fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// The float the device reads from a bfloat16.
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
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

/// The bytes of a `u32` slice.
fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a `u16` slice.
fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The bytes of a `f32` slice.
fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// What the caller asked for.
struct Arguments {
    warmup_iterations: usize,
    measured_iterations: usize,
    repeats: usize,
    out: Option<PathBuf>,
}

impl Arguments {
    /// Read the arguments, or name the one that is missing.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut warmup_iterations = DEFAULT_WARMUP_ITERATIONS;
        let mut measured_iterations = DEFAULT_MEASURED_ITERATIONS;
        let mut repeats = DEFAULT_REPEATS;
        let mut out = None;

        let mut arguments = arguments.peekable();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--warmup" => {
                    warmup_iterations = number(&argument, arguments.next())?;
                }
                "--iterations" => {
                    measured_iterations = number(&argument, arguments.next())?;
                }
                "--repeats" => {
                    repeats = number(&argument, arguments.next())?;
                }
                "--out" => {
                    out = Some(PathBuf::from(text(&argument, arguments.next())?));
                }
                "--help" | "-h" => return Err(usage()),
                other => return Err(format!("unknown argument '{other}'\n{}", usage())),
            }
        }

        Ok(Self {
            warmup_iterations,
            measured_iterations,
            repeats,
            out,
        })
    }
}

/// Read a number argument.
fn number<T>(name: &str, value: Option<String>) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let value = value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))?;
    value
        .parse::<T>()
        .map_err(|error| format!("{name} needs a number, got '{value}': {error}"))
}

/// Read a text argument.
fn text(name: &str, value: Option<String>) -> Result<String, String> {
    let value = value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))?;
    Ok(value)
}

/// What the program accepts.
fn usage() -> String {
    [
        "usage: decode-matmul-probe [options]",
        "  --warmup <n>       warmup iterations (default 3)",
        "  --iterations <n>   measured iterations (default 10)",
        "  --repeats <n>      dispatches per command buffer (default 4)",
        "  --out <dir>        write the payload into this directory",
    ]
    .join("\n")
}
