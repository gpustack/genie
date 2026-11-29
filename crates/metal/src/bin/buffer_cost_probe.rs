//! The command-buffer cost probe.
//!
//! The program measures what one command buffer costs the device, and prints
//! the measurement as JSON on standard output, so two machines can be
//! compared without a bespoke parser. With `--out` it writes the same payload
//! into a file, which is the record a measurement round keeps.
//!
//! # What the number is
//!
//! A command buffer is not free. The device schedules every one of them, and
//! at the shapes this engine runs the scheduling costs more than the kernel
//! it carries. The probe separates the two by measuring the same dispatch
//! repeated inside one buffer at several repeat counts.
//!
//! The duration of a buffer that carries `R` dispatches is
//!
//! ```text
//! duration(R) = overhead + R * marginal
//! ```
//!
//! where `overhead` is what the buffer itself costs and `marginal` is what
//! one more dispatch costs. The probe measures the durations and reports both
//! terms: `marginal` is the slope, and `overhead` is the cost of an empty
//! buffer.
//!
//! The slope is the kernel's own cost. The empty buffer's cost is what the
//! attribution table multiplies by the number of buffers a forward opens.
//!
//! # Why the empty buffer is measured and not fitted
//!
//! The intercept of the line through the measured durations would come from
//! the single-dispatch point, and that point carries the kernel's cold-weight
//! penalty: the first dispatch in a buffer reads the weight from memory,
//! and the later ones read it from cache. The penalty moves by hundreds of
//! microseconds from run to run, so the fitted intercept moves with it —
//! between 2.6 us and 126 us on the same device, on the same kernel, in the
//! same session. The attribution table multiplies that number by the number of
//! buffers a forward opens, so the noise became 70 ms per token of a red
//! table.
//!
//! The empty buffer measures the cost of the buffer itself, with no dispatch
//! in it and no cold weight to read. That is the number the table needs, and
//! it does not move.
//! # Why the slope is measured and not assumed
//!
//! The affine 4-bit matmul is the shape this engine runs most, and it is
//! what the probe measures. Its marginal cost is not the number the
//! attribution table needs — the table needs the buffer — but the two are
//! measured together, so a buffer cost that does not match the device it was
//! measured on is visible: the ratio of the two is in the payload.

use std::path::PathBuf;
use std::process::ExitCode;

use metal::nn::{self, Device};
use serde::Serialize;

/// The file the payload is written to when `--out` names a directory.
const PAYLOAD_NAME: &str = "buffer-cost-probe.json";

/// The output rows the probe runs at unless the caller says otherwise.
///
/// One row, because the measurement is about the buffer and not about the
/// shape: a buffer's cost does not grow with the work it carries.
const DEFAULT_ROWS: usize = 1;

/// The input width the probe runs at unless the caller says otherwise.
///
/// The production model's key and value projections are 5120 wide.
const DEFAULT_IN_FEATURES: usize = 5120;

/// The output rows the probe runs at unless the caller says otherwise.
const DEFAULT_OUT_FEATURES: usize = 5120;

/// The repeat counts the probe measures at unless the caller says otherwise.
///
/// The list starts at zero, because the empty buffer is what measures the
/// cost of a buffer, and ends high enough that the marginal cost dominates
/// the intercept.
const DEFAULT_REPEATS: &str = "0,1,2,4,8,16";

/// How many warmup iterations run unless the caller says otherwise.
const DEFAULT_WARMUP_ITERATIONS: usize = 3;

/// How many measured iterations run unless the caller says otherwise.
const DEFAULT_MEASURED_ITERATIONS: usize = 10;

/// One measured repeat count.
#[derive(Debug, Serialize)]
struct Record {
    /// How many dispatches the buffer carried.
    repeats: usize,
    /// The median GPU duration of the buffer, in seconds.
    seconds: f64,
    /// The duration divided by the repeat count, in seconds.
    ///
    /// The empty buffer has no repeat to divide by, so it has no such
    /// duration.
    seconds_per_repeat: Option<f64>,
}

/// The whole payload.
#[derive(Debug, Serialize)]
struct Payload {
    /// The device the measurement ran on.
    device: String,
    /// The kernel the probe measured.
    kernel: &'static str,
    /// The rows the probe measured at.
    rows: usize,
    /// The output rows of the weight.
    out_features: usize,
    /// The input width of the weight.
    in_features: usize,
    /// The measured records.
    records: Vec<Record>,
    /// The cost of one dispatch, in seconds.
    ///
    /// The slope of the measured durations against the repeat count.
    marginal_seconds: f64,
    /// The cost of one command buffer, in seconds.
    ///
    /// The measured duration of the empty buffer: what the buffer costs over
    /// and above the dispatches it carries.
    overhead_seconds: f64,
    /// The overhead as a multiple of one dispatch.
    overhead_over_marginal: f64,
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
            eprintln!("buffer-cost-probe: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the probe and render its payload.
fn run() -> Result<(String, bool), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let device = Device::open(&[nn::Q4_TILED_KERNEL]).map_err(|error| error.to_string())?;
    let name = device.name();

    let (packed, scales, biases) = weight(arguments.out_features, arguments.in_features);
    let packed_buffer = device
        .buffer_from_bytes(&bytes_of_u32(&packed))
        .map_err(|error| error.to_string())?;
    let scale_buffer = device
        .buffer_from_bytes(&bytes_of_u16(&scales))
        .map_err(|error| error.to_string())?;
    let bias_buffer = device
        .buffer_from_bytes(&bytes_of_u16(&biases))
        .map_err(|error| error.to_string())?;
    let x_buffer = device
        .buffer_from_bytes(&bytes_of_f32(&values(
            arguments.rows * arguments.in_features,
            23,
        )))
        .map_err(|error| error.to_string())?;
    let out = device
        .buffer(arguments.rows * arguments.out_features * 4)
        .map_err(|error| error.to_string())?;

    let mut records = Vec::new();
    let mut failed = false;
    for repeats in &arguments.repeats {
        let seconds = match measure(
            &device,
            *repeats,
            arguments.rows,
            arguments.out_features,
            arguments.in_features,
            &x_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
            &out,
            arguments.warmup_iterations,
            arguments.measured_iterations,
        ) {
            Ok(seconds) => seconds,
            Err(error) => {
                eprintln!("buffer-cost-probe: {repeats} repeats: {error}");
                failed = true;
                continue;
            }
        };
        records.push(Record {
            repeats: *repeats,
            seconds,
            seconds_per_repeat: if *repeats == 0 {
                None
            } else {
                Some(seconds / *repeats as f64)
            },
        });
    }

    let (marginal_seconds, overhead_seconds) = match terms(&records) {
        Some(terms) => terms,
        None => {
            eprintln!(
                "buffer-cost-probe: the measured durations do not give a marginal cost and a \
                 buffer cost: the repeat counts need one empty buffer and two points that carry \
                 a dispatch"
            );
            failed = true;
            (0.0, 0.0)
        }
    };
    let overhead_over_marginal = if marginal_seconds > 0.0 {
        overhead_seconds / marginal_seconds
    } else {
        0.0
    };

    let payload = Payload {
        device: name,
        kernel: nn::Q4_TILED_KERNEL,
        rows: arguments.rows,
        out_features: arguments.out_features,
        in_features: arguments.in_features,
        records,
        marginal_seconds,
        overhead_seconds,
        overhead_over_marginal,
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

/// The marginal cost and the overhead, read off the measured durations.
///
/// The marginal cost is the slope of a straight line through the measured
/// durations, and the overhead is the measured duration of the empty buffer.
///
/// The line is fitted through **every** point that carries a dispatch, rather
/// than through the two ends, because the ends carry the most noise. The
/// empty buffer is left out of the fit: it carries no dispatch, so it has no
/// place on the line, and it is the measurement of the overhead.
fn terms(records: &[Record]) -> Option<(f64, f64)> {
    let empty = records.iter().find(|record| record.repeats == 0)?;
    let carrying: Vec<&Record> = records.iter().filter(|record| record.repeats > 0).collect();
    if carrying.len() < 2 {
        return None;
    }
    let count = carrying.len() as f64;
    let sum_x: f64 = carrying.iter().map(|record| record.repeats as f64).sum();
    let sum_y: f64 = carrying.iter().map(|record| record.seconds).sum();
    let sum_xy: f64 = carrying
        .iter()
        .map(|record| record.repeats as f64 * record.seconds)
        .sum();
    let sum_xx: f64 = carrying
        .iter()
        .map(|record| (record.repeats as f64) * (record.repeats as f64))
        .sum();
    let denominator = count * sum_xx - sum_x * sum_x;
    if denominator.abs() < f64::EPSILON {
        return None;
    }
    let marginal = (count * sum_xy - sum_x * sum_y) / denominator;
    Some((marginal, empty.seconds))
}

/// Measure one buffer that carries `repeats` dispatches, and return the median
/// GPU duration.
#[allow(clippy::too_many_arguments)]
fn measure(
    device: &Device,
    repeats: usize,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &metal::nn::Buffer,
    packed: &metal::nn::Buffer,
    scales: &metal::nn::Buffer,
    biases: &metal::nn::Buffer,
    out: &metal::nn::Buffer,
    warmup: usize,
    iterations: usize,
) -> Result<f64, String> {
    let mut samples = Vec::with_capacity(iterations);
    for iteration in 0..(warmup + iterations) {
        // The repeats go into one command buffer, so the buffer's own cost is
        // paid once rather than once per dispatch. A single dispatch's duration
        // carries the device's scheduling, which is not the kernel's cost and
        // which at these shapes is larger than the kernel's.
        let encoder = device.encode().map_err(|error| error.to_string())?;
        for _ in 0..repeats {
            dispatch(
                &encoder,
                rows,
                out_features,
                in_features,
                x,
                packed,
                scales,
                biases,
                out,
            )?;
        }
        let timing = encoder.finish_timed().map_err(|error| error.to_string())?;
        if iteration >= warmup {
            let seconds = timing.gpu_end_seconds - timing.gpu_start_seconds;
            // The empty buffer may measure as no time at all, and that is the
            // answer: the buffer costs less than the device's clock resolves.
            // A buffer that carries a dispatch cannot measure as no time.
            if seconds > 0.0 || repeats == 0 {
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

/// Bind and dispatch the tiled affine 4-bit matmul once.
#[allow(clippy::too_many_arguments)]
fn dispatch(
    encoder: &metal::nn::Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x: &metal::nn::Buffer,
    packed: &metal::nn::Buffer,
    scales: &metal::nn::Buffer,
    biases: &metal::nn::Buffer,
    out: &metal::nn::Buffer,
) -> Result<(), String> {
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    let shape = nn::TiledMatmulShape::new(rows, out_features, in_features)
        .map_err(|error| error.to_string())?;
    encoder.set_u32x4(5, shape.config());
    encoder
        .dispatch_threadgroups(
            nn::Q4_TILED_KERNEL,
            shape.dispatch_groups(),
            1,
            nn::Q4_TILED_LANES,
        )
        .map_err(|error| error.to_string())?;
    Ok(())
}

/// A quantized weight with the shape the probe measures at.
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

/// The bfloat16 the device reads for a float.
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
    out_features: usize,
    in_features: usize,
    rows: usize,
    repeats: Vec<usize>,
    warmup_iterations: usize,
    measured_iterations: usize,
    out: Option<PathBuf>,
}

impl Arguments {
    /// Read the arguments, or name the one that is missing.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut out_features = DEFAULT_OUT_FEATURES;
        let mut in_features = DEFAULT_IN_FEATURES;
        let mut rows = DEFAULT_ROWS;
        let mut repeats = None;
        let mut warmup_iterations = DEFAULT_WARMUP_ITERATIONS;
        let mut measured_iterations = DEFAULT_MEASURED_ITERATIONS;
        let mut out = None;

        let mut arguments = arguments.peekable();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--out-features" => {
                    out_features = number(&argument, arguments.next())?;
                }
                "--in-features" => {
                    in_features = number(&argument, arguments.next())?;
                }
                "--rows" => {
                    rows = number(&argument, arguments.next())?;
                }
                "--repeats" => {
                    repeats = Some(list(&argument, arguments.next())?);
                }
                "--warmup" => {
                    warmup_iterations = number(&argument, arguments.next())?;
                }
                "--iterations" => {
                    measured_iterations = number(&argument, arguments.next())?;
                }
                "--out" => {
                    out = Some(PathBuf::from(text(&argument, arguments.next())?));
                }
                "--help" | "-h" => return Err(usage()),
                other => return Err(format!("unknown argument '{other}'\n{}", usage())),
            }
        }

        Ok(Self {
            out_features,
            in_features,
            rows,
            repeats: repeats.unwrap_or_else(|| {
                DEFAULT_REPEATS
                    .split(',')
                    .filter_map(|value| value.trim().parse().ok())
                    .collect()
            }),
            warmup_iterations,
            measured_iterations,
            out,
        })
    }
}

/// A number argument.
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

/// A comma-separated list of numbers.
fn list(name: &str, value: Option<String>) -> Result<Vec<usize>, String> {
    let value = text(name, value)?;
    let mut numbers = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        numbers.push(
            part.parse::<usize>()
                .map_err(|error| format!("{name} needs a number, got '{part}': {error}"))?,
        );
    }
    if numbers.is_empty() {
        return Err(format!("{name} needs at least one number\n{}", usage()));
    }
    Ok(numbers)
}

/// A text argument.
fn text(name: &str, value: Option<String>) -> Result<String, String> {
    value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))
}

/// What the program accepts.
fn usage() -> String {
    [
        "usage: buffer-cost-probe [options]",
        "  --out-features <n>      the weight's output rows (default 5120)",
        "  --in-features <n>       the weight's input width (default 5120)",
        "  --rows <n>              the rows the dispatch carries (default 1)",
        "  --repeats <a,b,c>       the repeat counts to measure (default 0,1,2,4,8,16)",
        "  --warmup <n>            warmup iterations (default 3)",
        "  --iterations <n>        measured iterations (default 10)",
        "  --out <dir>             write the payload into this directory",
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::{terms, Record};

    /// A record for the tests.
    fn record(repeats: usize, seconds: f64) -> Record {
        Record {
            repeats,
            seconds,
            seconds_per_repeat: if repeats == 0 {
                None
            } else {
                Some(seconds / repeats as f64)
            },
        }
    }

    #[test]
    fn the_buffer_cost_is_the_empty_buffers_own_measurement() {
        // The single-dispatch point sits far above the line, because the first
        // dispatch in a buffer reads the weight from memory and the later ones
        // read it from cache. A line fitted through that point carries the
        // penalty in its intercept, and the intercept moves by hundreds of
        // microseconds from run to run. The empty buffer measures the buffer
        // itself, with no dispatch in it and no cold weight to read.
        let records = vec![
            record(0, 0.000_001),
            record(1, 0.001_800),
            record(2, 0.002_900),
            record(4, 0.005_800),
            record(8, 0.011_600),
            record(16, 0.023_200),
        ];
        let (marginal, overhead) = terms(&records).expect("the series gives both terms");
        assert_eq!(
            overhead, 0.000_001,
            "the buffer's cost is the empty buffer's own measurement"
        );
        assert!(
            (marginal - 0.001_438).abs() < 1e-5,
            "the marginal was {marginal}, and it is the slope of the line"
        );
    }

    #[test]
    fn a_series_without_an_empty_buffer_gives_no_terms() {
        let records = vec![record(1, 0.001_800), record(2, 0.002_900)];
        assert!(
            terms(&records).is_none(),
            "a series with no empty buffer cannot measure the buffer's cost"
        );
    }
}
