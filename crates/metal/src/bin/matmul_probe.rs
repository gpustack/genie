//! The affine 4-bit matmul probe.
//!
//! The program measures the three matmul kernels over a range of block sizes
//! and prints the measurement as JSON on standard output, so two machines can
//! be compared without a bespoke parser. With `--out` it writes the same
//! payload into a file, which is the record a measurement round keeps.
//!
//! # What the three kernels are
//!
//! - `q4_matmul` — one lane per (output row, token). The weight is read once
//!   per token, and the warp's loads reach thirty-two different cache lines.
//! - `q4_matmul_block` — one lane per (output row, block row), with the weight
//!   staged in threadgroup memory by a coalesced read. The weight is read once
//!   for the block, and a warp's load reaches one cache line.
//! - `q4_matmul_tiled` — one lane per output row, the weight staged in
//!   threadgroup memory by a coalesced read. The weight is read once for the
//!   block, and a warp's load reaches one cache line.
//!
//! # What the numbers mean
//!
//! The three kernels compute the same product, so the times are comparable
//! directly. The reported time is the median of the measured iterations' GPU
//! durations, so the launch overhead and the host's scheduling do not enter
//! it. The **per-row** figure divides the time by the block's row count,
//! which is the figure the prefill is made of: a prefill of a thousand tokens
//! pays the per-row cost a thousand times.
//!
//! The crossing point is the row count at which the faster kernel changes
//! over. The program prints the times and the crossings; the table that goes
//! in the report is read off them.

use std::path::PathBuf;
use std::process::ExitCode;

use metal::nn::{self, Device, Encoder};
use serde::Serialize;

/// The file the payload is written to when `--out` names a directory.
const PAYLOAD_NAME: &str = "matmul-probe.json";

/// The output rows the probe runs at unless the caller says otherwise.
///
/// The production model's key and value projections are 5120 wide; a thousand
/// is a quarter of that, which keeps the probe's own weight inside a budget
/// that leaves the device room to work.
const DEFAULT_OUT_FEATURES: usize = 1024;

/// The input width the probe runs at unless the caller says otherwise.
const DEFAULT_IN_FEATURES: usize = 5120;

/// The block sizes the probe runs at unless the caller says otherwise.
///
/// The list crosses the one-row kernel's row count, the block kernel's
/// ceiling, and the tiled kernel's chunk count, because the crossing points
/// live at those boundaries.
const DEFAULT_ROWS: &str = "1,2,4,8,16,32,64,128,256,512";

/// How many warmup iterations run unless the caller says otherwise.
const DEFAULT_WARMUP_ITERATIONS: usize = 3;

/// How many measured iterations run unless the caller says otherwise.
const DEFAULT_MEASURED_ITERATIONS: usize = 10;

/// How many dispatches one command buffer carries.
///
/// The device's scheduling for a command buffer is not the kernel's cost, and
/// at these shapes it is the larger of the two. Repeating the dispatch inside
/// one buffer divides it out.
const DEFAULT_REPEATS: usize = 8;

/// The kernels the probe compares.
const KERNELS: &[&str] = &[
    "q4_matmul",
    "q4_matmul_block",
    "q4_matmul_tiled",
    nn::Q4_MMA_KERNEL,
];

/// One measured kernel at one block size.
#[derive(Debug, Serialize)]
struct Record {
    /// Which kernel ran.
    kernel: &'static str,
    /// How many rows the block carried.
    rows: usize,
    /// The median GPU duration, in seconds.
    seconds: f64,
    /// The median GPU duration divided by the row count, in seconds.
    seconds_per_row: f64,
    /// The output rows the weight had.
    out_features: usize,
    /// The input width one row was.
    in_features: usize,
}

/// The whole payload.
#[derive(Debug, Serialize)]
struct Payload {
    /// The device the measurement ran on.
    device: String,
    /// The measured records.
    records: Vec<Record>,
    /// The crossing points, read off the records.
    crossings: Vec<Crossing>,
}

/// Where the faster kernel changes over.
#[derive(Debug, Serialize)]
struct Crossing {
    /// The two kernels being compared.
    pair: String,
    /// The row count at which the second kernel becomes the faster one.
    crossing_rows: Option<usize>,
    /// The rows at which the comparison was made.
    measured_rows: Vec<usize>,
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
            eprintln!("matmul-probe: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the probe and render its payload.
fn run() -> Result<(String, bool), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let device = Device::open(KERNELS).map_err(|error| error.to_string())?;
    let name = device.name();

    let (packed, scales, biases) = weight(arguments.out_features, arguments.in_features);
    let packed_bytes = bytes_of_u32(&packed);
    let scale_bytes = bytes_of_u16(&scales);
    let bias_bytes = bytes_of_u16(&biases);

    let packed_buffer = device
        .buffer_from_bytes(&packed_bytes)
        .map_err(|error| error.to_string())?;
    let scale_buffer = device
        .buffer_from_bytes(&scale_bytes)
        .map_err(|error| error.to_string())?;
    let bias_buffer = device
        .buffer_from_bytes(&bias_bytes)
        .map_err(|error| error.to_string())?;

    let mut records = Vec::new();
    let mut failed = false;
    for rows in &arguments.rows {
        let x = values(rows * arguments.in_features, 23 + *rows as u64);
        let x_buffer = device
            .buffer_from_bytes(&bytes_of_f32(&x))
            .map_err(|error| error.to_string())?;
        let out = device
            .buffer(rows * arguments.out_features * 4)
            .map_err(|error| error.to_string())?;

        for kernel in &arguments.kernels {
            // The block kernel holds the block's rows in a register array, so
            // it cannot serve a block wider than its ceiling. The probe says
            // so rather than dispatching a shape the kernel refuses.
            if *kernel == nn::Q4_BLOCK_KERNEL && *rows > nn::Q4_BLOCK_MAX_ROWS {
                continue;
            }
            let seconds = match measure(
                &device,
                kernel,
                *rows,
                arguments.out_features,
                arguments.in_features,
                &x_buffer,
                &packed_buffer,
                &scale_buffer,
                &bias_buffer,
                &out,
                arguments.warmup_iterations,
                arguments.measured_iterations,
                arguments.repeats,
            ) {
                Ok(seconds) => seconds,
                Err(error) => {
                    eprintln!("matmul-probe: {kernel} at {rows} rows: {error}");
                    failed = true;
                    continue;
                }
            };
            records.push(Record {
                kernel,
                rows: *rows,
                seconds,
                seconds_per_row: seconds / *rows as f64,
                out_features: arguments.out_features,
                in_features: arguments.in_features,
            });
        }
    }

    let payload = Payload {
        device: name,
        crossings: crossings(&records, &arguments.rows),
        records,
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

/// Measure one kernel at one block size, and return the median GPU duration.
#[allow(clippy::too_many_arguments)]
fn measure(
    device: &Device,
    kernel: &str,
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
    repeats: usize,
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
                kernel,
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
    encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
    match kernel {
        nn::Q4_TILED_KERNEL => {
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
        }
        nn::Q4_BLOCK_KERNEL => {
            // The production encoder, so the measurement is the dispatch the
            // forward runs rather than a shape of the probe's own.
            let shape = nn::BlockMatmulShape::new(rows, out_features, in_features)
                .map_err(|error| error.to_string())?;
            nn::encode_q4_matmul_block(encoder, shape, x, packed, scales, biases, out)
                .map_err(|error| error.to_string())?;
        }
        nn::Q4_MMA_KERNEL => {
            // The production encoder, so the measurement is the dispatch the
            // forward runs rather than a shape of the probe's own.
            let shape = nn::MmaMatmulShape::new(rows, out_features, in_features)
                .map_err(|error| error.to_string())?;
            nn::encode_q4_matmul_mma(encoder, shape, x, packed, scales, biases, out)
                .map_err(|error| error.to_string())?;
        }
        _ => {
            encoder
                .dispatch("q4_matmul", out_features, rows, 1)
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// Read the crossing points off the records.
///
/// A crossing is the smallest measured row count at which the **second**
/// kernel of the pair becomes the faster one.
///
/// It is a transition, so the first kernel has to have been the faster one at
/// some smaller measured row count. A pair whose second kernel leads from the
/// first measured row count has not overtaken anything, and neither has a pair
/// whose second kernel never leads. Both of those report no crossing rather
/// than the first row count.
fn crossings(records: &[Record], rows: &[usize]) -> Vec<Crossing> {
    let pairs = [
        (nn::Q4_BLOCK_KERNEL, "q4_matmul"),
        (nn::Q4_TILED_KERNEL, "q4_matmul"),
        (nn::Q4_TILED_KERNEL, nn::Q4_BLOCK_KERNEL),
    ];
    let mut found = Vec::new();
    for (first, second) in pairs {
        let mut crossing = None;
        let mut first_was_ahead = false;
        for rows in rows {
            let Some(left) = records
                .iter()
                .find(|record| record.kernel == first && record.rows == *rows)
            else {
                continue;
            };
            let Some(right) = records
                .iter()
                .find(|record| record.kernel == second && record.rows == *rows)
            else {
                continue;
            };
            if left.seconds < right.seconds {
                // The first kernel leads here, so a later overtake is a
                // crossing and the row count before it is not.
                first_was_ahead = true;
            } else if right.seconds < left.seconds && first_was_ahead && crossing.is_none() {
                crossing = Some(*rows);
            }
        }
        found.push(Crossing {
            pair: format!("{first} against {second}"),
            crossing_rows: crossing,
            measured_rows: rows.to_vec(),
        });
    }
    found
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

/// The bytes of an `f32` slice.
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
    rows: Vec<usize>,
    kernels: Vec<&'static str>,
    warmup_iterations: usize,
    measured_iterations: usize,
    repeats: usize,
    out: Option<PathBuf>,
}

impl Arguments {
    /// Read the arguments, or name the one that is missing.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut out_features = DEFAULT_OUT_FEATURES;
        let mut in_features = DEFAULT_IN_FEATURES;
        let mut rows = None;
        let mut kernels = None;
        let mut warmup_iterations = DEFAULT_WARMUP_ITERATIONS;
        let mut measured_iterations = DEFAULT_MEASURED_ITERATIONS;
        let mut repeats = DEFAULT_REPEATS;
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
                    rows = Some(text(&argument, arguments.next())?);
                }
                "--kernels" => {
                    kernels = Some(text(&argument, arguments.next())?);
                }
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

        let rows = match rows {
            Some(list) => list
                .split(',')
                .map(|value| {
                    value.trim().parse::<usize>().map_err(|error| {
                        format!("--rows needs whole numbers, got '{value}': {error}")
                    })
                })
                .collect::<Result<Vec<usize>, String>>()?,
            None => DEFAULT_ROWS
                .split(',')
                .map(|value| value.parse::<usize>().expect("the default parses"))
                .collect(),
        };
        if rows.is_empty() {
            return Err(format!("--rows needs at least one row count\n{}", usage()));
        }
        if !in_features.is_multiple_of(64) {
            return Err(format!(
                "--in-features needs a whole number of groups of 64, got {in_features}\n{}",
                usage()
            ));
        }

        // The kernels to measure. The probe compares all four by default. A
        // sweep over one kernel's tile shape only needs that kernel, and the
        // other three cost more time than the one under test.
        let kernels = match kernels {
            Some(list) => {
                let names: Vec<&str> = list
                    .split(',')
                    .map(|value| value.trim())
                    .filter(|value| !value.is_empty())
                    .collect();
                for name in &names {
                    if !KERNELS.contains(name) {
                        return Err(format!(
                            "--kernels names '{name}', which is not one of the probe's kernels\n{}",
                            usage()
                        ));
                    }
                }
                if names.is_empty() {
                    return Err(format!("--kernels needs at least one kernel\n{}", usage()));
                }
                KERNELS
                    .iter()
                    .copied()
                    .filter(|name| names.contains(name))
                    .collect()
            }
            None => KERNELS.to_vec(),
        };

        Ok(Self {
            out_features,
            in_features,
            rows,
            kernels,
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
    value.ok_or_else(|| format!("{name} needs a value\n{}", usage()))
}

/// What the program accepts.
fn usage() -> String {
    [
        "usage: matmul-probe [options]",
        "  --out-features <n>   the weight's output rows (default 1024)",
        "  --in-features <n>    the weight's input width (default 5120)",
        "  --rows <a,b,c>       the block sizes to measure (default 1,2,4,8,16,32,64,128,256,512)",
        "  --kernels <a,b,c>    the kernels to measure (default: all four)",
        "  --warmup <n>         warmup iterations (default 3)",
        "  --iterations <n>     measured iterations (default 10)",
        "  --repeats <n>        dispatches per command buffer (default 8)",
        "  --out <dir>          write the payload into this directory",
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::{crossings, Record};

    /// One record for a kernel at a row count.
    fn record(kernel: &'static str, rows: usize, seconds: f64) -> Record {
        Record {
            kernel,
            rows,
            seconds,
            seconds_per_row: seconds / rows as f64,
            out_features: 5120,
            in_features: 5120,
        }
    }

    /// The crossing of one pair, or a failure naming the pair.
    fn crossing_of(records: &[Record], rows: &[usize], pair: &str) -> Option<usize> {
        crossings(records, rows)
            .into_iter()
            .find(|crossing| crossing.pair == pair)
            .unwrap_or_else(|| panic!("the pair '{pair}' is not measured"))
            .crossing_rows
    }

    /// The crossing is the row count at which the **second** kernel overtakes
    /// the first.
    ///
    /// The tiled kernel leads at one and two rows and the block kernel takes
    /// over at four, so the crossing is four. A reading of one would be the
    /// first kernel leading, which is the opposite of what the field means.
    #[test]
    fn the_crossing_is_where_the_second_kernel_overtakes() {
        let records = vec![
            record("q4_matmul_tiled", 1, 2.0),
            record("q4_matmul_block", 1, 3.0),
            record("q4_matmul_tiled", 2, 2.0),
            record("q4_matmul_block", 2, 3.0),
            record("q4_matmul_tiled", 4, 3.0),
            record("q4_matmul_block", 4, 2.0),
        ];
        assert_eq!(
            crossing_of(
                &records,
                &[1, 2, 4],
                "q4_matmul_tiled against q4_matmul_block"
            ),
            Some(4),
            "the block kernel overtakes the tiled one at four rows"
        );
    }

    /// A second kernel that leads from the first measured row count has not
    /// overtaken anything, so the pair reports no crossing.
    #[test]
    fn a_second_kernel_that_leads_from_the_start_reports_no_crossing() {
        let records = vec![
            record("q4_matmul_block", 1, 3.0),
            record("q4_matmul", 1, 2.0),
            record("q4_matmul_block", 2, 3.0),
            record("q4_matmul", 2, 2.0),
        ];
        assert_eq!(
            crossing_of(&records, &[1, 2], "q4_matmul_block against q4_matmul"),
            None,
            "the one-row kernel led from the first measured row count, so nothing was overtaken"
        );
    }

    /// A second kernel that never leads reports no crossing either.
    #[test]
    fn a_pair_that_never_overtakes_reports_no_crossing() {
        let records = vec![
            record("q4_matmul_tiled", 1, 2.0),
            record("q4_matmul_block", 1, 3.0),
            record("q4_matmul_tiled", 2, 2.0),
            record("q4_matmul_block", 2, 3.0),
        ];
        assert_eq!(
            crossing_of(&records, &[1, 2], "q4_matmul_tiled against q4_matmul_block"),
            None,
            "the block kernel never led, so the pair never crossed"
        );
    }
}
