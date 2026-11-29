//! The GPU bandwidth probe.
//!
//! The program measures how fast the device copies memory and prints the
//! measurement as JSON on standard output, so two machines can be compared
//! without a bespoke parser. With `--out` it writes the same payload into a
//! file, which is the record a measurement round keeps.
//!
//! The device's theoretical peak is not something the device reports, and two
//! configurations of one chip family can have different published peaks, so
//! the caller supplies the peak and the published device specification it came
//! from. The payload records both, and the ratio is measured against that
//! figure.

use std::path::PathBuf;
use std::process::ExitCode;

use metal::bench::probe::{self, ProbeConfig};

/// The file the payload is written to when `--out` names a directory.
const PAYLOAD_NAME: &str = "bandwidth-probe.json";

/// The bytes one copy moves unless the caller says otherwise.
const DEFAULT_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// How many warmup iterations run unless the caller says otherwise.
const DEFAULT_WARMUP_ITERATIONS: usize = 10;

/// How many measured iterations run unless the caller says otherwise.
const DEFAULT_MEASURED_ITERATIONS: usize = 100;

/// How many buffer pairs the probe rotates across.
const PAIR_COUNT: usize = 4;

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
            eprintln!("bandwidth-probe: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Run the probe and render its payload.
///
/// The second value of the pair says whether the run failed. A failed run
/// still prints its record, so the samples that were valid and the failure
/// that stopped the run travel together.
fn run() -> Result<(String, bool), String> {
    let arguments = Arguments::parse(std::env::args().skip(1))?;
    let config = ProbeConfig {
        buffer_bytes: arguments.buffer_bytes,
        pair_count: PAIR_COUNT,
        warmup_iterations: arguments.warmup_iterations,
        measured_iterations: arguments.measured_iterations,
        peak_bytes_per_second: arguments.peak_bytes_per_second,
        peak_source: arguments.peak_source,
        corrupt_iteration: None,
    };

    let record = probe::run(&config).map_err(|error| error.to_string())?;
    let failed = record.failure.is_some();
    let payload = serde_json::to_string_pretty(&record)
        .map_err(|error| format!("cannot render the payload: {error}"))?;

    if let Some(directory) = arguments.out {
        std::fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
        let path = directory.join(PAYLOAD_NAME);
        std::fs::write(&path, format!("{payload}\n"))
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    Ok((payload, failed))
}

/// What the caller asked for.
struct Arguments {
    buffer_bytes: usize,
    warmup_iterations: usize,
    measured_iterations: usize,
    peak_bytes_per_second: u64,
    peak_source: String,
    out: Option<PathBuf>,
}

impl Arguments {
    /// Read the arguments, or name the one that is missing.
    fn parse(arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut buffer_bytes = DEFAULT_BUFFER_BYTES;
        let mut warmup_iterations = DEFAULT_WARMUP_ITERATIONS;
        let mut measured_iterations = DEFAULT_MEASURED_ITERATIONS;
        let mut peak_bytes_per_second = None;
        let mut peak_source = None;
        let mut out = None;

        let mut arguments = arguments.peekable();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--buffer-bytes" => {
                    buffer_bytes = number(&argument, arguments.next())?;
                }
                "--warmup" => {
                    warmup_iterations = number(&argument, arguments.next())?;
                }
                "--iterations" => {
                    measured_iterations = number(&argument, arguments.next())?;
                }
                "--peak-bytes-per-second" => {
                    peak_bytes_per_second = Some(number(&argument, arguments.next())?);
                }
                "--peak-source" => {
                    peak_source = Some(text(&argument, arguments.next())?);
                }
                "--out" => {
                    let directory = text(&argument, arguments.next())?;
                    out = Some(PathBuf::from(directory));
                }
                "--help" | "-h" => return Err(usage()),
                other => return Err(format!("unknown argument '{other}'\n{}", usage())),
            }
        }

        let peak_bytes_per_second = peak_bytes_per_second.ok_or_else(|| {
            format!(
                "the device's published theoretical peak is required\n{}",
                usage()
            )
        })?;
        let peak_source = peak_source.ok_or_else(|| {
            format!(
                "the published device specification the peak came from is required\n{}",
                usage()
            )
        })?;

        Ok(Self {
            buffer_bytes,
            warmup_iterations,
            measured_iterations,
            peak_bytes_per_second,
            peak_source,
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
        "usage: bandwidth-probe --peak-bytes-per-second <n> --peak-source <text> [options]",
        "  --peak-bytes-per-second <n>   the device's published theoretical peak, in bytes per second",
        "  --peak-source <text>          the published device specification that peak came from",
        "  --buffer-bytes <n>            the bytes one copy moves (default 67108864)",
        "  --warmup <n>                  warmup iterations (default 10)",
        "  --iterations <n>              measured iterations (default 100)",
        "  --out <dir>                   write the payload into this directory",
    ]
    .join("\n")
}
