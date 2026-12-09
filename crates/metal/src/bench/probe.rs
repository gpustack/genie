//! The GPU bandwidth probe.
//!
//! The probe measures how fast the device copies memory. It fills a buffer on
//! the GPU, copies that buffer into another one, reads the copy back on the
//! host, and checks the bytes against the pattern the host expects. Every
//! iteration is checked: a copy that produced the wrong bytes, or a timing
//! the device did not report, stops the run and is reported by name.
//!
//! # What the probe measures
//!
//! One copy moves `requested_bytes` bytes. The device reads that many bytes
//! and writes that many bytes, so the copy moves twice the requested traffic
//! through memory. The payload records the requested bytes and names the
//! accounting, so no reader mistakes the figure for DRAM traffic.
//!
//! # Where the numbers come from
//!
//! The device does not report its theoretical peak, and two configurations of
//! one chip family can have different published peaks. The caller supplies the
//! peak and the published device specification it came from, and the payload
//! records both.
//!
//! # One record, either way
//!
//! A run that stops early still reports what it measured. The record holds the
//! statistics of the samples that were valid and the failure that stopped the
//! run, so the two are never confused for one another.

use std::cmp::Ordering;

use std::mem::size_of;

use serde::Serialize;

use crate::nn::{Buffer, Device, Encoder, GpuError};

/// The kernel that writes the fill pattern.
pub const FILL_KERNEL: &str = "write_pattern";

/// Independent Read-Only `uint4` streaming bandwidth probe kernel (`64 KiB` / TG).
pub const STREAM_RO_UINT4_KERNEL: &str = "stream_ro_uint4";

/// Exact byte tile read by one `stream_ro_uint4` threadgroup (`256` threads x `16` `uint4`s).
pub const STREAM_RO_UINT4_TILE_BYTES: usize = 256 * 16 * 16;

/// Encode one Read-Only `uint4` streaming bandwidth sweep over `src` (non-empty multiple of
/// `64 KiB`, 16-byte aligned), writing one `u32` checksum per `64 KiB` tile into `sink`.
pub fn encode_stream_ro_uint4(
    encoder: &Encoder<'_>,
    src: &Buffer,
    sink: &Buffer,
) -> Result<(), GpuError> {
    if !src.byte_offset().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "stream_ro_uint4 src needs a 16-byte aligned offset".to_owned(),
        ));
    }
    if !sink.byte_offset().is_multiple_of(size_of::<u32>()) {
        return Err(GpuError::Encode(
            "stream_ro_uint4 sink needs a 4-byte aligned offset".to_owned(),
        ));
    }
    let src_bytes = src.len();
    if src_bytes == 0 || !src_bytes.is_multiple_of(STREAM_RO_UINT4_TILE_BYTES) {
        return Err(GpuError::Encode(format!(
            "stream_ro_uint4 src length ({src_bytes}) must be a non-zero multiple of {STREAM_RO_UINT4_TILE_BYTES}"
        )));
    }
    let num_tgs = src_bytes / STREAM_RO_UINT4_TILE_BYTES;
    let sink_needed = num_tgs
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| GpuError::Encode("stream_ro_uint4 sink byte overflow".to_owned()))?;
    if sink.len() < sink_needed {
        return Err(GpuError::Encode(format!(
            "stream_ro_uint4 sink buffer ({}) smaller than required ({sink_needed})",
            sink.len()
        )));
    }
    encoder.bind(0, src);
    encoder.bind(1, sink);
    encoder.dispatch_threadgroups(STREAM_RO_UINT4_KERNEL, num_tgs, 1, 256)
}

/// The fewest warmup iterations a run may use.
pub const MIN_WARMUP_ITERATIONS: usize = 10;

/// The fewest measured iterations a run may use.
pub const MIN_MEASURED_ITERATIONS: usize = 100;

/// The queue path the probe encodes its copies on.
pub const QUEUE_PATH: &str = "metal3-command-queue";

/// Where the timing comes from.
pub const TIMING_SOURCE: &str = "metal3-command-buffer-gpu-start-end";

/// The multiplier the fill kernel and the host both use.
///
/// The kernel source names this value, and the host computes the pattern
/// from it independently. The multiplier is odd, so no two distinct
/// iteration values produce the same value at the same position.
const PATTERN_MULTIPLIER: u32 = 0x9E37_79B9;

/// How one probe run is set up.
#[derive(Debug, Clone)]
pub struct ProbeConfig {
    /// The bytes one copy moves.
    pub buffer_bytes: usize,
    /// How many buffer pairs the probe rotates across.
    ///
    /// The probe copies into a different pair on every iteration, so the pair
    /// in use is not the pair that was touched most recently.
    pub pair_count: usize,
    /// How many warmup iterations run before the measured ones.
    pub warmup_iterations: usize,
    /// How many measured iterations run.
    pub measured_iterations: usize,
    /// The device's published theoretical peak, in bytes per second.
    pub peak_bytes_per_second: u64,
    /// The published device specification that peak came from.
    pub peak_source: String,
    /// The iteration whose fill is skipped.
    ///
    /// A skipped fill leaves the source buffer as the previous iteration left
    /// it, so the copy returns stale bytes and the check has to catch them.
    /// The field exists for the negative control, which has to run the real
    /// probe; a measurement run leaves it unset.
    pub corrupt_iteration: Option<usize>,
}

/// What the valid samples say.
#[derive(Debug, Clone, Serialize)]
pub struct SampleStatistics {
    /// How many samples were valid.
    pub valid_samples: usize,
    /// The median GPU duration of a copy, in seconds.
    pub gpu_seconds_median: f64,
    /// The shortest measured GPU duration, in seconds.
    pub gpu_seconds_min: f64,
    /// The mean measured GPU duration, in seconds.
    pub gpu_seconds_mean: f64,
    /// The longest measured GPU duration, in seconds.
    pub gpu_seconds_max: f64,
    /// The median host wall-clock time around commit and completion, in seconds.
    pub host_seconds_median: f64,
}

/// What stopped the run.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Failure {
    /// The device produced bytes the host did not expect.
    Validation {
        /// The iteration that failed.
        iteration: usize,
        /// The first word that differs.
        word: usize,
        /// The word the host expected.
        expected: u32,
        /// The word the device produced.
        found: u32,
    },
    /// The device reported a timing that cannot be read.
    Timing {
        /// The iteration that failed.
        iteration: usize,
        /// The GPU start time the device reported, in seconds.
        gpu_start_seconds: f64,
        /// The GPU end time the device reported, in seconds.
        gpu_end_seconds: f64,
    },
    /// The device reported an error.
    Gpu {
        /// The iteration that failed.
        iteration: usize,
        /// What the device reported.
        reason: String,
    },
}

impl std::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Validation {
                iteration,
                word,
                expected,
                found,
            } => write!(
                formatter,
                "iteration {iteration} produced {found} at word {word}, the host expected {expected}"
            ),
            Self::Timing {
                iteration,
                gpu_start_seconds,
                gpu_end_seconds,
            } => write!(
                formatter,
                "iteration {iteration} reported a GPU start of {gpu_start_seconds} and an end of {gpu_end_seconds}; the end must follow the start"
            ),
            Self::Gpu { iteration, reason } => {
                write!(formatter, "iteration {iteration} reported a device error: {reason}")
            }
        }
    }
}

/// The record the probe emits, whether the run finished or stopped early.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeRecord {
    /// The device the probe ran on.
    pub device: String,
    /// The queue path the probe encoded its copies on.
    pub queue_path: String,
    /// Where the timing came from.
    pub timing_source: String,
    /// The bytes one copy moves.
    pub requested_bytes: u64,
    /// How the bytes are counted.
    pub byte_accounting: String,
    /// The peak the ratio is measured against.
    pub theoretical_peak_bytes_per_second: u64,
    /// The published device specification that peak came from.
    pub theoretical_peak_source: String,
    /// The statistics of the samples that were valid.
    pub statistics: SampleStatistics,
    /// The effective bandwidth, in bytes per second.
    ///
    /// There is no figure when no sample was valid.
    pub effective_bandwidth_bytes_per_second: Option<f64>,
    /// The effective bandwidth as a fraction of the peak.
    pub peak_ratio: Option<f64>,
    /// How many warmup iterations ran.
    pub warmup_iterations: usize,
    /// How many measured iterations ran.
    pub measured_iterations: usize,
    /// How many iterations the device failed.
    pub validation_failures: usize,
    /// What stopped the run, when something did.
    pub failure: Option<Failure>,
}

/// Why the probe could not run at all.
#[derive(Debug)]
pub enum ProbeError {
    /// The device refused an operation.
    Gpu(GpuError),
    /// The probe cannot run with this configuration.
    ///
    /// A refusal names what cannot run and why. It is not a measurement, and
    /// it is not a failure of the device.
    Refusal(String),
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(formatter, "{error}"),
            Self::Refusal(reason) => write!(formatter, "{reason}"),
        }
    }
}

impl std::error::Error for ProbeError {}

impl From<GpuError> for ProbeError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// The pattern the host expects in the copy for one iteration.
///
/// The kernel writes `(position + iteration) * 0x9E3779B9`, wrapping at
/// thirty-two bits. The host computes it here, independently of the device.
pub fn expected_pattern(iteration: u32, words: usize) -> Vec<u32> {
    (0..words as u32)
        .map(|position| {
            position
                .wrapping_add(iteration)
                .wrapping_mul(PATTERN_MULTIPLIER)
        })
        .collect()
}

/// The first word where two buffers differ, and the values there.
pub fn first_difference(expected: &[u32], found: &[u32]) -> Option<(usize, u32, u32)> {
    expected
        .iter()
        .zip(found.iter())
        .enumerate()
        .find(|(_, (expected, found))| expected != found)
        .map(|(word, (expected, found))| (word, *expected, *found))
}

/// Run the probe and return its record.
pub fn run(config: &ProbeConfig) -> Result<ProbeRecord, ProbeError> {
    refuse_if_unrunnable(config)?;

    let device = Device::open(&[FILL_KERNEL])?;
    let working_set = device.recommended_max_working_set_bytes();
    let allocated = (config.buffer_bytes as u64)
        .saturating_mul(2)
        .saturating_mul(config.pair_count as u64);
    if allocated > working_set {
        return Err(ProbeError::Refusal(format!(
            "the probe would allocate {allocated} bytes, above the device's recommended working set of {working_set} bytes"
        )));
    }

    let mut pairs = Vec::with_capacity(config.pair_count);
    for _ in 0..config.pair_count {
        let source = device.buffer(config.buffer_bytes)?;
        let destination = device.buffer(config.buffer_bytes)?;
        pairs.push((source, destination));
    }

    let words = config.buffer_bytes / 4;
    let mut samples: Vec<Sample> = Vec::with_capacity(config.measured_iterations);
    let mut failure = None;
    let mut validation_failures = 0usize;

    for iteration in 0..(config.warmup_iterations + config.measured_iterations) {
        let (source, destination) = &pairs[iteration % pairs.len()];

        // The fill runs on its own command buffer, so its GPU time is not part
        // of the copy that is measured. The negative control skips one fill,
        // which leaves stale bytes in the source buffer.
        if config.corrupt_iteration != Some(iteration) {
            if let Err(error) = fill(&device, source, iteration as u32) {
                validation_failures += 1;
                failure = Some(Failure::Gpu {
                    iteration,
                    reason: error.to_string(),
                });
                break;
            }
        }

        let timing = match device.copy(source, destination, config.buffer_bytes) {
            Ok(timing) => timing,
            Err(error) => {
                validation_failures += 1;
                failure = Some(Failure::Gpu {
                    iteration,
                    reason: error.to_string(),
                });
                break;
            }
        };
        if timing
            .gpu_end_seconds
            .partial_cmp(&timing.gpu_start_seconds)
            != Some(Ordering::Greater)
        {
            validation_failures += 1;
            if failure.is_none() {
                failure = Some(Failure::Timing {
                    iteration,
                    gpu_start_seconds: timing.gpu_start_seconds,
                    gpu_end_seconds: timing.gpu_end_seconds,
                });
            }
            continue;
        }

        let found = destination.read_bytes();
        let expected = expected_pattern(iteration as u32, words);
        let found_words: Vec<u32> = found
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        if let Some((word, expected_word, found_word)) = first_difference(&expected, &found_words) {
            validation_failures += 1;
            if failure.is_none() {
                failure = Some(Failure::Validation {
                    iteration,
                    word,
                    expected: expected_word,
                    found: found_word,
                });
            }
            continue;
        }

        if iteration >= config.warmup_iterations {
            samples.push(Sample {
                gpu_seconds: timing.gpu_end_seconds - timing.gpu_start_seconds,
                host_seconds: timing.host_seconds,
            });
        }
    }

    Ok(summarize(
        &device.name(),
        config,
        &samples,
        validation_failures,
        failure,
    ))
}

/// Fill a buffer with the pattern of one iteration.
fn fill(device: &Device, buffer: &Buffer, iteration: u32) -> Result<(), GpuError> {
    let encoder = device.encode()?;
    encoder.bind(0, buffer);
    encoder.set_u32(1, iteration);
    encoder.dispatch_1d(FILL_KERNEL, buffer.len() / 4)?;
    encoder.finish()
}

/// Refuse a configuration the probe cannot run.
fn refuse_if_unrunnable(config: &ProbeConfig) -> Result<(), ProbeError> {
    if config.buffer_bytes == 0 || !config.buffer_bytes.is_multiple_of(4) {
        return Err(ProbeError::Refusal(format!(
            "the buffer size must be a non-zero multiple of four bytes, got {}",
            config.buffer_bytes
        )));
    }
    if config.pair_count == 0 {
        return Err(ProbeError::Refusal(
            "the probe needs at least one buffer pair".to_owned(),
        ));
    }
    if config.warmup_iterations < MIN_WARMUP_ITERATIONS {
        return Err(ProbeError::Refusal(format!(
            "the probe needs at least {MIN_WARMUP_ITERATIONS} warmup iterations, got {}",
            config.warmup_iterations
        )));
    }
    if config.measured_iterations < MIN_MEASURED_ITERATIONS {
        return Err(ProbeError::Refusal(format!(
            "the probe needs at least {MIN_MEASURED_ITERATIONS} measured iterations, got {}",
            config.measured_iterations
        )));
    }
    if config.peak_bytes_per_second == 0 {
        return Err(ProbeError::Refusal(
            "the probe needs the device's published theoretical peak".to_owned(),
        ));
    }
    if config.peak_source.trim().is_empty() {
        return Err(ProbeError::Refusal(
            "the probe needs the published device specification the peak came from".to_owned(),
        ));
    }
    Ok(())
}

/// One measured copy.
struct Sample {
    gpu_seconds: f64,
    host_seconds: f64,
}

/// Turn the measured samples into the record.
fn summarize(
    device: &str,
    config: &ProbeConfig,
    samples: &[Sample],
    validation_failures: usize,
    failure: Option<Failure>,
) -> ProbeRecord {
    let statistics = statistics_of(samples);
    let effective = if statistics.valid_samples > 0 {
        Some(config.buffer_bytes as f64 / statistics.gpu_seconds_median)
    } else {
        None
    };
    ProbeRecord {
        device: device.to_owned(),
        queue_path: QUEUE_PATH.to_owned(),
        timing_source: TIMING_SOURCE.to_owned(),
        requested_bytes: config.buffer_bytes as u64,
        byte_accounting: "one copy of the requested bytes; the device reads that many bytes and writes that many bytes, so the copy moves twice the requested traffic through memory"
            .to_owned(),
        theoretical_peak_bytes_per_second: config.peak_bytes_per_second,
        theoretical_peak_source: config.peak_source.clone(),
        statistics,
        effective_bandwidth_bytes_per_second: effective,
        peak_ratio: effective.map(|effective| effective / config.peak_bytes_per_second as f64),
        warmup_iterations: config.warmup_iterations,
        measured_iterations: config.measured_iterations,
        validation_failures,
        failure,
    }
}

/// The statistics of the samples that were valid.
fn statistics_of(samples: &[Sample]) -> SampleStatistics {
    if samples.is_empty() {
        return SampleStatistics {
            valid_samples: 0,
            gpu_seconds_median: 0.0,
            gpu_seconds_min: 0.0,
            gpu_seconds_mean: 0.0,
            gpu_seconds_max: 0.0,
            host_seconds_median: 0.0,
        };
    }
    let mut durations: Vec<f64> = samples.iter().map(|sample| sample.gpu_seconds).collect();
    durations.sort_by(|left, right| left.total_cmp(right));
    let mut hosts: Vec<f64> = samples.iter().map(|sample| sample.host_seconds).collect();
    hosts.sort_by(|left, right| left.total_cmp(right));
    SampleStatistics {
        valid_samples: samples.len(),
        gpu_seconds_median: durations[durations.len() / 2],
        gpu_seconds_min: durations[0],
        gpu_seconds_mean: durations.iter().sum::<f64>() / samples.len() as f64,
        gpu_seconds_max: durations[durations.len() - 1],
        host_seconds_median: hosts[hosts.len() / 2],
    }
}
