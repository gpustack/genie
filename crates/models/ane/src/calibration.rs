//! Hardware-sensing ANE heterogeneous FFN auto-calibration.
//!
//! Splits a dense SwiGLU prefill FFN's intermediate channels (in whole
//! `512`-channel units) between the Metal GPU and the Apple Neural Engine
//! using an analytical + measured parallel Roofline model:
//!
//! ```text
//! T_layer(s) = max(A(s), T_mixer + G(s) + u * A(s))
//! ```
//!
//! where:
//! - `s in (0, 1)` is the ANE's share of intermediate channel units,
//! - `G(s)` is the linear GPU FFN slice time fitted from two measured share
//!   points (`LOW_SHARE = 0.4`, `HIGH_SHARE = 0.8`),
//! - `A(s)` is the ANE FFN time scaled linearly from the high share (or the
//!   two-step half-row line `H(s)` when a chunk pipelines two ANE calls beside
//!   the mixer `T_mixer`), and
//! - `u in [0, 1]` is the UMA DRAM bandwidth contention factor measuring how
//!   much concurrent ANE memory traffic slows the GPU stream.
//!
//! Everything in this module is pure host Rust with no Metal, Core ML, or
//! private framework dependency, so it builds and tests on every host.

use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The lower calibration share (40% of intermediate channel units).
pub const LOW_SHARE: f64 = 0.4;

/// The higher calibration share (80% of intermediate channel units).
pub const HIGH_SHARE: f64 = 0.8;

/// Minimum predicted net latency reduction over pure GPU required to enable
/// the ANE split (5%).
pub const DEFAULT_MIN_GAIN: f64 = 0.05;

/// Timing noise margin for per-row-bucket eligibility checks (2%).
///
/// A chunk stays on pure GPU whenever the split layer exceeds pure GPU by more
/// than this margin.
pub const CHUNK_NOISE: f64 = 0.02;

/// Version tag embedded in serialized calibration records and cache keys.
pub const CALIBRATION_TAG: &str = "ane-ffn-calibration-v2";

/// FNV-1a 64-bit offset basis and prime for deterministic cache keys.
const FNV_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
const FNV_PRIME: u64 = 1_099_511_628_211;

/// Why a calibration input, schedule, or cache record was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalibrationError {
    /// A duration or parameter was non-finite, zero, or negative where
    /// positive finite milliseconds were required.
    InvalidTiming(String),
    /// A share or channel-unit count fell outside its valid domain.
    InvalidShare(String),
    /// Row-bucket timings did not form a valid contiguous schedule.
    InvalidSchedule(String),
    /// A cached calibration record failed parsing, version-tag, or fingerprint
    /// validation.
    InvalidCache(String),
    /// Reading or writing the calibration cache file failed.
    Io(String),
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CalibrationError::InvalidTiming(reason)
            | CalibrationError::InvalidShare(reason)
            | CalibrationError::InvalidSchedule(reason)
            | CalibrationError::InvalidCache(reason)
            | CalibrationError::Io(reason) => write!(formatter, "{reason}"),
        }
    }
}

impl std::error::Error for CalibrationError {}

/// A linear latency model `at0 + slope * x`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub at0: f64,
    pub slope: f64,
}

impl Line {
    /// Evaluate the line at `x`.
    pub fn eval(&self, x: f64) -> f64 {
        self.at0 + self.slope * x
    }

    fn is_finite(&self) -> bool {
        self.at0.is_finite() && self.slope.is_finite()
    }
}

/// Measured full-chunk per-layer timings at one ANE channel share.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShareTiming {
    /// Fraction of intermediate channel units assigned to the ANE, in `(0, 1)`.
    pub share: f64,
    /// Measured GPU FFN slice time alone (milliseconds per layer).
    pub gpu_ms: f64,
    /// Measured split FFN layer time with GPU and ANE running concurrently
    /// (milliseconds per layer).
    pub split_ms: f64,
    /// Measured pure-GPU FFN time for the same chunk, taken right beside the
    /// split measurement (milliseconds per layer).
    pub gpu_alone_ms: f64,
}

/// Fitted heterogeneous GPU:ANE parallel Roofline model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RooflineModel {
    /// Linear GPU FFN slice time `G(s)`.
    pub gpu: Line,
    /// Linear one-step ANE FFN time `A(s)` passing through the origin.
    pub ane: Line,
    /// Optional two-step half-row ANE FFN time `H(s)` passing through the
    /// origin. When present, [`RooflineModel::predict_ms`] evaluates `H(s)`.
    pub halves: Option<Line>,
    /// UMA DRAM bandwidth contention factor `u in [0, 1]`.
    pub u: f64,
    /// Mixer (attention / GDN + norms) time `T_mixer >= 0` overlapped in
    /// two-step pipelined mode.
    pub mixer_ms: f64,
}

impl RooflineModel {
    /// Predicted ANE latency at `share`: `H(s)` in two-step mode, `A(s)` in
    /// one-step mode.
    pub fn ane_ms(&self, share: f64) -> f64 {
        self.halves.unwrap_or(self.ane).eval(share)
    }

    /// Predicted GPU-side latency including mixer and UMA contention:
    /// `T_mixer + G(s) + u * A(s)`.
    pub fn gpu_contention_ms(&self, share: f64) -> f64 {
        let ane = self.ane_ms(share);
        self.mixer_ms + self.gpu.eval(share) + self.u * ane
    }

    /// Predicted parallel layer latency:
    /// `T_layer(s) = max(A(s), T_mixer + G(s) + u * A(s))`.
    ///
    /// Propagates `NaN` if either branch evaluates to `NaN`.
    pub fn predict_ms(&self, share: f64) -> f64 {
        let ane = self.ane_ms(share);
        let gpu = self.mixer_ms + self.gpu.eval(share) + self.u * ane;
        if ane.is_nan() || gpu.is_nan() {
            f64::NAN
        } else if ane > gpu {
            ane
        } else {
            gpu
        }
    }
}

fn validate_positive_ms(value: f64, label: &str) -> Result<f64, CalibrationError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(CalibrationError::InvalidTiming(format!(
            "{label} must be finite and positive, got {value}"
        )));
    }
    Ok(value)
}

fn validate_non_negative_ms(value: f64, label: &str) -> Result<f64, CalibrationError> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(CalibrationError::InvalidTiming(format!(
            "{label} must be finite and non-negative, got {value}"
        )));
    }
    Ok(value)
}

fn validate_share(share: f64, label: &str) -> Result<f64, CalibrationError> {
    if !(share.is_finite() && share > 0.0 && share < 1.0) {
        return Err(CalibrationError::InvalidShare(format!(
            "{label} must lie strictly inside (0, 1), got {share}"
        )));
    }
    Ok(share)
}

/// Convert a continuous share in `(0, 1)` to the nearest feasible discrete ANE
/// unit count in `1..=(units - 1)`.
pub fn nearest_units(share: f64, units: usize) -> Result<usize, CalibrationError> {
    validate_share(share, "share")?;
    if units < 2 {
        return Err(CalibrationError::InvalidShare(format!(
            "splitting requires at least 2 intermediate units, got {units}"
        )));
    }
    let rounded = (share * units as f64).round() as usize;
    Ok(rounded.clamp(1, units - 1))
}

/// Fit the one-step parallel Roofline model from measured low (`~0.4`) and
/// high (`~0.8`) share points, recovering UMA contention `u` at `low.share`
/// whenever the GPU stream dominates there.
pub fn fit(low: &ShareTiming, high: &ShareTiming) -> Result<RooflineModel, CalibrationError> {
    validate_share(low.share, "low.share")?;
    validate_share(high.share, "high.share")?;
    if low.share >= high.share {
        return Err(CalibrationError::InvalidShare(format!(
            "low.share ({}) must be strictly less than high.share ({})",
            low.share, high.share
        )));
    }
    validate_positive_ms(low.gpu_ms, "low.gpu_ms")?;
    validate_positive_ms(low.split_ms, "low.split_ms")?;
    validate_positive_ms(low.gpu_alone_ms, "low.gpu_alone_ms")?;
    validate_positive_ms(high.gpu_ms, "high.gpu_ms")?;
    validate_positive_ms(high.split_ms, "high.split_ms")?;
    validate_positive_ms(high.gpu_alone_ms, "high.gpu_alone_ms")?;

    let gpu_slope = (high.gpu_ms - low.gpu_ms) / (high.share - low.share);
    let gpu = Line {
        at0: low.gpu_ms - gpu_slope * low.share,
        slope: gpu_slope,
    };
    let ane = Line {
        at0: 0.0,
        slope: high.split_ms / high.share,
    };
    let base = RooflineModel {
        gpu,
        ane,
        halves: None,
        u: 0.0,
        mixer_ms: 0.0,
    };
    refit(base, low.share, low.split_ms)
}

/// Refit the UMA DRAM contention factor `u` from an additional split-layer
/// measurement `(share, split_ms)`.
///
/// Only updates `u` when `G(share) > A(share)` (the GPU side is the bottleneck
/// at `share`), because when the ANE side dominates, any excess over `A(share)`
/// reflects ANE variance rather than GPU memory contention.
pub fn refit(
    mut model: RooflineModel,
    share: f64,
    split_ms: f64,
) -> Result<RooflineModel, CalibrationError> {
    validate_share(share, "share")?;
    validate_positive_ms(split_ms, "split_ms")?;
    if !model.gpu.is_finite() || !model.ane.is_finite() {
        return Err(CalibrationError::InvalidTiming(
            "model lines must be finite before refit".into(),
        ));
    }
    let gpu = model.gpu.eval(share);
    let ane = model.ane.eval(share);
    if !(gpu.is_finite() && ane.is_finite() && ane > 0.0) {
        return Err(CalibrationError::InvalidTiming(format!(
            "model evaluation at share {share} is not usable (gpu={gpu}, ane={ane})"
        )));
    }
    if gpu > ane {
        model.u = ((split_ms - gpu) / ane).clamp(0.0, 1.0);
    }
    Ok(model)
}

/// Extend a one-step model to two pipelined half-row ANE steps overlapped with
/// `mixer_ms` of GPU mixer work.
///
/// `high_half_ms` is the measured split-layer time of one half-row step at
/// `high_share`; two half-steps scale as `H(s) = 2 * high_half_ms / high_share * s`.
pub fn two_steps(
    mut one_step: RooflineModel,
    high_share: f64,
    high_half_ms: f64,
    mixer_ms: f64,
) -> Result<RooflineModel, CalibrationError> {
    validate_share(high_share, "high_share")?;
    validate_positive_ms(high_half_ms, "high_half_ms")?;
    validate_non_negative_ms(mixer_ms, "mixer_ms")?;
    one_step.halves = Some(Line {
        at0: 0.0,
        slope: 2.0 * high_half_ms / high_share,
    });
    one_step.mixer_ms = mixer_ms;
    Ok(one_step)
}

/// Structured result of choosing the discrete ANE unit share from a fitted
/// [`RooflineModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShareDecision {
    /// Chosen ANE unit count when `predicted_gain >= min_gain`, or `None` when
    /// pure GPU wins.
    pub chosen_units: Option<usize>,
    /// Minimax-best discrete unit count evaluated during the search.
    pub best_units: usize,
    /// Predicted parallel layer latency at `best_units` (milliseconds).
    pub predicted_split_ms: f64,
    /// Measured pure-GPU baseline latency (milliseconds).
    pub gpu_alone_ms: f64,
    /// Predicted net latency reduction `(gpu_alone_ms - predicted_split_ms) / gpu_alone_ms`.
    pub predicted_gain: f64,
}

/// Net latency reduction `(gpu_alone_ms - split_ms) / gpu_alone_ms` when both
/// latencies are finite and positive.
pub fn predicted_gain_ratio(gpu_alone_ms: f64, split_ms: f64) -> Option<f64> {
    if gpu_alone_ms.is_finite() && gpu_alone_ms > 0.0 && split_ms.is_finite() && split_ms > 0.0 {
        Some((gpu_alone_ms - split_ms) / gpu_alone_ms)
    } else {
        None
    }
}

/// Choose the optimal discrete ANE unit count in `1..=(units - 1)`.
///
/// Uses a ±1-unit minimax neighborhood objective so measurement jitter stays
/// off the steeper ANE latency wall, and returns `Ok(None)` whenever the
/// predicted net gain over `gpu_alone_ms` falls below `min_gain` (e.g.
/// [`DEFAULT_MIN_GAIN`] = 0.05).
///
/// `gpu_alone_ms` must cover the same scope as `model`: pure GPU FFN time when
/// `model.mixer_ms == 0.0`, or GPU FFN + mixer time in two-step mode.
pub fn choose_ane_units(
    units: usize,
    model: &RooflineModel,
    gpu_alone_ms: f64,
    min_gain: f64,
) -> Result<Option<usize>, CalibrationError> {
    if units < 2 {
        return Err(CalibrationError::InvalidShare(format!(
            "splitting requires at least 2 intermediate units, got {units}"
        )));
    }
    choose_ane_units_bounded(units, units - 1, model, gpu_alone_ms, min_gain)
}

/// Like [`choose_ane_units`], but caps the selectable share at
/// `max_ane_units <= units - 1`.
pub fn choose_ane_units_bounded(
    units: usize,
    max_ane_units: usize,
    model: &RooflineModel,
    gpu_alone_ms: f64,
    min_gain: f64,
) -> Result<Option<usize>, CalibrationError> {
    Ok(
        choose_ane_units_with_gain_bounded(units, max_ane_units, model, gpu_alone_ms, min_gain)?
            .chosen_units,
    )
}

/// Like [`choose_ane_units_bounded`], returning the full [`ShareDecision`]
/// including predicted latency and net speedup ratio for startup reporting.
pub fn choose_ane_units_with_gain_bounded(
    units: usize,
    max_ane_units: usize,
    model: &RooflineModel,
    gpu_alone_ms: f64,
    min_gain: f64,
) -> Result<ShareDecision, CalibrationError> {
    if units < 2 || max_ane_units == 0 || max_ane_units >= units {
        return Err(CalibrationError::InvalidShare(format!(
            "max_ane_units ({max_ane_units}) must lie in 1..{units}"
        )));
    }
    validate_positive_ms(gpu_alone_ms, "gpu_alone_ms")?;
    if !(min_gain.is_finite() && (0.0..1.0).contains(&min_gain)) {
        return Err(CalibrationError::InvalidTiming(format!(
            "min_gain must lie in [0, 1), got {min_gain}"
        )));
    }
    if !(model.u.is_finite() && (0.0..=1.0).contains(&model.u))
        || !(model.mixer_ms.is_finite() && model.mixer_ms >= 0.0)
    {
        return Err(CalibrationError::InvalidTiming(
            "model contention u or mixer_ms is out of bounds".into(),
        ));
    }

    let mut predicted = vec![0.0_f64; units];
    for (ane_units, slot) in predicted.iter_mut().enumerate().skip(1) {
        let ms = model.predict_ms(ane_units as f64 / units as f64);
        if !(ms.is_finite() && ms > 0.0) {
            return Err(CalibrationError::InvalidTiming(format!(
                "predicted latency at {ane_units}/{units} units is not usable: {ms}"
            )));
        }
        *slot = ms;
    }

    let worst_neighbor = |ane_units: usize| -> f64 {
        let prev = predicted[ane_units.saturating_sub(1).max(1)];
        let curr = predicted[ane_units];
        let next = predicted[(ane_units + 1).min(units - 1)];
        prev.max(curr).max(next)
    };

    let mut chosen = 1usize;
    let mut chosen_worst = worst_neighbor(1);
    for ane_units in 2..=max_ane_units {
        let worst = worst_neighbor(ane_units);
        if worst < chosen_worst {
            chosen = ane_units;
            chosen_worst = worst;
        }
    }

    let predicted_split_ms = predicted[chosen];
    let predicted_gain = (gpu_alone_ms - predicted_split_ms) / gpu_alone_ms;
    let chosen_units = (predicted_split_ms <= (1.0 - min_gain) * gpu_alone_ms).then_some(chosen);
    Ok(ShareDecision {
        chosen_units,
        best_units: chosen,
        predicted_split_ms,
        gpu_alone_ms,
        predicted_gain,
    })
}

/// One measured pure-GPU FFN timing at `rows` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuTimingPoint {
    pub rows: usize,
    pub ms: f64,
}

/// One compiled ANE function bucket's measured split-layer time.
///
/// The bucket serves chunk sizes in `least_rows..=bucket_rows` by padding up
/// to `bucket_rows`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BucketTiming {
    pub least_rows: usize,
    pub bucket_rows: usize,
    pub split_ms: f64,
}

/// Pure-GPU anchor timings and per-bucket split timings used to build a
/// [`ChunkSchedule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkTimings {
    pub gpu_low: GpuTimingPoint,
    pub gpu_high: GpuTimingPoint,
    pub buckets: Vec<BucketTiming>,
}

/// Per-bucket eligibility decision in a [`ChunkSchedule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketEligibility {
    pub least_rows: usize,
    pub bucket_rows: usize,
    /// Smallest row count inside this bucket where the ANE split is eligible,
    /// or `None` if all rows in this bucket stay on pure GPU.
    pub eligible_from_rows: Option<usize>,
    pub split_ms: f64,
}

/// Per-row-bucket eligibility table separating short chunks (pure GPU) from
/// long chunks where the ANE split beats pure GPU within [`CHUNK_NOISE`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkSchedule {
    /// Smallest chunk size from which every larger chunk up to `max_rows`
    /// splits; `None` when even `max_rows` loses to pure GPU.
    pub minimum_rows: Option<usize>,
    /// Largest row count covered by the schedule.
    pub max_rows: usize,
    /// Linear interpolation of pure-GPU FFN latency across chunk row counts.
    pub gpu_line: Line,
    /// Buckets ordered ascending by `least_rows`.
    pub buckets: Vec<BucketEligibility>,
}

fn normalized_buckets(
    timings: &ChunkTimings,
) -> Result<(Line, Vec<BucketTiming>), CalibrationError> {
    if timings.gpu_low.rows == 0 || timings.gpu_low.rows >= timings.gpu_high.rows {
        return Err(CalibrationError::InvalidSchedule(format!(
            "gpu_low.rows ({}) must be positive and less than gpu_high.rows ({})",
            timings.gpu_low.rows, timings.gpu_high.rows
        )));
    }
    validate_positive_ms(timings.gpu_low.ms, "gpu_low.ms")?;
    validate_positive_ms(timings.gpu_high.ms, "gpu_high.ms")?;
    if timings.buckets.is_empty() {
        return Err(CalibrationError::InvalidSchedule(
            "chunk timings must contain at least one bucket".into(),
        ));
    }

    let mut sorted = timings.buckets.clone();
    sorted.sort_by_key(|bucket| bucket.least_rows);
    for (index, bucket) in sorted.iter().enumerate() {
        if bucket.least_rows == 0 || bucket.least_rows > bucket.bucket_rows {
            return Err(CalibrationError::InvalidSchedule(format!(
                "invalid bucket range {}..={}",
                bucket.least_rows, bucket.bucket_rows
            )));
        }
        validate_positive_ms(bucket.split_ms, "bucket.split_ms")?;
        if index > 0 && sorted[index - 1].bucket_rows + 1 != bucket.least_rows {
            return Err(CalibrationError::InvalidSchedule(format!(
                "buckets are not contiguous between {}..={} and {}..={}",
                sorted[index - 1].least_rows,
                sorted[index - 1].bucket_rows,
                bucket.least_rows,
                bucket.bucket_rows
            )));
        }
    }

    let slope = (timings.gpu_high.ms - timings.gpu_low.ms)
        / (timings.gpu_high.rows - timings.gpu_low.rows) as f64;
    let gpu_line = Line {
        at0: timings.gpu_low.ms - slope * timings.gpu_low.rows as f64,
        slope,
    };
    Ok((gpu_line, sorted))
}

impl ChunkSchedule {
    /// Build a per-row-bucket eligibility table from measured pure-GPU anchor
    /// points and per-bucket split timings, using [`CHUNK_NOISE`] (2%) margin.
    pub fn from_timings(timings: &ChunkTimings) -> Result<Self, CalibrationError> {
        let (gpu_line, sorted) = normalized_buckets(timings)?;
        let max_rows = sorted.last().expect("non-empty buckets").bucket_rows;

        // Walk downward from the largest bucket to find the contiguous cutoff
        // where `split_ms <= (1 + CHUNK_NOISE) * gpu_alone(rows)`.
        let mut minimum_rows = None;
        'walk: for bucket in sorted.iter().rev() {
            for rows in (bucket.least_rows..=bucket.bucket_rows).rev() {
                let gpu_ms = gpu_line.eval(rows as f64);
                if !(gpu_ms.is_finite()
                    && gpu_ms > 0.0
                    && bucket.split_ms <= (1.0 + CHUNK_NOISE) * gpu_ms)
                {
                    break 'walk;
                }
                minimum_rows = Some(rows);
            }
        }

        let buckets = sorted
            .into_iter()
            .map(|bucket| {
                let eligible_from_rows = minimum_rows.and_then(|cutoff| {
                    if bucket.bucket_rows < cutoff {
                        None
                    } else {
                        Some(bucket.least_rows.max(cutoff))
                    }
                });
                BucketEligibility {
                    least_rows: bucket.least_rows,
                    bucket_rows: bucket.bucket_rows,
                    eligible_from_rows,
                    split_ms: bucket.split_ms,
                }
            })
            .collect();

        Ok(ChunkSchedule {
            minimum_rows,
            max_rows,
            gpu_line,
            buckets,
        })
    }

    /// Whether a chunk of `rows` tokens should use the ANE split rather than
    /// pure GPU.
    pub fn should_split(&self, rows: usize) -> bool {
        self.minimum_rows
            .is_some_and(|min| rows >= min && rows <= self.max_rows)
    }

    /// The eligible bucket serving `rows`, or `None` when pure GPU should run.
    pub fn bucket_for(&self, rows: usize) -> Option<&BucketEligibility> {
        if !self.should_split(rows) {
            return None;
        }
        self.buckets
            .iter()
            .find(|bucket| rows >= bucket.least_rows && rows <= bucket.bucket_rows)
    }
}

/// Return `true` when `candidate` splits every chunk that `incumbent` splits
/// and takes at most `(1 + CHUNK_NOISE)` as long at every row count.
///
/// Prevents choosing a larger ANE share that trims 1–2% off full chunks while
/// regressing smaller buckets by >10%.
pub fn slower_nowhere(
    candidate: &ChunkTimings,
    incumbent: &ChunkTimings,
) -> Result<bool, CalibrationError> {
    let cand = ChunkSchedule::from_timings(candidate)?;
    let inc = ChunkSchedule::from_timings(incumbent)?;
    let Some(inc_min) = inc.minimum_rows else {
        return Ok(true);
    };
    let Some(cand_min) = cand.minimum_rows else {
        return Ok(false);
    };
    if cand_min > inc_min {
        return Ok(false);
    }
    for rows in inc_min..=inc.max_rows {
        let Some(inc_bucket) = inc.bucket_for(rows) else {
            continue;
        };
        let Some(cand_bucket) = cand.bucket_for(rows) else {
            return Ok(false);
        };
        if cand_bucket.split_ms > (1.0 + CHUNK_NOISE) * inc_bucket.split_ms {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Hardware and model-shape fingerprint keying the on-disk calibration cache.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CalibrationFingerprint {
    pub gpu_name: String,
    pub gpu_family: u32,
    pub os_build: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub quant_bits: u8,
    /// Prefill activation precision (`"bf16"`, `"int8"`, `"auto"`, `"fp32"`),
    /// because GPU FFN latency differs markedly between FP16 and W4A8 paths.
    pub activation_format: String,
}

impl CalibrationFingerprint {
    /// Deterministic 64-bit FNV-1a hex digest over the version tag and every
    /// fingerprint field.
    pub fn cache_key(&self) -> String {
        let mut hash = FNV_OFFSET_BASIS;
        let mut feed = |bytes: &[u8]| {
            for &byte in bytes {
                hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
            }
            hash = (hash ^ 0xFF).wrapping_mul(FNV_PRIME);
        };
        feed(CALIBRATION_TAG.as_bytes());
        feed(self.gpu_name.as_bytes());
        feed(&self.gpu_family.to_le_bytes());
        feed(self.os_build.as_bytes());
        feed(&(self.hidden as u64).to_le_bytes());
        feed(&(self.intermediate as u64).to_le_bytes());
        feed(&[self.quant_bits]);
        feed(self.activation_format.as_bytes());
        format!("{hash:016x}")
    }
}

/// Persistent, version-tagged calibration result for one host and model shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationRecord {
    pub tag: String,
    pub fingerprint: CalibrationFingerprint,
    pub ane_units: Option<usize>,
    pub two_step_units: Option<usize>,
    pub u: f64,
    pub mixer_ms: f64,
    pub gpu_low: Option<GpuTimingPoint>,
    pub gpu_high: Option<GpuTimingPoint>,
    pub minimum_rows: Option<usize>,
    pub schedule: Option<ChunkSchedule>,
    /// Measured or predicted net speedup fraction over pure GPU at the chosen
    /// (or best rejected) share.
    #[serde(default)]
    pub predicted_gain: Option<f64>,
    /// Human-readable reason when `ane_units` is `None` (e.g. gain < 5%).
    #[serde(default)]
    pub decision_reason: Option<String>,
}

impl CalibrationRecord {
    /// Create a version-tagged calibration record for `fingerprint`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        fingerprint: CalibrationFingerprint,
        ane_units: Option<usize>,
        two_step_units: Option<usize>,
        u: f64,
        mixer_ms: f64,
        gpu_low: Option<GpuTimingPoint>,
        gpu_high: Option<GpuTimingPoint>,
        schedule: Option<ChunkSchedule>,
    ) -> Self {
        let minimum_rows = schedule.as_ref().and_then(|s| s.minimum_rows);
        Self {
            tag: CALIBRATION_TAG.to_string(),
            fingerprint,
            ane_units,
            two_step_units,
            u,
            mixer_ms,
            gpu_low,
            gpu_high,
            minimum_rows,
            schedule,
            predicted_gain: None,
            decision_reason: None,
        }
    }

    /// Attach the measured/predicted net speedup ratio and optional refusal
    /// reason to this record.
    pub fn with_gain_and_reason(
        mut self,
        predicted_gain: Option<f64>,
        decision_reason: Option<String>,
    ) -> Self {
        self.predicted_gain = predicted_gain;
        self.decision_reason = decision_reason;
        self
    }

    /// Validate version tag, hardware/shape fingerprint, and numerical
    /// invariants.
    pub fn validate(&self, expected: &CalibrationFingerprint) -> Result<(), CalibrationError> {
        if self.tag != CALIBRATION_TAG {
            return Err(CalibrationError::InvalidCache(format!(
                "calibration tag mismatch: expected {CALIBRATION_TAG:?}, got {:?}",
                self.tag
            )));
        }
        if self.fingerprint != *expected {
            return Err(CalibrationError::InvalidCache(
                "calibration fingerprint mismatch".into(),
            ));
        }
        if !(self.u.is_finite() && (0.0..=1.0).contains(&self.u)) {
            return Err(CalibrationError::InvalidCache(format!(
                "invalid contention factor u: {}",
                self.u
            )));
        }
        if !(self.mixer_ms.is_finite() && self.mixer_ms >= 0.0) {
            return Err(CalibrationError::InvalidCache(format!(
                "invalid mixer_ms: {}",
                self.mixer_ms
            )));
        }
        if let Some(gain) = self.predicted_gain {
            if !gain.is_finite() {
                return Err(CalibrationError::InvalidCache(format!(
                    "invalid predicted_gain: {gain}"
                )));
            }
        }
        if self.ane_units == Some(0) || self.two_step_units == Some(0) {
            return Err(CalibrationError::InvalidCache(
                "calibration unit count must be None or >= 1".into(),
            ));
        }
        if let (Some(low), Some(high)) = (self.gpu_low, self.gpu_high) {
            if low.rows == 0
                || low.rows >= high.rows
                || !(low.ms.is_finite() && low.ms > 0.0)
                || !(high.ms.is_finite() && high.ms > 0.0)
            {
                return Err(CalibrationError::InvalidCache(
                    "invalid gpu anchor points in calibration record".into(),
                ));
            }
        } else if self.gpu_low.is_some() != self.gpu_high.is_some() {
            return Err(CalibrationError::InvalidCache(
                "calibration record has only one gpu anchor point".into(),
            ));
        }
        if let Some(schedule) = &self.schedule {
            if !schedule.gpu_line.is_finite() || schedule.minimum_rows != self.minimum_rows {
                return Err(CalibrationError::InvalidCache(
                    "calibration schedule does not match record summary".into(),
                ));
            }
            for bucket in &schedule.buckets {
                if bucket.least_rows == 0
                    || bucket.least_rows > bucket.bucket_rows
                    || !(bucket.split_ms.is_finite() && bucket.split_ms > 0.0)
                {
                    return Err(CalibrationError::InvalidCache(
                        "calibration schedule contains an invalid bucket".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Serialize to deterministic JSON text.
    pub fn to_json(&self) -> Result<String, CalibrationError> {
        self.validate(&self.fingerprint)?;
        serde_json::to_string_pretty(self).map_err(|error| {
            CalibrationError::InvalidCache(format!("failed to serialize calibration: {error}"))
        })
    }

    /// Parse JSON text and validate version tag and expected fingerprint.
    pub fn from_json(
        text: &str,
        expected: &CalibrationFingerprint,
    ) -> Result<Self, CalibrationError> {
        let record: Self = serde_json::from_str(text).map_err(|error| {
            CalibrationError::InvalidCache(format!("failed to parse calibration JSON: {error}"))
        })?;
        record.validate(expected)?;
        Ok(record)
    }
}

/// Directory-backed disk cache for version-tagged [`CalibrationRecord`]s.
#[derive(Debug, Clone)]
pub struct CalibrationCache {
    dir: PathBuf,
}

impl CalibrationCache {
    /// Open a calibration cache stored inside `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The cache directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The deterministic file path for `fingerprint`.
    pub fn path_for(&self, fingerprint: &CalibrationFingerprint) -> PathBuf {
        self.dir
            .join(format!("calibration-{}.json", fingerprint.cache_key()))
    }

    /// Atomically persist `record` to disk (write to temp file, then rename).
    pub fn save(&self, record: &CalibrationRecord) -> Result<PathBuf, CalibrationError> {
        let json = record.to_json()?;
        fs::create_dir_all(&self.dir).map_err(|error| {
            CalibrationError::Io(format!(
                "unable to create cache dir {}: {error}",
                self.dir.display()
            ))
        })?;
        let target = self.path_for(&record.fingerprint);
        let partial = self.dir.join(format!(
            "calibration-{}.{}.partial",
            record.fingerprint.cache_key(),
            std::process::id()
        ));
        fs::write(&partial, json.as_bytes()).map_err(|error| {
            CalibrationError::Io(format!("unable to write {}: {error}", partial.display()))
        })?;
        if let Err(error) = fs::rename(&partial, &target) {
            let _ = fs::remove_file(&partial);
            return Err(CalibrationError::Io(format!(
                "unable to place {}: {error}",
                target.display()
            )));
        }
        Ok(target)
    }

    /// Load and strictly validate the cached record for `fingerprint`.
    ///
    /// Returns `Ok(None)` if no file exists, `Ok(Some(record))` if valid, and
    /// `Err(CalibrationError::InvalidCache(_))` if the on-disk file is corrupt
    /// or fails tag/fingerprint verification.
    pub fn load(
        &self,
        fingerprint: &CalibrationFingerprint,
    ) -> Result<Option<CalibrationRecord>, CalibrationError> {
        let path = self.path_for(fingerprint);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(CalibrationError::Io(format!(
                    "unable to read {}: {error}",
                    path.display()
                )))
            }
        };
        CalibrationRecord::from_json(&text, fingerprint).map(Some)
    }

    /// Load the cached record, treating missing, corrupted, or stale/mismatched
    /// records as a cache miss (`None`) so startup recalibrates cleanly.
    pub fn recall(&self, fingerprint: &CalibrationFingerprint) -> Option<CalibrationRecord> {
        self.load(fingerprint).ok().flatten()
    }

    /// Remove any cached record for `fingerprint`.
    pub fn forget(&self, fingerprint: &CalibrationFingerprint) -> Result<(), CalibrationError> {
        let path = self.path_for(fingerprint);
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(CalibrationError::Io(format!(
                "unable to remove {}: {error}",
                path.display()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_fingerprint() -> CalibrationFingerprint {
        CalibrationFingerprint {
            gpu_name: "Apple M5 Max".into(),
            gpu_family: 10,
            os_build: "26E200".into(),
            hidden: 5120,
            intermediate: 17408,
            quant_bits: 4,
            activation_format: "bf16".into(),
        }
    }

    fn temp_cache_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "genie-ane-cal-test-{label}-{}-{nanos}",
            std::process::id()
        ))
    }

    /// Low-core GPU profile (M4 / 20-core M5 Pro): GPU FFN is slow relative to
    /// ANE, so the optimal balance point assigns ~20-27 of 34 units to ANE.
    #[test]
    fn low_core_gpu_selects_high_ane_share() {
        // Synthetic 27B (34 units) M5 Pro 20c-like profile:
        // GPU alone ~68 ms, G(s) = 68 * (1 - s) + 2 (staging overhead),
        // A(s) = 32 * s, UMA contention u = 0.08.
        let units = 34usize;
        let gpu_alone = 68.0;
        let true_g = |s: f64| 2.0 + 66.0 * (1.0 - s);
        let true_a = |s: f64| 32.0 * s;
        let true_u = 0.08;
        let true_t = |s: f64| true_a(s).max(true_g(s) + true_u * true_a(s));

        let low_s = nearest_units(LOW_SHARE, units).unwrap() as f64 / units as f64;
        let high_s = nearest_units(HIGH_SHARE, units).unwrap() as f64 / units as f64;
        let low = ShareTiming {
            share: low_s,
            gpu_ms: true_g(low_s),
            split_ms: true_t(low_s),
            gpu_alone_ms: gpu_alone,
        };
        let high = ShareTiming {
            share: high_s,
            gpu_ms: true_g(high_s),
            split_ms: true_t(high_s),
            gpu_alone_ms: gpu_alone,
        };

        let model = fit(&low, &high).expect("fit succeeds");
        assert!((model.u - true_u).abs() < 1e-9, "recovered u={}", model.u);

        let chosen = choose_ane_units(units, &model, gpu_alone, DEFAULT_MIN_GAIN)
            .expect("choose succeeds")
            .expect("split beats pure GPU");
        assert!(
            (20..=27).contains(&chosen),
            "expected high ANE share 20..=27 on low-core GPU, got {chosen}"
        );
        let predicted = model.predict_ms(chosen as f64 / units as f64);
        assert!(
            predicted < 0.50 * gpu_alone,
            "expected substantial speedup ({predicted:.2} ms vs {gpu_alone:.2} ms)"
        );
    }

    /// High-core GPU profile (M5 Max 40c): fast GPU + steep ANE slope + non-zero
    /// UMA contention picks a small optimal share when net gain >= 5%, and
    /// disables ANE (`None`) when GPU alone wins or contention eats the gain.
    #[test]
    fn high_core_gpu_picks_small_share_or_disables_below_min_gain() {
        let units = 34usize;
        // M5 Max 40c-like profile: GPU alone 19.0 ms, G(s) = 19.0 - 20.4*s + 1.4
        // (1.4 ms staging/join overhead), A(s) = 57.8*s (~1.7 ms/unit), u = 0.06.
        let gpu_alone = 19.0;
        let true_g = |s: f64| 19.0 + 1.4 - 20.4 * s;
        let true_a = |s: f64| 57.8 * s;
        let true_u = 0.06;
        let true_t = |s: f64| true_a(s).max(true_g(s) + true_u * true_a(s));

        let low_s = nearest_units(LOW_SHARE, units).unwrap() as f64 / units as f64;
        let high_s = nearest_units(HIGH_SHARE, units).unwrap() as f64 / units as f64;
        let low = ShareTiming {
            share: low_s,
            gpu_ms: true_g(low_s),
            split_ms: true_t(low_s),
            gpu_alone_ms: gpu_alone,
        };
        let high = ShareTiming {
            share: high_s,
            gpu_ms: true_g(high_s),
            split_ms: true_t(high_s),
            gpu_alone_ms: gpu_alone,
        };

        let initial = fit(&low, &high).expect("fit succeeds");
        // At s=0.4, ANE (23.1 ms) > GPU (12.2 ms), so initial u is 0.0.
        assert_eq!(initial.u, 0.0);
        let first_pick = choose_ane_units(units, &initial, gpu_alone, DEFAULT_MIN_GAIN)
            .expect("choose succeeds")
            .expect("split beats pure GPU");

        // Refit at a lower share (e.g. 6/34) where GPU > ANE recovers exact u = 0.06.
        let probe_s = 6.0 / units as f64;
        let refitted = refit(initial, probe_s, true_t(probe_s)).expect("refit succeeds");
        assert!(
            (refitted.u - true_u).abs() < 1e-9,
            "expected u={true_u}, got {}",
            refitted.u
        );

        let chosen = choose_ane_units(units, &refitted, gpu_alone, DEFAULT_MIN_GAIN)
            .expect("choose succeeds")
            .expect("split still beats pure GPU by > 5%");
        assert!(
            (6..=9).contains(&chosen),
            "expected small share 6..=9 on 40c GPU, got {chosen} (initial={first_pick})"
        );

        // Now raise UMA contention / GPU speed so predicted gain drops below 5%:
        // GPU alone is 14.0 ms (e.g. W4A8 TensorOps) while ANE stays 57.8*s, u = 0.35.
        let fast_gpu_alone = 14.0;
        let fast_model = RooflineModel {
            gpu: Line {
                at0: 15.2,
                slope: -14.0,
            },
            ane: Line {
                at0: 0.0,
                slope: 57.8,
            },
            halves: None,
            u: 0.35,
            mixer_ms: 0.0,
        };
        let disabled = choose_ane_units(units, &fast_model, fast_gpu_alone, DEFAULT_MIN_GAIN)
            .expect("choose succeeds");
        assert_eq!(
            disabled, None,
            "ANE must auto-disable when predicted gain < 5%"
        );
    }

    /// Exact contention factor `u` recovery and clamping to `[0.0, 1.0]`.
    #[test]
    fn exact_contention_u_recovery_and_clamping() {
        let model = RooflineModel {
            gpu: Line {
                at0: 50.0,
                slope: -40.0,
            },
            ane: Line {
                at0: 0.0,
                slope: 40.0,
            },
            halves: None,
            u: 0.0,
            mixer_ms: 0.0,
        };
        // At s = 0.4: G = 34.0, A = 16.0 (G > A). With u = 0.25, split = 38.0.
        let fitted = refit(model, 0.4, 38.0).expect("refit");
        assert!((fitted.u - 0.25).abs() < 1e-12);

        // Excess below G clamps to 0.0.
        let clamped_low = refit(model, 0.4, 33.0).expect("refit");
        assert_eq!(clamped_low.u, 0.0);

        // Excess above G + A clamps to 1.0.
        let clamped_high = refit(model, 0.4, 70.0).expect("refit");
        assert_eq!(clamped_high.u, 1.0);

        // At s = 0.8: G = 18.0, A = 32.0 (A >= G), so refit leaves u unchanged.
        let untouched = refit(fitted, 0.8, 45.0).expect("refit");
        assert_eq!(untouched.u, fitted.u);
    }

    /// Two-step half-row pipelining overlaps `mixer_ms` and uses `H(s) = 2 * half / high_share * s`.
    #[test]
    fn two_steps_models_half_row_pipelining_with_mixer() {
        let low = ShareTiming {
            share: 0.4,
            gpu_ms: 40.0,
            split_ms: 42.0,
            gpu_alone_ms: 65.0,
        };
        let high = ShareTiming {
            share: 0.8,
            gpu_ms: 16.0,
            split_ms: 36.0,
            gpu_alone_ms: 65.0,
        };
        let one = fit(&low, &high).expect("fit");
        // Half-row takes slightly more than half of full chunk: 20.0 ms vs 18.0 ms.
        let two = two_steps(one, high.share, 20.0, 22.0).expect("two_steps");
        let s = 0.7;
        let expected_h = 2.0 * 20.0 / 0.8 * s;
        let expected_g = 22.0 + one.gpu.eval(s) + one.u * expected_h;
        assert!((two.ane_ms(s) - expected_h).abs() < 1e-12);
        assert!((two.predict_ms(s) - expected_h.max(expected_g)).abs() < 1e-12);

        // With 22 ms mixer overlapped on GPU side, two-step optimal ANE share
        // moves higher than one-step.
        let one_units = choose_ane_units(34, &one, 65.0, DEFAULT_MIN_GAIN)
            .unwrap()
            .unwrap();
        let two_units = choose_ane_units(34, &two, 65.0 + 22.0, DEFAULT_MIN_GAIN)
            .unwrap()
            .unwrap();
        assert!(
            two_units > one_units,
            "two-step pipelining should shift share higher ({two_units} vs {one_units})"
        );
    }

    /// Invalid, non-finite, zero, or out-of-range timings and shares return Err.
    #[test]
    fn invalid_and_non_finite_timings_are_rejected() {
        let good_low = ShareTiming {
            share: 0.4,
            gpu_ms: 30.0,
            split_ms: 32.0,
            gpu_alone_ms: 50.0,
        };
        let good_high = ShareTiming {
            share: 0.8,
            gpu_ms: 12.0,
            split_ms: 28.0,
            gpu_alone_ms: 50.0,
        };

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.5] {
            let mut low = good_low;
            low.gpu_ms = bad;
            assert!(fit(&low, &good_high).is_err());

            let mut high = good_high;
            high.split_ms = bad;
            assert!(fit(&good_low, &high).is_err());

            let model = fit(&good_low, &good_high).unwrap();
            assert!(refit(model, 0.4, bad).is_err());
            assert!(two_steps(model, 0.8, bad, 5.0).is_err());
            assert!(choose_ane_units(34, &model, bad, DEFAULT_MIN_GAIN).is_err());
        }

        // Inverted or out-of-bounds shares.
        assert!(fit(&good_high, &good_low).is_err());
        assert!(nearest_units(0.0, 34).is_err());
        assert!(nearest_units(1.0, 34).is_err());
        assert!(nearest_units(f64::NAN, 34).is_err());
        assert!(nearest_units(0.5, 1).is_err());

        // Negative or non-finite mixer_ms.
        let model = fit(&good_low, &good_high).unwrap();
        assert!(two_steps(model, 0.8, 15.0, -0.1).is_err());
        assert!(two_steps(model, 0.8, 15.0, f64::NAN).is_err());

        // Invalid min_gain.
        assert!(choose_ane_units(34, &model, 50.0, -0.01).is_err());
        assert!(choose_ane_units(34, &model, 50.0, 1.0).is_err());
        assert!(choose_ane_units(34, &model, 50.0, f64::NAN).is_err());
    }

    /// Per-row-bucket cutoff keeps short chunks on pure GPU and honors `CHUNK_NOISE = 0.02`.
    #[test]
    fn chunk_schedule_selects_cutoff_with_chunk_noise_margin() {
        // Pure GPU linear: 512 rows -> 6.0 ms, 2048 rows -> 21.36 ms (slope = 0.01 ms/row, at0 = 0.88 ms).
        let gpu_low = GpuTimingPoint { rows: 512, ms: 6.0 };
        let gpu_high = GpuTimingPoint {
            rows: 2048,
            ms: 21.36,
        };
        let timings = ChunkTimings {
            gpu_low,
            gpu_high,
            buckets: vec![
                // At 512 rows GPU alone = 6.0 ms -> split 7.5 ms loses badly.
                BucketTiming {
                    least_rows: 512,
                    bucket_rows: 512,
                    split_ms: 7.5,
                },
                // At 640 rows GPU alone = 7.28 ms, *1.02 = 7.4256 -> split 7.6 ms loses.
                BucketTiming {
                    least_rows: 513,
                    bucket_rows: 640,
                    split_ms: 7.6,
                },
                // At 768 rows GPU alone = 8.56 ms, *1.02 = 8.7312;
                // split = 8.0 ms beats GPU down to rows where 1.02 * (0.88 + 0.01 * rows) >= 8.0
                // => rows >= (8.0/1.02 - 0.88)/0.01 = 696.31 => cutoff = 697!
                BucketTiming {
                    least_rows: 641,
                    bucket_rows: 768,
                    split_ms: 8.0,
                },
                // Realistic 128-row buckets above 768 where split stays below GPU alone.
                BucketTiming {
                    least_rows: 769,
                    bucket_rows: 896,
                    split_ms: 8.6,
                },
                BucketTiming {
                    least_rows: 897,
                    bucket_rows: 1024,
                    split_ms: 9.5,
                },
                BucketTiming {
                    least_rows: 1025,
                    bucket_rows: 1280,
                    split_ms: 11.0,
                },
                BucketTiming {
                    least_rows: 1281,
                    bucket_rows: 1536,
                    split_ms: 13.0,
                },
                BucketTiming {
                    least_rows: 1537,
                    bucket_rows: 2048,
                    split_ms: 15.0,
                },
            ],
        };

        let schedule = ChunkSchedule::from_timings(&timings).expect("schedule");
        assert_eq!(schedule.minimum_rows, Some(697));
        assert!(!schedule.should_split(512));
        assert!(!schedule.should_split(640));
        assert!(!schedule.should_split(696));
        assert!(schedule.should_split(697));
        assert!(schedule.should_split(1024));
        assert!(schedule.should_split(2048));
        assert!(!schedule.should_split(2049));

        assert!(schedule.bucket_for(640).is_none());
        let b = schedule.bucket_for(700).expect("eligible bucket");
        assert_eq!(b.bucket_rows, 768);
        assert_eq!(b.eligible_from_rows, Some(697));

        // Negative control: candidate faster at 2048 (14.5 vs 15.0) but slower at 768 (9.0 vs 8.0)
        // must be rejected by `slower_nowhere`.
        let mut regressed_candidate = timings.clone();
        regressed_candidate.buckets[2].split_ms = 9.0;
        regressed_candidate.buckets[7].split_ms = 14.5;
        assert!(!slower_nowhere(&regressed_candidate, &timings).unwrap());

        // Non-contiguous buckets are rejected.
        let mut gapped = timings;
        gapped.buckets.remove(2);
        assert!(ChunkSchedule::from_timings(&gapped).is_err());
    }

    /// Cache round-trip, fast load, and tag/fingerprint mismatch invalidation.
    #[test]
    fn cache_round_trip_and_mismatch_invalidation() {
        let dir = temp_cache_dir("roundtrip");
        let cache = CalibrationCache::new(&dir);
        let fp = sample_fingerprint();

        // Missing file returns Ok(None).
        assert_eq!(cache.load(&fp).unwrap(), None);

        let schedule = ChunkSchedule::from_timings(&ChunkTimings {
            gpu_low: GpuTimingPoint { rows: 512, ms: 6.0 },
            gpu_high: GpuTimingPoint {
                rows: 2048,
                ms: 19.0,
            },
            buckets: vec![
                BucketTiming {
                    least_rows: 512,
                    bucket_rows: 1024,
                    split_ms: 9.5,
                },
                BucketTiming {
                    least_rows: 1025,
                    bucket_rows: 2048,
                    split_ms: 13.8,
                },
            ],
        })
        .unwrap();

        let record = CalibrationRecord::new(
            fp.clone(),
            Some(7),
            None,
            0.06,
            0.0,
            Some(GpuTimingPoint { rows: 512, ms: 6.0 }),
            Some(GpuTimingPoint {
                rows: 2048,
                ms: 19.0,
            }),
            Some(schedule),
        )
        .with_gain_and_reason(Some(0.145), None);

        let path = cache.save(&record).expect("save succeeds");
        assert!(path.exists());

        let loaded = cache.load(&fp).expect("load succeeds").expect("present");
        assert_eq!(loaded, record);
        assert_eq!(loaded.tag, CALIBRATION_TAG);
        assert_eq!(loaded.predicted_gain, Some(0.145));

        // Changing ANY fingerprint field produces a distinct cache key and misses.
        let variants = [
            CalibrationFingerprint {
                gpu_name: "Apple M5 Pro".into(),
                ..fp.clone()
            },
            CalibrationFingerprint {
                gpu_family: 9,
                ..fp.clone()
            },
            CalibrationFingerprint {
                os_build: "26F999".into(),
                ..fp.clone()
            },
            CalibrationFingerprint {
                hidden: 4096,
                ..fp.clone()
            },
            CalibrationFingerprint {
                intermediate: 16384,
                ..fp.clone()
            },
            CalibrationFingerprint {
                quant_bits: 8,
                ..fp.clone()
            },
            CalibrationFingerprint {
                activation_format: "int8".into(),
                ..fp.clone()
            },
        ];
        for other in &variants {
            assert_ne!(other.cache_key(), fp.cache_key());
            assert_eq!(cache.load(other).unwrap(), None);
            // Also rejected if someone attempts to validate the saved JSON under `other`.
            let json = record.to_json().unwrap();
            assert!(matches!(
                CalibrationRecord::from_json(&json, other),
                Err(CalibrationError::InvalidCache(_))
            ));
        }

        // Negative control: tampered version tag on disk is rejected by `load` and
        // treated as a cache miss by `recall`.
        let stale_json = record
            .to_json()
            .unwrap()
            .replace(CALIBRATION_TAG, "ane-ffn-calibration-v0");
        fs::write(&path, stale_json).unwrap();
        assert!(matches!(
            cache.load(&fp),
            Err(CalibrationError::InvalidCache(_))
        ));
        assert_eq!(cache.recall(&fp), None);

        // Negative control: tampered fingerprint inside the file at `fp`'s key.
        let mut wrong_fp_record = record.clone();
        wrong_fp_record.fingerprint.os_build = "26Z000".into();
        fs::write(&path, wrong_fp_record.to_json().unwrap()).unwrap();
        assert!(matches!(
            cache.load(&fp),
            Err(CalibrationError::InvalidCache(_))
        ));
        assert_eq!(cache.recall(&fp), None);

        // Clean up temp directory.
        cache.forget(&fp).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
