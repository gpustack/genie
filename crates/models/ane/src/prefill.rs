//! The Neural Engine lane of a prefill block's dense feed-forward.
//!
//! One lane serves one shape of model: a share of the intermediate channels,
//! in whole blocks of 512, runs on the ANE as one W8A8 program whose weights
//! the GPU requantizes from the model's own affine 4-bit rows one layer
//! ahead, into double-buffered IOSurfaces, and whose activations the GPU
//! rotates and quantizes per token into the same kind of surface. A shared
//! Metal event orders each layer's evaluation between the GPU's packing of
//! its inputs and the join that adds the ANE's partial down projection onto
//! the GPU's own.
//!
//! The lane's life is a four-state machine: `Unavailable` until
//! [`AnePrefillLane::install`] built, loaded and verified it; `Ready` while
//! it serves; `Released` while unloaded from ANE memory during idle periods
//! (keeping its compiled artifact ready for fast [`AnePrefillLane::restore`]
//! without paying a cold compile again); and `Retired` from the first failure
//! (including any unload or reload error), for the life of the process, with
//! the reason kept. A retired lane serves nothing, and its caller runs the
//! GPU alone, which every later command runs too.
//!
//! # Numerics
//!
//! Every int8 value on both sides is quantized against [`INT8_PEAK`] and
//! dequantized by `1 / INT8_UNIT`, with the two equal, so a scale and its
//! dequantization cancel exactly. The activation's token scale and the
//! weights' row scales carry the rotated magnitudes back; the join
//! multiplies the intermediate scale and the token scale in fp32. The
//! startup self-check compares the lane's own FFN against the GPU's over the
//! same channels and refuses a relative RMS error above
//! [`MAX_VERIFY_ERROR`] or any non-finite value.
//!
//! The executor states its own sendability for the surfaces and the program
//! its fields hold, whose wrappers carry raw handles the lane's threading
//! shape — one encode order on the engine's execution thread, one worker
//! thread behind the program — keeps on their own sides. The crate's deny
//! stays in force for everything else in this file.

#![allow(unsafe_code)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use metal::ane_ffn::{
    AneFfnError, AneFfnExecutor, AneFfnHost, AneFfnLayerWeights, QuantizedTriple,
};
use metal::identity::GpuFamily;
use metal::nn::{ActivationFormat, Buffer, Device, Encoder};

use crate::calibration::{
    choose_ane_units_with_gain_bounded, fit, nearest_units, predicted_gain_ratio, refit,
    BucketTiming, CalibrationCache, CalibrationFingerprint, CalibrationRecord, ChunkSchedule,
    ChunkTimings, GpuTimingPoint, ShareTiming, DEFAULT_MIN_GAIN, HIGH_SHARE, LOW_SHARE,
};
use crate::hadamard::{rotation_signs, INT8_PEAK, INT8_UNIT, SIGN_COUNT};
use crate::mil_text::{
    function_name, function_rows, program_text_with_options, shape_of, surface_bytes, AneFfnShape,
    BuildError, Element, EmitOptions, MAX_ROWS, MIN_ROWS,
};
use crate::private::handoff::{Handoff, HandoffError};
pub use crate::private::program::RELOAD_LIMIT;
use crate::private::program::{Limits, Program};
use crate::private::surface::Surface;
/// The share of the intermediate's units the lane takes when the caller did
/// not name one and calibration is bypassed: a fifth of the units.
#[cfg(test)]
const DEFAULT_SHARE_DIVISOR: usize = 5;

/// Fallback share for 27B-class shapes (`>= 34` units) if calibration is
/// bypassed manually.
pub const APPLE9_DEFAULT_SHARE: usize = 8;

/// The most device memory the lane asks for, in bytes (1 GiB).
pub const DEFAULT_MAX_BYTES: u64 = 1 << 30;

/// Minimum remaining UMA headroom (beyond the lane's own planned bytes)
/// required to admit ANE prefill surfaces without risking memory pressure.
pub const DEFAULT_MIN_UMA_RESERVE_BYTES: u64 = 512 << 20;

/// Representative production prefill chunk row count used by startup Roofline
/// calibration (`DEFAULT_ANE_BLOCK_ROWS_LIMIT = 1024`).
const CALIBRATION_PROBE_ROWS: usize = metal::ane_ffn::DEFAULT_ANE_BLOCK_ROWS_LIMIT;

/// Number of pipelined layers measured per calibration burst.
const CALIBRATION_BURST_LAYERS: usize = 6;

/// Number of timed repetitions averaged/medianed per calibration measurement.
const CALIBRATION_TIMED_REPS: usize = 3;

/// The most a relative RMS error may be, over what the lane adds to the
/// GPU's part: int8 alone leaves about 3%, so this leaves room for other
/// models and devices while refusing a function that computes other values.
pub const MAX_VERIFY_ERROR: f64 = 0.10;

/// The bounds of the lane's calls.
///
/// Compile and load get several times the longest cold compile measured;
/// one evaluation's enqueue gets two seconds.
pub const LIMITS: Limits = Limits {
    build: Duration::from_secs(210),
    evaluate: Duration::from_secs(2),
};

/// The bound one command's evaluations wait under after its buffer has
/// completed.
const HANDOFF_BOUND: Duration = Duration::from_secs(2);

/// Why the lane could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallError(pub String);

impl std::fmt::Display for InstallError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl std::error::Error for InstallError {}

/// The caller's own choices for the lane.
#[derive(Debug, Clone)]
pub struct InstallOptions {
    /// The units of intermediate channels the lane takes, in whole blocks of
    /// 512. `None` runs cached Roofline auto-calibration.
    pub share: Option<usize>,
    /// The most device memory the lane may ask for, in bytes.
    pub maximum_bytes: u64,
    /// Minimum remaining UMA working-set headroom required beyond
    /// `planned_bytes` so ANE surfaces do not crowd active KV/weights.
    pub min_uma_reserve_bytes: u64,
    /// Minimum predicted/measured net latency reduction over pure GPU required
    /// to enable the ANE split (defaults to [`DEFAULT_MIN_GAIN`] = `0.05`).
    pub min_gain: f64,
    /// Optional override for the on-disk calibration cache directory.
    pub cache_dir: Option<PathBuf>,
}

impl Default for InstallOptions {
    fn default() -> Self {
        InstallOptions {
            share: None,
            maximum_bytes: DEFAULT_MAX_BYTES,
            min_uma_reserve_bytes: DEFAULT_MIN_UMA_RESERVE_BYTES,
            min_gain: DEFAULT_MIN_GAIN,
            cache_dir: None,
        }
    }
}

/// Structured startup outcome of attempting to auto-calibrate and install the
/// ANE prefill lane on a dense model.
#[derive(Debug, Clone, PartialEq)]
pub enum AneInstallOutcome {
    /// ANE FFN co-prefill lane installed and verified on `model`.
    Enabled {
        /// Intermediate channel units assigned to the ANE (blocks of 512).
        share_units: usize,
        /// Total intermediate channel units in the model.
        total_units: usize,
        /// Calibrated minimum prefill chunk row count routed to the ANE split.
        min_rows: usize,
        /// Measured or cached net latency reduction over pure GPU (`0.15` = `+15.0%`),
        /// or `None` when selected via explicit `GENIE_ANE_SHARE` / `options.share`.
        predicted_gain: Option<f64>,
        /// Whether the calibration decision came from the on-disk cache.
        from_cache: bool,
        /// Device memory planned for ANE surfaces and row scales (bytes).
        planned_bytes: u64,
        /// Layer-0 startup self-check relative RMS error against pure GPU.
        verify_rms: f64,
        /// Wall-clock milliseconds spent calibrating / loading the lane.
        calibration_ms: f64,
    },
    /// Prefill stays on pure GPU with an explicit, structured reason.
    PureGpu {
        /// Human-readable reason ANE was not enabled.
        reason: String,
        /// Whether the pure-GPU decision came from the on-disk calibration cache.
        from_cache: bool,
        /// Wall-clock milliseconds spent evaluating / loading the decision.
        calibration_ms: f64,
    },
}

impl AneInstallOutcome {
    /// Concise single-line summary matching startup log conventions.
    pub fn summary(&self) -> String {
        match self {
            Self::Enabled {
                share_units,
                total_units,
                min_rows,
                predicted_gain,
                from_cache,
                planned_bytes,
                verify_rms,
                calibration_ms,
            } => {
                let pct = 100.0 * (*share_units as f64) / (*total_units).max(1) as f64;
                let gain_str = match predicted_gain {
                    Some(g) => format!("{:+.1}%", g * 100.0),
                    None => "override".to_string(),
                };
                let src = if *from_cache { "cached" } else { "measured" };
                format!(
                    "share={share_units}/{total_units} ({pct:.0}%), min_rows={min_rows}, gain={gain_str}, {src}, {:.1} MiB, rms={verify_rms:.4}, cal={calibration_ms:.0}ms",
                    *planned_bytes as f64 / (1024.0 * 1024.0),
                )
            }
            Self::PureGpu { reason, .. } => format!("reason={reason}"),
        }
    }
}

/// Numeric Apple Silicon GPU family generation (`7` for `Apple7`, `9` for
/// `Apple9`, `10` for `Apple10`, `0` if unknown).
pub fn apple_gpu_family_number(family: Option<GpuFamily>) -> u32 {
    match family {
        Some(GpuFamily::Apple1) => 1,
        Some(GpuFamily::Apple2) => 2,
        Some(GpuFamily::Apple3) => 3,
        Some(GpuFamily::Apple4) => 4,
        Some(GpuFamily::Apple5) => 5,
        Some(GpuFamily::Apple6) => 6,
        Some(GpuFamily::Apple7) => 7,
        Some(GpuFamily::Apple8) => 8,
        Some(GpuFamily::Apple9) => 9,
        Some(GpuFamily::Apple10) => 10,
        _ => 0,
    }
}

/// Validate that `planned_bytes` fits inside both the lane's own byte budget
/// and the host's remaining UMA working-set headroom.
pub fn check_memory_headroom(
    planned_bytes: u64,
    max_lane_bytes: u64,
    uma_headroom_bytes: u64,
    min_uma_reserve_bytes: u64,
) -> Result<(), String> {
    const MIB: f64 = 1024.0 * 1024.0;
    if planned_bytes > max_lane_bytes {
        return Err(format!(
            "lane memory {:.1} MiB exceeds {:.1} MiB budget",
            planned_bytes as f64 / MIB,
            max_lane_bytes as f64 / MIB,
        ));
    }
    let required = planned_bytes.saturating_add(min_uma_reserve_bytes);
    if uma_headroom_bytes < required {
        return Err(format!(
            "tight UMA headroom ({:.1} MiB free < {:.1} MiB required)",
            uma_headroom_bytes as f64 / MIB,
            required as f64 / MIB,
        ));
    }
    Ok(())
}

/// Resolve the on-disk directory holding ANE calibration records.
fn default_calibration_cache_dir() -> Option<PathBuf> {
    metal::cache::resolve_cache_root()
        .ok()
        .map(|root| root.join("ane-calibration"))
        .or_else(|| {
            crate::private::cache_directory()
                .ok()
                .map(|dir| dir.join("calibration"))
        })
}

/// The share the environment names, when it does.
///
/// `GENIE_ANE_SHARE` carries the units out of the intermediate's own units;
/// anything it does not name cleanly keeps the caller's choice.
fn env_share() -> Option<usize> {
    let text = std::env::var_os("GENIE_ANE_SHARE")?;
    let value = text.to_string_lossy().trim().parse::<usize>().ok()?;
    (value > 0).then_some(value)
}

/// One double-buffered set of the lane's int8 weights.
struct WeightSet {
    gate: Vec<Surface>,
    up: Vec<Surface>,
    down: Vec<Surface>,
    gate_scale: Surface,
    up_scale: Surface,
    down_scale: Surface,
}

/// One layer's evaluation completion event value.
#[derive(Debug, Clone, Copy)]
struct PendingJob {
    done: u64,
}

/// The lane's own encode-time state.
#[derive(Default)]
struct Pending {
    /// The jobs of the command being encoded, in encode order.
    jobs: Vec<PendingJob>,
    /// Compact eligible ordinal (`0..E`) most recently staged into its
    /// parity-indexed IOSurface weight set (`sets[ordinal & 1]`).
    last_staged_ordinal: Option<usize>,
}

/// Compact eligible layer ordinals computed once from per-layer `Option` FFN weights.
struct EligibilityMap {
    #[cfg(test)]
    eligible_indices: Vec<usize>,
    layer_to_ordinal: Vec<Option<usize>>,
    next_eligible_from: Vec<Option<usize>>,
}

fn build_eligibility_map<T>(per_layer: &[Option<T>]) -> EligibilityMap {
    let n = per_layer.len();
    #[cfg(test)]
    let mut eligible_indices = Vec::new();
    let mut count = 0usize;
    let mut layer_to_ordinal = Vec::with_capacity(n);
    for (layer_idx, slot) in per_layer.iter().enumerate() {
        if slot.is_some() {
            let ord = count;
            count += 1;
            #[cfg(test)]
            eligible_indices.push(layer_idx);
            #[cfg(not(test))]
            let _ = layer_idx;
            layer_to_ordinal.push(Some(ord));
        } else {
            layer_to_ordinal.push(None);
        }
    }
    let mut next_eligible_from = vec![None; n + 1];
    let mut next = None;
    for idx in (0..n).rev() {
        if let Some(ord) = layer_to_ordinal[idx] {
            next = Some(ord);
        }
        next_eligible_from[idx] = next;
    }
    EligibilityMap {
        #[cfg(test)]
        eligible_indices,
        layer_to_ordinal,
        next_eligible_from,
    }
}

/// The four-state lifecycle of an ANE prefill lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaneState {
    /// Not yet built or unavailable on this host.
    Unavailable,
    /// Compiled, loaded in ANE memory, and ready to serve prefill chunks.
    Ready,
    /// Unloaded from ANE memory while idle; compiled artifact remains cached
    /// and reloads via [`AnePrefillLane::restore`] without recompiling.
    Released,
    /// Permanently retired for the life of the process; GPU runs alone.
    Retired(String),
}

/// Pure state-machine controller governing `Unavailable` / `Ready` /
/// `Released` / `Retired` transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneLifecycle {
    state: LaneState,
}

impl LaneLifecycle {
    /// Create a lifecycle starting in [`LaneState::Unavailable`].
    pub fn unavailable() -> Self {
        Self {
            state: LaneState::Unavailable,
        }
    }

    /// Create a lifecycle starting in [`LaneState::Ready`].
    pub fn ready() -> Self {
        Self {
            state: LaneState::Ready,
        }
    }

    /// Current lifecycle state.
    pub fn state(&self) -> &LaneState {
        &self.state
    }

    /// Whether the lane is currently loaded and ready to serve.
    pub fn is_ready(&self) -> bool {
        matches!(self.state, LaneState::Ready)
    }

    /// Whether the lane is currently unloaded while idle.
    pub fn is_released(&self) -> bool {
        matches!(self.state, LaneState::Released)
    }

    /// Whether the lane is permanently retired.
    pub fn is_retired(&self) -> bool {
        matches!(self.state, LaneState::Retired(_))
    }

    /// First retirement reason, if retired.
    pub fn reason(&self) -> Option<&str> {
        match &self.state {
            LaneState::Retired(reason) => Some(reason.as_str()),
            _ => None,
        }
    }

    /// Transition `Unavailable -> Ready`. Leaves `Retired` untouched.
    pub fn mark_ready(&mut self) {
        if matches!(self.state, LaneState::Unavailable) {
            self.state = LaneState::Ready;
        }
    }

    /// Permanently retire with `reason`, preserving the first reason once
    /// already retired.
    pub fn retire(&mut self, reason: impl Into<String>) {
        if !self.is_retired() {
            self.state = LaneState::Retired(reason.into());
        }
    }

    /// Transition `Ready -> Released` by running `unload`.
    ///
    /// Refuses while `in_flight` is true without modifying state or calling
    /// `unload`. Returns `Ok(false)` as a no-op if already `Released`,
    /// `Unavailable`, or `Retired`. Any `unload` error permanently retires the
    /// lane and returns `Err(reason)`.
    pub fn release_with(
        &mut self,
        in_flight: bool,
        unload: impl FnOnce() -> Result<(), String>,
    ) -> Result<bool, String> {
        if in_flight {
            return Err("ANE prefill lane released while a command is in flight".into());
        }
        match &self.state {
            LaneState::Ready => match unload() {
                Ok(()) => {
                    self.state = LaneState::Released;
                    Ok(true)
                }
                Err(error) => {
                    let reason = format!("its program did not unload: {error}");
                    self.state = LaneState::Retired(reason.clone());
                    Err(reason)
                }
            },
            LaneState::Unavailable | LaneState::Released | LaneState::Retired(_) => Ok(false),
        }
    }

    /// Transition `Released -> Ready` by running `load`.
    ///
    /// Returns `Ok(false)` as a no-op if already `Ready`, `Unavailable`, or
    /// `Retired` (`Retired` always stays `Retired`). Any `load` error
    /// permanently retires the lane and returns `Err(reason)`.
    pub fn restore_with(
        &mut self,
        load: impl FnOnce() -> Result<(), String>,
    ) -> Result<bool, String> {
        match &self.state {
            LaneState::Released => match load() {
                Ok(()) => {
                    self.state = LaneState::Ready;
                    Ok(true)
                }
                Err(error) => {
                    let reason = format!("its program did not load again: {error}");
                    self.state = LaneState::Retired(reason.clone());
                    Err(reason)
                }
            },
            LaneState::Ready | LaneState::Unavailable | LaneState::Retired(_) => Ok(false),
        }
    }
}

/// The lane, from `Ready` through idle `Released` to `Retired`.
pub struct AnePrefillLane {
    shape: AneFfnShape,
    #[allow(dead_code)]
    layers: usize,
    gpu_channels: usize,
    min_rows: usize,
    planned_bytes: u64,
    /// The signs of the rotation, one f32 per value of a block.
    signs: Buffer,
    /// The join's own status word: nonzero once a partial value or a scale
    /// came back not finite. Reset before each command's encode.
    status: Mutex<Buffer>,
    /// The chunk's rotated rows, fp16, `[rows, hidden]`.
    rotated: Buffer,
    /// The chunk's packed input segments, one surface each.
    inputs: Vec<Surface>,
    /// The chunk's token scales, one surface.
    token_scale: Surface,
    /// The partial down projection and the tokens' intermediate scales, one
    /// surface every function writes and every join reads.
    partial: Surface,
    /// The weights' int8 staging, two sets, one layer ahead.
    sets: [WeightSet; 2],
    /// Each eligible ordinal's three row-scale slices (`0..eligible_weights.len()`),
    /// as the staging kernels read them: gate's, up's, down's.
    row_scale_views: Vec<[Buffer; 3]>,
    /// The compacted eligible `Q4G64` source weights (`len() == E`).
    weights: Vec<AneFfnLayerWeights>,
    /// Maps raw model layer index `0..layers` to compact eligible ordinal `0..E`.
    layer_to_ordinal: Vec<Option<usize>>,
    /// Maps raw model layer index `0..=layers` to the first eligible ordinal at or after it.
    next_eligible_from: Vec<Option<usize>>,
    program: Program,
    /// Each function's binding, over both sets.
    bindings: Vec<[SurfacelessBinding; 2]>,
    /// The rows each function serves, ascending.
    function_rows: Vec<usize>,
    handoff: Handoff,
    encode: Mutex<Pending>,
    lifecycle: Mutex<LaneLifecycle>,
}

/// A binding, as the lane holds it: the binding type already keeps its
/// surfaces alive, so the lane's pair per function is one alias per set.
type SurfacelessBinding = crate::private::program::Binding;

// SAFETY: every object the lane holds is either `Send` by its own type or
// one the lane's threading shape keeps on its own threads; the surfaces are
// shared with the service through the bindings, and the executor's calls run
// on the engine's execution thread in encode order.
unsafe impl Send for AnePrefillLane {}
unsafe impl Sync for AnePrefillLane {}

impl AnePrefillLane {
    /// Auto-calibrate, build, load, self-check, and install the ANE prefill
    /// lane against `model`, returning a structured [`AneInstallOutcome`].
    ///
    /// Decision sequence:
    /// 1. Verify dense `Q4G64` FFN weights and split-compatible geometry.
    /// 2. If `GENIE_ANE_SHARE` or `options.share` is explicitly set, honor
    ///    that share subject to lane budget + UMA headroom + layer-0 verify.
    /// 3. Otherwise recall the hardware+shape+activation-keyed calibration
    ///    record from disk (`< 1 ms` on hit), or run a live Roofline GPU:ANE
    ///    probe (`LOW_SHARE` / `HIGH_SHARE` + knee refit) and per-bucket
    ///    `ChunkSchedule` sweep on miss, caching both positive and negative
    ///    decisions.
    /// 4. Install the lane with its calibrated `min_rows` cutoff only when
    ///    net latency reduction over pure GPU meets `options.min_gain` (5%),
    ///    UMA headroom holds, MIL compiles/loads cleanly, and layer-0 RMS
    ///    self-check passes.
    pub fn install_auto<H: AneFfnHost>(
        model: &mut H,
        options: InstallOptions,
    ) -> AneInstallOutcome {
        let started = Instant::now();
        if let Some(reason) = model.ane_ineligible_reason() {
            return AneInstallOutcome::PureGpu {
                reason: reason.to_string(),
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }
        let (hidden, intermediate) = model.ffn_dimensions();
        let layers = model.layer_count();
        let block_rows_limit = model.prefill_block_rows_limit().clamp(MIN_ROWS, MAX_ROWS);
        let units_total = intermediate / crate::mil_text::CHANNEL_UNIT;
        let per_layer_weights = model.ane_ffn_layer_weights();
        if per_layer_weights.len() != layers {
            return AneInstallOutcome::PureGpu {
                reason: format!(
                    "FFN layer count mismatch ({} weights != {layers} layers)",
                    per_layer_weights.len()
                ),
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }
        let eligibility = build_eligibility_map(&per_layer_weights);
        let weights: Vec<AneFfnLayerWeights> = per_layer_weights.into_iter().flatten().collect();
        if weights.is_empty() {
            return AneInstallOutcome::PureGpu {
                reason: "no Q4G64 FFN layers eligible for ANE prefill".to_string(),
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }
        if let Err(error) = shape_of(hidden, intermediate, 1) {
            return AneInstallOutcome::PureGpu {
                reason: format!("unsupported FFN shape ({error})"),
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let device = model.device();
        let activation_format = model.activation_format();
        let probe_rows = CALIBRATION_PROBE_ROWS.min(block_rows_limit).max(MIN_ROWS);
        let gpu_family = apple_gpu_family_number(device.architecture());
        let emit_options = EmitOptions::for_apple_gpu_family(gpu_family);

        // Explicit manual share override (`GENIE_ANE_SHARE` or `options.share`):
        // skip Roofline search while still enforcing memory budget, UMA headroom,
        // MIL compile/load, and layer-0 numerical self-check.
        if let Some(explicit_units) = env_share().or(options.share) {
            let built = Self::build_lane(
                device,
                weights,
                eligibility.layer_to_ordinal,
                eligibility.next_eligible_from,
                hidden,
                intermediate,
                layers,
                explicit_units,
                function_rows(MAX_ROWS),
                emit_options,
                options.maximum_bytes,
                options.min_uma_reserve_bytes,
                MIN_ROWS,
            );
            return match built {
                Ok(lane) => match verify_against_gpu(&lane, device, hidden) {
                    Ok((verify_rms, _)) => {
                        let planned_bytes = lane.planned_bytes;
                        let min_rows = lane.min_rows;
                        model.install_ane_ffn(Arc::new(lane));
                        AneInstallOutcome::Enabled {
                            share_units: explicit_units,
                            total_units: units_total,
                            min_rows,
                            predicted_gain: None,
                            from_cache: false,
                            planned_bytes,
                            verify_rms,
                            calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                        }
                    }
                    Err(error) => AneInstallOutcome::PureGpu {
                        reason: format!("self-check failed ({error})"),
                        from_cache: false,
                        calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                    },
                },
                Err(error) => AneInstallOutcome::PureGpu {
                    reason: error.0,
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                },
            };
        }

        // Physical Roofline gate: on Apple10 (`HardwareTier::TensorOps`), MXU/planar
        // W*A8 TensorOps (85-105 TFLOPS) with BF16 cross-layer residual fusion outpaces
        // ANE split FFN (~16-19 TFLOPS) and avoids row-major split FFN + IOSurface/snapshot
        // overhead. Return PureGpu immediately before consulting or writing the calibration cache.
        if metal::nn::HardwareTier::from_device(device) == metal::nn::HardwareTier::TensorOps
            && activation_format.uses_w4a8_prefill()
        {
            return AneInstallOutcome::PureGpu {
                reason: "Apple10 W*A8 TensorOps outpaces ANE split FFN".to_string(),
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let fingerprint = CalibrationFingerprint {
            gpu_name: device.name(),
            gpu_family,
            os_build: metal::os::os_build().unwrap_or_else(|_| "unknown".to_string()),
            hidden,
            intermediate,
            quant_bits: 4,
            activation_format: activation_format.to_string(),
        };
        let cache = options
            .cache_dir
            .clone()
            .or_else(default_calibration_cache_dir)
            .map(CalibrationCache::new);

        if let Some(record) = cache.as_ref().and_then(|c| c.recall(&fingerprint)) {
            match record.ane_units {
                None => {
                    let reason =
                        record
                            .decision_reason
                            .unwrap_or_else(|| match record.predicted_gain {
                                Some(g) => format!(
                                    "net gain {:+.1}% < {:.1}% threshold (cached)",
                                    g * 100.0,
                                    options.min_gain * 100.0
                                ),
                                None => format!(
                                    "net gain < {:.1}% threshold (cached)",
                                    options.min_gain * 100.0
                                ),
                            });
                    return AneInstallOutcome::PureGpu {
                        reason,
                        from_cache: true,
                        calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                    };
                }
                Some(cached_units) => {
                    let min_rows = record
                        .minimum_rows
                        .unwrap_or(MIN_ROWS)
                        .clamp(MIN_ROWS, MAX_ROWS);
                    let built = Self::build_lane(
                        device,
                        weights,
                        eligibility.layer_to_ordinal,
                        eligibility.next_eligible_from,
                        hidden,
                        intermediate,
                        layers,
                        cached_units,
                        function_rows(MAX_ROWS),
                        emit_options,
                        options.maximum_bytes,
                        options.min_uma_reserve_bytes,
                        min_rows,
                    );
                    return match built {
                        Ok(lane) => match verify_against_gpu(&lane, device, hidden) {
                            Ok((verify_rms, _)) => {
                                let planned_bytes = lane.planned_bytes;
                                model.install_ane_ffn(Arc::new(lane));
                                AneInstallOutcome::Enabled {
                                    share_units: cached_units,
                                    total_units: units_total,
                                    min_rows,
                                    predicted_gain: record.predicted_gain,
                                    from_cache: true,
                                    planned_bytes,
                                    verify_rms,
                                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                                }
                            }
                            Err(error) => AneInstallOutcome::PureGpu {
                                reason: format!("self-check failed ({error})"),
                                from_cache: true,
                                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                            },
                        },
                        Err(error) => AneInstallOutcome::PureGpu {
                            reason: error.0,
                            from_cache: true,
                            calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                        },
                    };
                }
            }
        }

        // Cache miss: run live hardware Roofline calibration.
        let uma_headroom = device.uma_headroom_bytes();
        let max_feasible_units = (1..units_total)
            .rev()
            .find(|&u| {
                shape_of(hidden, intermediate, u).ok().is_some_and(|s| {
                    let bytes = planned_bytes(&s, hidden, weights.len());
                    check_memory_headroom(
                        bytes,
                        options.maximum_bytes,
                        uma_headroom,
                        options.min_uma_reserve_bytes,
                    )
                    .is_ok()
                })
            })
            .unwrap_or(0);
        if max_feasible_units == 0 {
            let min_shape = shape_of(hidden, intermediate, 1).expect("validated shape");
            let min_bytes = planned_bytes(&min_shape, hidden, weights.len());
            let reason = check_memory_headroom(
                min_bytes,
                options.maximum_bytes,
                uma_headroom,
                options.min_uma_reserve_bytes,
            )
            .err()
            .unwrap_or_else(|| "insufficient UMA memory headroom".to_string());
            return AneInstallOutcome::PureGpu {
                reason,
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let probe_scratch = match GpuFfnProbeScratch::new(
            device,
            MAX_ROWS,
            hidden,
            intermediate,
            activation_format,
        ) {
            Ok(scratch) => scratch,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: format!("calibration scratch failed ({error})"),
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        let gpu_alone_probe_ms = match probe_scratch.measure_gpu_ffn_ms(
            device,
            &weights,
            probe_rows,
            intermediate,
            hidden,
            true,
        ) {
            Ok(ms) => ms,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: format!("GPU baseline probe failed ({error})"),
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        // Choose two distinct feasible shares for the linear Roofline fit.
        let (low_units, high_units) = if max_feasible_units >= 2 {
            let mut hi = nearest_units(HIGH_SHARE, units_total)
                .unwrap_or(max_feasible_units)
                .min(max_feasible_units)
                .max(2);
            let mut lo = nearest_units(LOW_SHARE, units_total)
                .unwrap_or(1)
                .min(hi - 1)
                .max(1);
            if lo >= hi {
                lo = 1;
                hi = max_feasible_units;
            }
            (lo, hi)
        } else {
            (1, 1)
        };

        let chosen_and_model = if low_units == high_units {
            // Only 1 unit fits in memory: probe that single share directly.
            match measure_share_probe(
                device,
                &weights,
                &eligibility.layer_to_ordinal,
                &eligibility.next_eligible_from,
                &probe_scratch,
                hidden,
                intermediate,
                layers,
                low_units,
                probe_rows,
                gpu_alone_probe_ms,
                emit_options,
                options.maximum_bytes,
                options.min_uma_reserve_bytes,
            ) {
                Ok(timing) => {
                    let gain =
                        predicted_gain_ratio(gpu_alone_probe_ms, timing.split_ms).unwrap_or(-1.0);
                    let chosen = (gain >= options.min_gain).then_some(low_units);
                    Ok((chosen, 0.0_f64, gain))
                }
                Err(error) => Err(error),
            }
        } else {
            let low_timing = match measure_share_probe(
                device,
                &weights,
                &eligibility.layer_to_ordinal,
                &eligibility.next_eligible_from,
                &probe_scratch,
                hidden,
                intermediate,
                layers,
                low_units,
                probe_rows,
                gpu_alone_probe_ms,
                emit_options,
                options.maximum_bytes,
                options.min_uma_reserve_bytes,
            ) {
                Ok(t) => t,
                Err(error) => {
                    return AneInstallOutcome::PureGpu {
                        reason: error,
                        from_cache: false,
                        calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                    };
                }
            };
            let high_timing = match measure_share_probe(
                device,
                &weights,
                &eligibility.layer_to_ordinal,
                &eligibility.next_eligible_from,
                &probe_scratch,
                hidden,
                intermediate,
                layers,
                high_units,
                probe_rows,
                gpu_alone_probe_ms,
                emit_options,
                options.maximum_bytes,
                options.min_uma_reserve_bytes,
            ) {
                Ok(t) => t,
                Err(error) => {
                    return AneInstallOutcome::PureGpu {
                        reason: error,
                        from_cache: false,
                        calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                    };
                }
            };

            match fit(&low_timing, &high_timing).and_then(|mut roofline| {
                let mut decision = choose_ane_units_with_gain_bounded(
                    units_total,
                    max_feasible_units,
                    &roofline,
                    gpu_alone_probe_ms,
                    options.min_gain,
                )?;
                // On high-core GPUs where ANE dominates at `LOW_SHARE`, `u` is
                // still 0.0 after the initial two-point fit. Run one knee probe
                // at `decision.best_units` to measure true UMA contention `u`.
                if roofline.u == 0.0
                    && decision.best_units != low_units
                    && decision.best_units != high_units
                {
                    if let Ok(knee) = measure_share_probe(
                        device,
                        &weights,
                        &eligibility.layer_to_ordinal,
                        &eligibility.next_eligible_from,
                        &probe_scratch,
                        hidden,
                        intermediate,
                        layers,
                        decision.best_units,
                        probe_rows,
                        gpu_alone_probe_ms,
                        emit_options,
                        options.maximum_bytes,
                        options.min_uma_reserve_bytes,
                    ) {
                        if let Ok(updated) = refit(roofline, knee.share, knee.split_ms) {
                            roofline = updated;
                            if let Ok(re_decision) = choose_ane_units_with_gain_bounded(
                                units_total,
                                max_feasible_units,
                                &roofline,
                                gpu_alone_probe_ms,
                                options.min_gain,
                            ) {
                                decision = re_decision;
                            }
                        }
                    }
                }
                Ok((decision.chosen_units, roofline.u, decision.predicted_gain))
            }) {
                Ok(triple) => Ok(triple),
                Err(error) => Err(format!("roofline fit failed ({error})")),
            }
        };

        let (chosen_units, contention_u, roofline_gain) = match chosen_and_model {
            Ok(triple) => triple,
            Err(reason) => {
                return AneInstallOutcome::PureGpu {
                    reason,
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        let Some(chosen_units) = chosen_units else {
            let reason = format!(
                "net gain {:+.1}% < {:.1}% threshold",
                roofline_gain * 100.0,
                options.min_gain * 100.0
            );
            let record = CalibrationRecord::new(
                fingerprint,
                None,
                None,
                contention_u,
                0.0,
                None,
                None,
                None,
            )
            .with_gain_and_reason(Some(roofline_gain), Some(reason.clone()));
            if let Some(cache) = &cache {
                let _ = cache.save(&record);
            }
            return AneInstallOutcome::PureGpu {
                reason,
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        };

        // Build and verify the full multi-bucket production lane at `chosen_units`.
        let mut lane = match Self::build_lane(
            device,
            weights.clone(),
            eligibility.layer_to_ordinal,
            eligibility.next_eligible_from,
            hidden,
            intermediate,
            layers,
            chosen_units,
            function_rows(MAX_ROWS),
            emit_options,
            options.maximum_bytes,
            options.min_uma_reserve_bytes,
            MIN_ROWS,
        ) {
            Ok(lane) => lane,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: error.0,
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };
        let verify_rms = match verify_against_gpu(&lane, device, hidden) {
            Ok((rms, _)) => rms,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: format!("self-check failed ({error})"),
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        // Measure per-bucket ChunkSchedule and verify actual net gain on the
        // production chunk size (`probe_rows`).
        let gpu_low_ms = match probe_scratch.measure_gpu_ffn_ms(
            device,
            &weights,
            MIN_ROWS,
            intermediate,
            hidden,
            true,
        ) {
            Ok(ms) => ms,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: format!("GPU 512-row baseline failed ({error})"),
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };
        let gpu_high_ms = match probe_scratch.measure_gpu_ffn_ms(
            device,
            &weights,
            MAX_ROWS,
            intermediate,
            hidden,
            true,
        ) {
            Ok(ms) => ms,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: format!("GPU 2048-row baseline failed ({error})"),
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        let mut bucket_timings = Vec::with_capacity(lane.function_rows.len());
        let mut prev_bucket = 0usize;
        let mut split_at_probe_rows_ms = None;
        for &bucket_rows in &lane.function_rows {
            let split_ms =
                match measure_lane_split_ms(device, &lane, &probe_scratch, bucket_rows, hidden) {
                    Ok(ms) => ms,
                    Err(error) => {
                        return AneInstallOutcome::PureGpu {
                            reason: format!("bucket {bucket_rows} calibration failed ({error})"),
                            from_cache: false,
                            calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                        };
                    }
                };
            if bucket_rows == probe_rows {
                split_at_probe_rows_ms = Some(split_ms);
            }
            let least_rows = if prev_bucket == 0 {
                bucket_rows
            } else {
                prev_bucket + 1
            };
            bucket_timings.push(BucketTiming {
                least_rows,
                bucket_rows,
                split_ms,
            });
            prev_bucket = bucket_rows;
        }

        let gpu_low = GpuTimingPoint {
            rows: MIN_ROWS,
            ms: gpu_low_ms,
        };
        let gpu_high = GpuTimingPoint {
            rows: MAX_ROWS,
            ms: gpu_high_ms,
        };
        let schedule = match ChunkSchedule::from_timings(&ChunkTimings {
            gpu_low,
            gpu_high,
            buckets: bucket_timings,
        }) {
            Ok(schedule) => schedule,
            Err(error) => {
                return AneInstallOutcome::PureGpu {
                    reason: format!("chunk schedule failed ({error})"),
                    from_cache: false,
                    calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        };

        let actual_gain = split_at_probe_rows_ms
            .and_then(|s| predicted_gain_ratio(gpu_alone_probe_ms, s))
            .unwrap_or(roofline_gain);
        let min_rows_opt = schedule.minimum_rows.filter(|&m| m <= block_rows_limit);
        let Some(min_rows) = min_rows_opt else {
            let reason = format!(
                "no eligible chunk <= {block_rows_limit} rows (gain {:+.1}%)",
                actual_gain * 100.0
            );
            let record = CalibrationRecord::new(
                fingerprint,
                None,
                None,
                contention_u,
                0.0,
                Some(gpu_low),
                Some(gpu_high),
                Some(schedule),
            )
            .with_gain_and_reason(Some(actual_gain), Some(reason.clone()));
            if let Some(cache) = &cache {
                let _ = cache.save(&record);
            }
            return AneInstallOutcome::PureGpu {
                reason,
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        };

        if actual_gain < options.min_gain {
            let reason = format!(
                "net gain {:+.1}% < {:.1}% threshold",
                actual_gain * 100.0,
                options.min_gain * 100.0
            );
            let record = CalibrationRecord::new(
                fingerprint,
                None,
                None,
                contention_u,
                0.0,
                Some(gpu_low),
                Some(gpu_high),
                Some(schedule),
            )
            .with_gain_and_reason(Some(actual_gain), Some(reason.clone()));
            if let Some(cache) = &cache {
                let _ = cache.save(&record);
            }
            return AneInstallOutcome::PureGpu {
                reason,
                from_cache: false,
                calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let record = CalibrationRecord::new(
            fingerprint,
            Some(chosen_units),
            None,
            contention_u,
            0.0,
            Some(gpu_low),
            Some(gpu_high),
            Some(schedule),
        )
        .with_gain_and_reason(Some(actual_gain), None);
        if let Some(cache) = &cache {
            let _ = cache.save(&record);
        }

        lane.min_rows = min_rows.clamp(MIN_ROWS, MAX_ROWS);
        let planned_bytes = lane.planned_bytes;
        let final_min_rows = lane.min_rows;
        model.install_ane_ffn(Arc::new(lane));
        AneInstallOutcome::Enabled {
            share_units: chosen_units,
            total_units: units_total,
            min_rows: final_min_rows,
            predicted_gain: Some(actual_gain),
            from_cache: false,
            planned_bytes,
            verify_rms,
            calibration_ms: started.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Build, load and verify the lane against `model`, and install it.
    ///
    /// Returns one line of what was installed, for the caller's log. Every
    /// refusal is the lane's own: a shape it cannot take, a service that
    /// will not answer, a self-check that missed its bound, or calibration
    /// deciding pure GPU is faster.
    pub fn install<H: AneFfnHost>(
        model: &mut H,
        options: InstallOptions,
    ) -> Result<String, InstallError> {
        match Self::install_auto(model, options) {
            outcome @ AneInstallOutcome::Enabled { .. } => Ok(outcome.summary()),
            AneInstallOutcome::PureGpu { reason, .. } => Err(InstallError(reason)),
        }
    }

    /// Allocate surfaces, compute row scales, compile/load the MIL program for
    /// `buckets`, and bind every procedure over both double-buffered weight sets.
    #[allow(clippy::too_many_arguments)]
    fn build_lane(
        device: &Device,
        weights: Vec<AneFfnLayerWeights>,
        layer_to_ordinal: Vec<Option<usize>>,
        next_eligible_from: Vec<Option<usize>>,
        hidden: usize,
        intermediate: usize,
        layers: usize,
        units: usize,
        buckets: Vec<usize>,
        emit_options: EmitOptions,
        maximum_bytes: u64,
        min_uma_reserve_bytes: u64,
        min_rows: usize,
    ) -> Result<Self, InstallError> {
        let shape = shape_of(hidden, intermediate, units)
            .map_err(|error: BuildError| InstallError(error.to_string()))?;
        let planned_bytes = planned_bytes(&shape, hidden, weights.len());
        check_memory_headroom(
            planned_bytes,
            maximum_bytes,
            device.uma_headroom_bytes(),
            min_uma_reserve_bytes,
        )
        .map_err(InstallError)?;
        let signs = device
            .buffer_from_bytes(&f32_bytes(&rotation_signs()))
            .map_err(|error| InstallError(format!("the signs buffer did not upload: {error}")))?;
        let status = device
            .buffer(4)
            .map_err(|error| InstallError(format!("the status buffer did not upload: {error}")))?;
        let rotated = device
            .buffer(MAX_ROWS * hidden * 2)
            .map_err(|error| InstallError(format!("the rotated rows did not upload: {error}")))?;
        let surface = |rows: usize, width: usize, element: Element| {
            Surface::create(device, rows, width, element)
                .map_err(|error| InstallError(format!("a surface did not create: {error}")))
        };
        let inputs = shape
            .input_segments
            .iter()
            .map(|width| surface(*width, MAX_ROWS, Element::Int8))
            .collect::<Result<Vec<Surface>, InstallError>>()?;
        let token_scale = surface(1, MAX_ROWS, Element::Float16)?;
        let partial = surface(hidden + 1, MAX_ROWS, Element::Float16)?;
        let make_set = || -> Result<WeightSet, InstallError> {
            let segment_surfaces =
                |widths: &[usize], rows: usize| -> Result<Vec<Surface>, InstallError> {
                    widths
                        .iter()
                        .map(|width| surface(rows, *width, Element::Int8))
                        .collect()
                };
            Ok(WeightSet {
                gate: segment_surfaces(&shape.input_segments, shape.ane)?,
                up: segment_surfaces(&shape.input_segments, shape.ane)?,
                down: segment_surfaces(&shape.down_segments, hidden)?,
                gate_scale: surface(shape.ane, 1, Element::Float16)?,
                up_scale: surface(shape.ane, 1, Element::Float16)?,
                down_scale: surface(hidden, 1, Element::Float16)?,
            })
        };
        let sets = [make_set()?, make_set()?];
        let row_scales_bytes = weights.len() * (2 * shape.ane + hidden) * 2;
        let row_scales = device
            .buffer(row_scales_bytes)
            .map_err(|error| InstallError(format!("the row scales did not upload: {error}")))?;
        let mut row_scale_views = Vec::with_capacity(weights.len());
        for layer in 0..weights.len() {
            let mut slots = Vec::with_capacity(3);
            for (slot, rows) in [(0usize, shape.ane), (1usize, shape.ane), (2usize, hidden)] {
                let offset = row_scale_offset(layer, slot, shape.ane, hidden);
                slots.push(
                    device
                        .buffer_view(&row_scales, offset, rows * 2)
                        .map_err(|error| {
                            InstallError(format!("a row-scale slice did not make: {error}"))
                        })?,
                );
            }
            let [gate, up, down]: [Buffer; 3] = slots
                .try_into()
                .map_err(|_| InstallError("three row-scale slices per layer".into()))?;
            row_scale_views.push([gate, up, down]);
        }
        {
            let encoder = device
                .encode()
                .map_err(|error| InstallError(format!("an encoder did not open: {error}")))?;
            for (layer, layer_weights) in weights.iter().enumerate() {
                encode_row_scales(
                    &encoder,
                    &signs,
                    &row_scale_views[layer],
                    &layer_weights.gate,
                    &layer_weights.up,
                    &layer_weights.down,
                    shape.intermediate - shape.ane,
                    shape.ane,
                    hidden,
                )
                .map_err(InstallError)?;
            }
            encoder.finish().map_err(|error| {
                InstallError(format!("the row scales did not compute: {error}"))
            })?;
        }
        let mil = program_text_with_options(&shape, &buckets, partial.stride_bytes(), emit_options);
        let blob = crate::mil_text::constant_blob(shape.ane, &rotation_signs());
        let program = Program::build(&mil, &blob, LIMITS)
            .map_err(|error| InstallError(format!("MIL compile/load failed: {error}")))?;
        let event = device
            .new_shared_event()
            .map_err(|error| InstallError(format!("the shared event did not create: {error}")))?;
        let handoff = Handoff::new(event, HANDOFF_BOUND);
        let mut bindings = Vec::with_capacity(buckets.len());
        for rows in &buckets {
            let function = program
                .procedure(&function_name(shape.ane, *rows))
                .map_err(InstallError)?;
            let names = program.inputs(function).to_vec();
            let mut per_set = Vec::with_capacity(2);
            for set in &sets {
                let mut surfaces = Vec::with_capacity(names.len());
                for name in &names {
                    let found = input_surface(&shape, &inputs, &token_scale, set, name);
                    let Some(found) = found else {
                        return Err(InstallError(format!(
                            "the program names an input the lane does not hold: {name}"
                        )));
                    };
                    surfaces.push(found);
                }
                let binding = program
                    .bind(function, &surfaces, &partial)
                    .map_err(InstallError)?;
                per_set.push(binding);
            }
            let [first, second]: [crate::private::program::Binding; 2] = per_set
                .try_into()
                .map_err(|_| InstallError("two sets bound".into()))?;
            bindings.push([first, second]);
        }
        Ok(AnePrefillLane {
            gpu_channels: shape.intermediate - shape.ane,
            min_rows: min_rows.clamp(MIN_ROWS, MAX_ROWS),
            shape,
            layers,
            planned_bytes,
            signs,
            status: Mutex::new(status),
            rotated,
            inputs,
            token_scale,
            partial,
            sets,
            row_scale_views,
            weights,
            layer_to_ordinal,
            next_eligible_from,
            program,
            bindings,
            function_rows: buckets,
            handoff,
            encode: Mutex::new(Pending::default()),
            lifecycle: Mutex::new(LaneLifecycle::ready()),
        })
    }

    /// Current lifecycle state of the lane.
    pub fn state(&self) -> LaneState {
        self.lifecycle
            .lock()
            .expect("the lane's lock holds")
            .state()
            .clone()
    }

    /// Unload the compiled ANE program from ANE memory while idle (`~3-4 ms`),
    /// keeping the compiled artifact ready for fast [`AnePrefillLane::restore`].
    ///
    /// Returns `Ok(true)` if the lane transitioned `Ready -> Released`,
    /// `Ok(false)` if it was already `Released`, `Unavailable`, or `Retired`,
    /// and `Err(reason)` if a command is still in flight or unload failed
    /// (retiring the lane cleanly to GPU-only fallback on unload error).
    pub fn release(&self) -> Result<bool, String> {
        let in_flight = {
            let pending = self.encode.lock().expect("the lane's lock holds");
            !pending.jobs.is_empty() || !self.handoff.is_idle()
        };
        let outcome = {
            let mut lifecycle = self.lifecycle.lock().expect("the lane's lock holds");
            lifecycle.release_with(in_flight, || self.program.release(RELOAD_LIMIT))
        };
        if let Err(ref reason) = outcome {
            if !in_flight {
                self.handoff.retire(reason.clone());
            }
        }
        outcome
    }

    /// Reload an idle-released ANE program (`~50-150 ms` under [`RELOAD_LIMIT`])
    /// without triggering a cold recompile.
    ///
    /// Returns `Ok(true)` if the lane transitioned `Released -> Ready`,
    /// `Ok(false)` if already `Ready`, `Unavailable`, or `Retired`, and
    /// `Err(reason)` if reload failed (permanently retiring the lane to
    /// GPU-only fallback).
    pub fn restore(&self) -> Result<bool, String> {
        let outcome = {
            let mut lifecycle = self.lifecycle.lock().expect("the lane's lock holds");
            lifecycle.restore_with(|| self.program.restore(RELOAD_LIMIT))
        };
        if let Err(ref reason) = outcome {
            self.handoff.retire(reason.clone());
        }
        outcome
    }

    /// The lane's own state, for a log.
    fn summary_line(&self) -> String {
        format!(
            "ane-prefill: {}/{} units of intermediate ({:.0}%), functions {}..{} rows, {} bytes on the device",
            self.shape.ane,
            self.shape.intermediate,
            100.0 * self.shape.ane as f64 / self.shape.intermediate as f64,
            self.function_rows.first().copied().unwrap_or(0),
            self.function_rows.last().copied().unwrap_or(0),
            self.planned_bytes,
        )
    }

    /// The function that serves `rows`: the smallest bucket that holds them.
    fn function_of(&self, rows: usize) -> Option<usize> {
        self.function_rows.iter().position(|bucket| *bucket >= rows)
    }

    /// Encode one layer's input work, and allocate its two event values.
    fn encode_layer(
        &self,
        encoder: &Encoder<'_>,
        layer: usize,
        normed: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError> {
        {
            let lifecycle = self.lifecycle.lock().map_err(|_| lock_failure())?;
            if !lifecycle.is_ready() {
                return Err(AneFfnError(format!(
                    "the lane is not ready ({:?})",
                    lifecycle.state()
                )));
            }
        }
        let function = self
            .function_of(rows)
            .ok_or_else(|| AneFfnError(format!("the lane holds no function of {rows} rows")))?;
        let ord = self
            .layer_to_ordinal
            .get(layer)
            .copied()
            .flatten()
            .ok_or_else(|| AneFfnError(format!("layer {layer} is not ANE-eligible")))?;
        let set = ord & 1;
        let mut pending = self.encode.lock().map_err(|_| lock_failure())?;
        if pending.last_staged_ordinal.is_none() {
            // Stage the first eligible layer encountered in the block (even when
            // layer 0 was non-Q4G64 and skipped) into its compact parity set.
            self.stage_ordinal(encoder, ord)
                .map_err(|error| AneFfnError(error.0))?;
            pending.last_staged_ordinal = Some(ord);
        }
        // The layer's inputs, rotated and packed, then the event's rise: the
        // GPU's dispatches before the signal are the evaluation's inputs.
        metal::ane_ffn::encode_rotate(
            encoder,
            normed,
            &self.signs,
            &self.rotated,
            self.token_scale.buffer(),
            self.shape.hidden,
            rows,
        )
        .map_err(|error| AneFfnError(format!("the rotation did not encode: {error}")))?;
        let mut channel = 0;
        for (index, width) in self.shape.input_segments.iter().enumerate() {
            metal::ane_ffn::encode_pack(
                encoder,
                &self.rotated,
                self.inputs[index].buffer(),
                self.shape.hidden,
                channel,
                self.inputs[index].stride_bytes(),
                rows,
                *width,
            )
            .map_err(|error| AneFfnError(format!("the pack did not encode: {error}")))?;
            channel += width;
        }
        let ready = self.handoff.next();
        let done = self.handoff.next();
        // Commit the pre-signal command buffer with `ready` and immediately
        // enqueue the non-blocking ANE evaluation so the ANE starts executing
        // as soon as `pack` completes while the GPU runs the parallel FFN slice
        // and next-layer staging in the newly opened command buffer.
        encoder
            .signal_event(self.handoff.event().as_ref(), ready)
            .map_err(|error| AneFfnError(format!("the event did not signal: {error}")))?;
        if let Err(error) = self.program.enqueue(
            &self.bindings[function][set],
            &self.handoff,
            ready,
            done,
            LIMITS,
        ) {
            self.retire_once(&error);
            return Err(AneFfnError(error));
        }
        pending.jobs.push(PendingJob { done });
        Ok(())
    }

    /// Stage the next eligible layer at or after `next` into its compact-ordinal
    /// double-buffer weight set, skipping redundant calls to the same ordinal.
    fn stage_weights(&self, encoder: &Encoder<'_>, next: usize) -> Result<(), AneFfnError> {
        let Some(next_ord) = self.next_eligible_from.get(next).copied().flatten() else {
            return Ok(());
        };
        let mut pending = self.encode.lock().map_err(|_| lock_failure())?;
        if pending.last_staged_ordinal == Some(next_ord) {
            return Ok(());
        }
        self.stage_ordinal(encoder, next_ord)?;
        pending.last_staged_ordinal = Some(next_ord);
        Ok(())
    }

    /// Stage compact eligible ordinal `ord`'s int8 weights into `sets[ord & 1]`.
    fn stage_ordinal(&self, encoder: &Encoder<'_>, ord: usize) -> Result<(), AneFfnError> {
        let Some(weights) = self.weights.get(ord) else {
            return Ok(());
        };
        let set = &self.sets[ord & 1];
        let gpu = self.gpu_channels;
        for (index, width) in self.shape.input_segments.iter().enumerate() {
            let offset: usize = self.shape.input_segments[..index].iter().sum();
            // Gate's slice of the layer's row scales is 0 and up's is 1: one
            // `ane` block each, then down's `hidden`.
            for (slot, matrix, surfaces, scale) in [
                (0usize, &weights.gate, &set.gate, &set.gate_scale),
                (1usize, &weights.up, &set.up, &set.up_scale),
            ] {
                encode_stage_segment(
                    encoder,
                    &self.signs,
                    &self.row_scale_views[ord][slot],
                    ord,
                    matrix,
                    surfaces[index].buffer(),
                    scale.buffer(),
                    StageSegment {
                        source_row: gpu,
                        source_input: offset,
                        width: *width,
                        rows: self.shape.ane,
                        rotation: metal::ane_ffn::Rotation::Inputs,
                        output_stride: surfaces[index].stride_bytes(),
                        scale_stride: scale.stride_bytes() / 2,
                    },
                )
                .map_err(AneFfnError)?;
            }
        }
        let mut input = self.shape.intermediate - self.shape.ane;
        for (index, width) in self.shape.down_segments.iter().enumerate() {
            // The ANE's inputs are the trailing channels: segment i covers
            // the columns below the segments after it, in ascending order.
            encode_stage_segment(
                encoder,
                &self.signs,
                &self.row_scale_views[ord][2],
                ord,
                &weights.down,
                set.down[index].buffer(),
                set.down_scale.buffer(),
                StageSegment {
                    source_row: 0,
                    source_input: input,
                    width: *width,
                    rows: self.shape.hidden,
                    rotation: metal::ane_ffn::Rotation::Intermediate,
                    output_stride: set.down[index].stride_bytes(),
                    scale_stride: set.down_scale.stride_bytes() / 2,
                },
            )
            .map_err(AneFfnError)?;
            input += width;
        }
        Ok(())
    }

    /// Retire the lane with `reason`, once.
    fn retire_once(&self, reason: &str) {
        {
            let mut lifecycle = self.lifecycle.lock().expect("the lane's lock holds");
            lifecycle.retire(reason);
        }
        self.handoff.retire(reason.to_string());
    }
}

/// The default share of `units_total`: `APPLE9_DEFAULT_SHARE` on 27B-class
/// shapes (`>= 34` units), a fifth otherwise.
#[cfg(test)]
fn default_share(units_total: usize) -> usize {
    if units_total >= 34 {
        APPLE9_DEFAULT_SHARE
    } else {
        (units_total / DEFAULT_SHARE_DIVISOR).max(1)
    }
}

/// Reusable GPU scratch buffers for startup Roofline calibration probes.
struct GpuFfnProbeScratch {
    activation_format: ActivationFormat,
    normed: Buffer,
    half_act: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    out: Buffer,
    w4a8_codes: Option<Buffer>,
    w4a8_scales: Option<Buffer>,
}

impl GpuFfnProbeScratch {
    fn new(
        device: &Device,
        max_rows: usize,
        hidden: usize,
        intermediate: usize,
        activation_format: ActivationFormat,
    ) -> Result<Self, String> {
        let padded_rows = metal::nn::q4_tensor_padded_rows(max_rows).max(max_rows);
        let max_width = hidden.max(intermediate);
        let normed = device
            .buffer(max_rows * hidden * 4)
            .map_err(|e| format!("normed scratch: {e}"))?;
        fill_pseudo_random(&normed, max_rows * hidden)?;
        let half_act = device
            .buffer(padded_rows * max_width * 2)
            .map_err(|e| format!("half_act scratch: {e}"))?;
        let gate = device
            .buffer(max_rows * intermediate * 4)
            .map_err(|e| format!("gate scratch: {e}"))?;
        let up = device
            .buffer(max_rows * intermediate * 4)
            .map_err(|e| format!("up scratch: {e}"))?;
        let act = device
            .buffer(max_rows * intermediate * 4)
            .map_err(|e| format!("act scratch: {e}"))?;
        let out = device
            .buffer(max_rows * hidden * 4)
            .map_err(|e| format!("out scratch: {e}"))?;
        let (w4a8_codes, w4a8_scales) =
            if activation_format.uses_w4a8_prefill() && device.supports_w4a8_tensor_matmul() {
                let codes = device
                    .buffer(padded_rows * max_width)
                    .map_err(|e| format!("w4a8 codes scratch: {e}"))?;
                let scales = device
                    .buffer(padded_rows * (max_width / 64) * 8)
                    .map_err(|e| format!("w4a8 scales scratch: {e}"))?;
                (Some(codes), Some(scales))
            } else {
                (None, None)
            };
        Ok(Self {
            activation_format,
            normed,
            half_act,
            gate,
            up,
            act,
            out,
            w4a8_codes,
            w4a8_scales,
        })
    }

    /// Encode one GPU FFN slice (`gpu_channels` leading intermediate channels)
    /// using the exact kernel path matching `self.activation_format` and
    /// `device` capabilities.
    #[allow(clippy::too_many_arguments)]
    fn encode_gpu_ffn(
        &self,
        encoder: &Encoder<'_>,
        weights: &AneFfnLayerWeights,
        rows: usize,
        gpu_channels: usize,
        hidden: usize,
        is_full_pure_gpu: bool,
    ) -> Result<(), String> {
        let use_w4a8 = self.activation_format.uses_w4a8_prefill()
            && encoder.supports_w4a8_tensor_matmul()
            && self.w4a8_codes.is_some()
            && self.w4a8_scales.is_some();
        if use_w4a8 {
            let codes = self.w4a8_codes.as_ref().expect("w4a8 codes");
            let scales = self.w4a8_scales.as_ref().expect("w4a8 scales");
            let gate_shape =
                metal::nn::TensorMatmulShape::new(rows, gpu_channels, weights.gate.input)
                    .map_err(|e| e.to_string())?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, gpu_channels, weights.up.input)
                .map_err(|e| e.to_string())?;
            let down_shape = metal::nn::TensorMatmulShape::new_with_weight_in(
                rows,
                hidden,
                gpu_channels,
                weights.down.input,
            )
            .map_err(|e| e.to_string())?;
            let i8_act = metal::nn::encode_f32_to_i8_g64_into(
                encoder,
                rows,
                weights.gate.input,
                &self.normed,
                codes,
                scales,
            )
            .map_err(|e| e.to_string())?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                encoder,
                gate_shape,
                i8_act.codes(),
                i8_act.scales(),
                &weights.gate.packed,
                &weights.gate.scales,
                &weights.gate.biases,
                &self.gate,
            )
            .map_err(|e| e.to_string())?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                encoder,
                up_shape,
                i8_act.codes(),
                i8_act.scales(),
                &weights.up.packed,
                &weights.up.scales,
                &weights.up.biases,
                &self.up,
            )
            .map_err(|e| e.to_string())?;
            metal::nn::encode_swiglu_bf16_to_i8_g64(
                encoder,
                rows,
                gpu_channels,
                &self.gate,
                &self.up,
                codes,
                scales,
            )
            .map_err(|e| e.to_string())?;
            let down_i8_act =
                metal::nn::W4A8Int8Act::new(codes.clone(), scales.clone(), rows, gpu_channels)
                    .map_err(|e| e.to_string())?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                down_shape,
                down_i8_act.codes(),
                down_i8_act.scales(),
                &weights.down.packed,
                &weights.down.scales,
                &weights.down.biases,
                &self.out,
            )
            .map_err(|e| e.to_string())?;
            return Ok(());
        }

        if encoder.supports_tensor_matmul() {
            let gate_shape =
                metal::nn::TensorMatmulShape::new(rows, gpu_channels, weights.gate.input)
                    .map_err(|e| e.to_string())?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, gpu_channels, weights.up.input)
                .map_err(|e| e.to_string())?;
            let down_shape = metal::nn::TensorMatmulShape::new_with_weight_in(
                rows,
                hidden,
                gpu_channels,
                weights.down.input,
            )
            .map_err(|e| e.to_string())?;
            if is_full_pure_gpu && self.activation_format.uses_bf16_prefill() {
                let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
                let half_act = metal::nn::encode_f32_to_f16_into(
                    encoder,
                    &self.normed,
                    &self.half_act,
                    rows,
                    weights.gate.input,
                )
                .map_err(|e| e.to_string())?;
                let padded_half = half_act
                    .require_zero_padded_rows(padded_rows)
                    .map_err(|e| e.to_string())?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    gate_shape,
                    padded_half,
                    &weights.gate.packed,
                    &weights.gate.scales,
                    &weights.gate.biases,
                    &self.gate,
                )
                .map_err(|e| e.to_string())?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    up_shape,
                    padded_half,
                    &weights.up.packed,
                    &weights.up.scales,
                    &weights.up.biases,
                    &self.up,
                )
                .map_err(|e| e.to_string())?;
                metal::nn::encode_swiglu_f32_to_f16(
                    encoder,
                    rows,
                    gpu_channels,
                    padded_rows,
                    &self.gate,
                    &self.up,
                    &self.half_act,
                )
                .map_err(|e| e.to_string())?;
                let down_half_act = metal::nn::RawF16Act::new(
                    self.half_act.clone(),
                    rows,
                    padded_rows,
                    gpu_channels,
                )
                .map_err(|e| e.to_string())?;
                let down_padded_half = down_half_act
                    .require_zero_padded_rows(padded_rows)
                    .map_err(|e| e.to_string())?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    down_shape,
                    down_padded_half,
                    &weights.down.packed,
                    &weights.down.scales,
                    &weights.down.biases,
                    &self.out,
                )
                .map_err(|e| e.to_string())?;
            } else {
                metal::nn::encode_q4_matmul_tensor(
                    encoder,
                    gate_shape,
                    &self.normed,
                    &self.half_act,
                    &weights.gate.packed,
                    &weights.gate.scales,
                    &weights.gate.biases,
                    &self.gate,
                )
                .map_err(|e| e.to_string())?;
                metal::nn::encode_q4_matmul_tensor(
                    encoder,
                    up_shape,
                    &self.normed,
                    &self.half_act,
                    &weights.up.packed,
                    &weights.up.scales,
                    &weights.up.biases,
                    &self.up,
                )
                .map_err(|e| e.to_string())?;
                encoder.bind(0, &self.gate);
                encoder.bind(1, &self.up);
                encoder.bind(2, &self.act);
                encoder
                    .dispatch("swiglu_mul", rows * gpu_channels, 1, 1)
                    .map_err(|e| e.to_string())?;
                metal::nn::encode_q4_matmul_tensor(
                    encoder,
                    down_shape,
                    &self.act,
                    &self.half_act,
                    &weights.down.packed,
                    &weights.down.scales,
                    &weights.down.biases,
                    &self.out,
                )
                .map_err(|e| e.to_string())?;
            }
            return Ok(());
        }

        if encoder.supports_half_mma() {
            let gate_shape =
                metal::nn::HalfMmaMatmulShape::new(rows, gpu_channels, weights.gate.input)
                    .map_err(|e| e.to_string())?;
            let up_shape = metal::nn::HalfMmaMatmulShape::new(rows, gpu_channels, weights.up.input)
                .map_err(|e| e.to_string())?;
            metal::nn::encode_q4_matmul_mma_half(
                encoder,
                gate_shape,
                &self.normed,
                &weights.gate.packed,
                &weights.gate.scales,
                &weights.gate.biases,
                &self.gate,
            )
            .map_err(|e| e.to_string())?;
            metal::nn::encode_q4_matmul_mma_half(
                encoder,
                up_shape,
                &self.normed,
                &weights.up.packed,
                &weights.up.scales,
                &weights.up.biases,
                &self.up,
            )
            .map_err(|e| e.to_string())?;
        } else {
            metal::nn::encode_q4_matmul_wide(
                encoder,
                rows,
                gpu_channels,
                weights.gate.input,
                &self.normed,
                &weights.gate.packed,
                &weights.gate.scales,
                &weights.gate.biases,
                &self.gate,
            )
            .map_err(|e| e.to_string())?;
            metal::nn::encode_q4_matmul_wide(
                encoder,
                rows,
                gpu_channels,
                weights.up.input,
                &self.normed,
                &weights.up.packed,
                &weights.up.scales,
                &weights.up.biases,
                &self.up,
            )
            .map_err(|e| e.to_string())?;
        }
        encoder.bind(0, &self.gate);
        encoder.bind(1, &self.up);
        encoder.bind(2, &self.act);
        encoder
            .dispatch("swiglu_mul", rows * gpu_channels, 1, 1)
            .map_err(|e| e.to_string())?;
        if is_full_pure_gpu && gpu_channels == weights.down.input {
            if encoder.supports_half_mma() {
                let down_shape =
                    metal::nn::HalfMmaMatmulShape::new(rows, hidden, weights.down.input)
                        .map_err(|e| e.to_string())?;
                metal::nn::encode_q4_matmul_mma_half(
                    encoder,
                    down_shape,
                    &self.act,
                    &weights.down.packed,
                    &weights.down.scales,
                    &weights.down.biases,
                    &self.out,
                )
                .map_err(|e| e.to_string())?;
            } else {
                metal::nn::encode_q4_matmul_wide(
                    encoder,
                    rows,
                    hidden,
                    weights.down.input,
                    &self.act,
                    &weights.down.packed,
                    &weights.down.scales,
                    &weights.down.biases,
                    &self.out,
                )
                .map_err(|e| e.to_string())?;
            }
        } else {
            metal::ane_ffn::encode_down_gpu(
                encoder,
                &self.act,
                &weights.down.packed,
                &weights.down.scales,
                &weights.down.biases,
                &self.out,
                &metal::ane_ffn::DownParams {
                    tokens: rows as u32,
                    rows_out: hidden as u32,
                    cols: gpu_channels as u32,
                    col_offset: 0,
                    words_per_row: (weights.down.input / 8) as u32,
                    groups_per_row: (weights.down.input / 64) as u32,
                    x_stride: gpu_channels as u32,
                    out_stride: hidden as u32,
                },
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Measure median per-layer GPU FFN latency (milliseconds) over a burst of
    /// `CALIBRATION_BURST_LAYERS` layers.
    fn measure_gpu_ffn_ms(
        &self,
        device: &Device,
        weights: &[AneFfnLayerWeights],
        rows: usize,
        gpu_channels: usize,
        hidden: usize,
        is_full_pure_gpu: bool,
    ) -> Result<f64, String> {
        let burst = CALIBRATION_BURST_LAYERS.min(weights.len()).max(1);
        let run_once = || -> Result<f64, String> {
            let t0 = Instant::now();
            let encoder = device.encode().map_err(|e| e.to_string())?;
            for layer_w in weights.iter().take(burst) {
                self.encode_gpu_ffn(
                    &encoder,
                    layer_w,
                    rows,
                    gpu_channels,
                    hidden,
                    is_full_pure_gpu,
                )?;
            }
            encoder.finish().map_err(|e| e.to_string())?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0 / burst as f64)
        };
        let _ = run_once()?;
        let mut samples = [0.0_f64; CALIBRATION_TIMED_REPS];
        for slot in &mut samples {
            *slot = run_once()?;
        }
        Ok(median_f64(&mut samples))
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

/// Measure median per-layer pipelined GPU+ANE split latency (milliseconds) on
/// an already-loaded [`AnePrefillLane`] at `rows`.
fn measure_lane_split_ms(
    device: &Device,
    lane: &AnePrefillLane,
    scratch: &GpuFfnProbeScratch,
    rows: usize,
    hidden: usize,
) -> Result<f64, String> {
    let burst = CALIBRATION_BURST_LAYERS.min(lane.weights.len()).max(1);
    let eligible_layers: Vec<usize> = lane
        .layer_to_ordinal
        .iter()
        .enumerate()
        .filter_map(|(idx, ord)| ord.map(|_| idx))
        .take(burst)
        .collect();
    let run_once = || -> Result<f64, String> {
        let t0 = Instant::now();
        let encoder = device.encode_plain().map_err(|e| e.to_string())?;
        lane.begin_block().map_err(|e| e.0)?;
        for (ord, &layer) in eligible_layers.iter().enumerate() {
            lane.encode_input(&encoder, layer, &scratch.normed, rows)
                .map_err(|e| e.0)?;
            scratch.encode_gpu_ffn(
                &encoder,
                &lane.weights[ord],
                rows,
                lane.gpu_channels,
                hidden,
                false,
            )?;
            lane.encode_stage(&encoder, layer + 1).map_err(|e| e.0)?;
            lane.encode_join(&encoder, &scratch.out, rows)
                .map_err(|e| e.0)?;
        }
        let commit = encoder.finish_deferred().map_err(|e| e.to_string())?;
        lane.enqueue().map_err(|e| e.0)?;
        commit.wait().map_err(|e| e.to_string())?;
        lane.finish().map_err(|e| e.0)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0 / eligible_layers.len().max(1) as f64)
    };
    let _ = run_once()?;
    let mut samples = [0.0_f64; CALIBRATION_TIMED_REPS];
    for slot in &mut samples {
        *slot = run_once()?;
    }
    Ok(median_f64(&mut samples))
}

/// Measure GPU-only slice time (including rotate/pack/stage/join GPU overhead)
/// and pipelined GPU+ANE split time at one share `units` using a fast 1-bucket
/// MIL program.
#[allow(clippy::too_many_arguments)]
fn measure_share_probe(
    device: &Device,
    weights: &[AneFfnLayerWeights],
    layer_to_ordinal: &[Option<usize>],
    next_eligible_from: &[Option<usize>],
    scratch: &GpuFfnProbeScratch,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    units: usize,
    probe_rows: usize,
    gpu_alone_ms: f64,
    emit_options: EmitOptions,
    maximum_bytes: u64,
    min_uma_reserve_bytes: u64,
) -> Result<ShareTiming, String> {
    let lane = AnePrefillLane::build_lane(
        device,
        weights.to_vec(),
        layer_to_ordinal.to_vec(),
        next_eligible_from.to_vec(),
        hidden,
        intermediate,
        layers,
        units,
        vec![probe_rows],
        emit_options,
        maximum_bytes,
        min_uma_reserve_bytes,
        probe_rows,
    )
    .map_err(|e| e.0)?;

    // Measure GPU-side work of the split (GPU FFN slice + next-layer weight
    // staging + rotate/pack, without waiting on ANE) so G(s) includes the real
    // GPU staging cost.
    let burst = CALIBRATION_BURST_LAYERS.min(weights.len()).max(1);
    let gpu_slice_once = || -> Result<f64, String> {
        let t0 = Instant::now();
        let encoder = device.encode().map_err(|e| e.to_string())?;
        for (layer, layer_weights) in weights.iter().enumerate().take(burst) {
            metal::ane_ffn::encode_rotate(
                &encoder,
                &scratch.normed,
                &lane.signs,
                &lane.rotated,
                lane.token_scale.buffer(),
                hidden,
                probe_rows,
            )
            .map_err(|e| e.to_string())?;
            let mut ch = 0usize;
            for (idx, width) in lane.shape.input_segments.iter().enumerate() {
                metal::ane_ffn::encode_pack(
                    &encoder,
                    &lane.rotated,
                    lane.inputs[idx].buffer(),
                    hidden,
                    ch,
                    lane.inputs[idx].stride_bytes(),
                    probe_rows,
                    *width,
                )
                .map_err(|e| e.to_string())?;
                ch += width;
            }
            scratch.encode_gpu_ffn(
                &encoder,
                layer_weights,
                probe_rows,
                lane.gpu_channels,
                hidden,
                false,
            )?;
            lane.stage_ordinal(&encoder, layer + 1).map_err(|e| e.0)?;
        }
        encoder.finish().map_err(|e| e.to_string())?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0 / burst as f64)
    };
    let _ = gpu_slice_once()?;
    let mut gpu_samples = [0.0_f64; CALIBRATION_TIMED_REPS];
    for slot in &mut gpu_samples {
        *slot = gpu_slice_once()?;
    }
    let gpu_ms = median_f64(&mut gpu_samples);
    let split_ms = measure_lane_split_ms(device, &lane, scratch, probe_rows, hidden)?;
    let units_total = intermediate / crate::mil_text::CHANNEL_UNIT;
    Ok(ShareTiming {
        share: units as f64 / units_total as f64,
        gpu_ms,
        split_ms,
        gpu_alone_ms,
    })
}

fn lock_failure() -> AneFfnError {
    AneFfnError("the lane's own lock failed".into())
}

/// The bytes the lane asks for, against the budget.
fn planned_bytes(shape: &AneFfnShape, hidden: usize, layers: usize) -> u64 {
    // The activation surfaces hold the function's rows along their allocated
    // width and the channels along their height, so their dims are swapped
    // from the weight surfaces', whose channels are the height.
    let mut bytes = surface_bytes(hidden, MAX_ROWS, Element::Float16)
        + surface_bytes(1, MAX_ROWS, Element::Float16)
        + surface_bytes(hidden + 1, MAX_ROWS, Element::Float16);
    for width in &shape.input_segments {
        bytes += surface_bytes(*width, MAX_ROWS, Element::Int8);
        bytes += 2 * surface_bytes(shape.ane, *width, Element::Int8);
        bytes += 2 * surface_bytes(shape.ane, 1, Element::Float16);
    }
    for width in &shape.down_segments {
        bytes += 2 * surface_bytes(hidden, *width, Element::Int8);
    }
    bytes += 2 * surface_bytes(shape.ane, 1, Element::Float16);
    bytes += u64::try_from(layers).unwrap_or(u64::MAX) * (2 * shape.ane as u64 + hidden as u64) * 2;
    bytes
}

/// The offset of one projection's row scales inside the lane's buffer.
///
/// A layer holds `2 * ane + hidden` scales: gate's, up's, then down's, whose
/// own width is the hidden size.
fn row_scale_offset(layer: usize, slot: usize, ane: usize, hidden: usize) -> usize {
    let per_layer = 2 * ane + hidden;
    let base = layer * per_layer;
    let before = match slot {
        0 => 0,
        1 => ane,
        _ => 2 * ane,
    };
    (base + before) * 2
}

/// One staging call's geometry, as the kernel's parameters read it.
struct StageSegment {
    /// The source row the surface's first row is: the GPU's own channels for
    /// gate and up, none for down.
    source_row: usize,
    /// The source column the surface's first column is: none for gate and up,
    /// the lane's first channel for down.
    source_input: usize,
    width: usize,
    rows: usize,
    rotation: metal::ane_ffn::Rotation,
    output_stride: usize,
    /// The scale surface's row stride, in elements.
    scale_stride: usize,
}

/// Encode the staging of one weight segment.
#[allow(clippy::too_many_arguments)]
fn encode_stage_segment(
    encoder: &Encoder<'_>,
    signs: &Buffer,
    row_scales: &Buffer,
    layer: usize,
    weight: &QuantizedTriple,
    output: &Buffer,
    scale_out: &Buffer,
    segment: StageSegment,
) -> Result<(), String> {
    // The row scales the kernel reads are the lane's own buffer starting at
    // this projection's offset: the kernel indexes them from the start of
    // the buffer it is given, and the caller passes one slice per call.
    let scale_view = &row_scales;
    let _ = scale_view;
    metal::ane_ffn::encode_stage_q4(
        encoder,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        row_scales,
        output,
        scale_out,
        signs,
        &metal::ane_ffn::StageParams {
            words_per_row: (weight.input / 8) as u32,
            groups_per_row: (weight.input / 64) as u32,
            row: segment.source_row as u32,
            input: segment.source_input as u32,
            width: segment.width as u32,
            stride: segment.output_stride as u32,
            scale_stride: segment.scale_stride as u32,
            rows: segment.rows as u32,
        },
        segment.rotation,
    )
    .map_err(|error| format!("the staging of layer {layer} did not encode: {error}"))
}

/// Encode one layer's three row scales, once, into their own slices.
#[allow(clippy::too_many_arguments)]
fn encode_row_scales(
    encoder: &Encoder<'_>,
    signs: &Buffer,
    views: &[Buffer; 3],
    gate: &QuantizedTriple,
    up: &QuantizedTriple,
    down: &QuantizedTriple,
    gpu: usize,
    ane: usize,
    hidden: usize,
) -> Result<(), String> {
    let gpu = gpu as u32;
    let add = |view: &Buffer,
               weight: &QuantizedTriple,
               source_row: u32,
               source_input: u32,
               width: usize,
               rows: usize,
               rotation: metal::ane_ffn::Rotation| {
        metal::ane_ffn::encode_row_scale_q4(
            encoder,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            view,
            signs,
            &metal::ane_ffn::StageParams {
                words_per_row: (weight.input / 8) as u32,
                groups_per_row: (weight.input / 64) as u32,
                row: source_row,
                input: source_input,
                width: width as u32,
                stride: 0,
                scale_stride: 0,
                rows: rows as u32,
            },
            rotation,
        )
        .map_err(|error| error.to_string())
    };
    add(
        &views[0],
        gate,
        gpu,
        0,
        hidden,
        ane,
        metal::ane_ffn::Rotation::Inputs,
    )?;
    add(
        &views[1],
        up,
        gpu,
        0,
        hidden,
        ane,
        metal::ane_ffn::Rotation::Inputs,
    )?;
    add(
        &views[2],
        down,
        0,
        gpu,
        ane,
        hidden,
        metal::ane_ffn::Rotation::Intermediate,
    )?;
    Ok(())
}

/// The program input a name names, as the binding order reads it.
fn input_surface(
    shape: &AneFfnShape,
    inputs: &[Surface],
    token_scale: &Surface,
    set: &WeightSet,
    name: &str,
) -> Option<Surface> {
    if let Some(index) = name
        .strip_prefix('x')
        .and_then(|index| index.parse::<usize>().ok())
    {
        return inputs.get(index).cloned();
    }
    if name == "tx" {
        return Some(token_scale.clone());
    }
    for (index, _) in shape.input_segments.iter().enumerate() {
        if name == format!("wg{index}") {
            return set.gate.get(index).cloned();
        }
        if name == format!("wu{index}") {
            return set.up.get(index).cloned();
        }
    }
    match name {
        "sg" => Some(set.gate_scale.clone()),
        "su" => Some(set.up_scale.clone()),
        "sd" => Some(set.down_scale.clone()),
        _ => {
            for (index, _) in shape.down_segments.iter().enumerate() {
                if name == format!("wd{index}") {
                    return set.down.get(index).cloned();
                }
            }
            None
        }
    }
}

/// The f32 bytes of a sign array, as the signs buffer takes them.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// One layer's feed-forward over the lane's channels, twice: the GPU's alone
/// and the split's, compared by relative RMS.
///
/// The GPU's expected value runs the same kernels the split's GPU part runs,
/// over the lane's own channel range: gate and up over the weight rows the
/// lane takes, the gated combine, and the down projection over the columns
/// the lane takes. The split's value runs the lane's own encode and its own
/// commit path, with the partial surface prefilled with NaN so any row the
/// ANE leaves unwritten shows.
fn verify_against_gpu(
    lane: &AnePrefillLane,
    device: &Device,
    hidden: usize,
) -> Result<(f64, String), String> {
    let rows = MIN_ROWS;
    let ane = lane.shape.ane;
    let gpu = lane.gpu_channels;
    let weights = &lane.weights[0];
    // The normed rows: deterministic pseudo-random magnitudes, so a re-run
    // compares the same values.
    let normed = device
        .buffer(rows * hidden * 4)
        .map_err(|error| format!("the check's inputs did not upload: {error}"))?;
    fill_pseudo_random(&normed, rows * hidden)?;
    // The GPU's expected value, over the lane's channels.
    let expected = device
        .buffer(rows * hidden * 4)
        .map_err(|error| format!("the check's expected value did not upload: {error}"))?;
    {
        let encoder = device
            .encode()
            .map_err(|error| format!("an encoder did not open: {error}"))?;
        let gate_rows = device
            .buffer_view(
                &weights.gate.packed,
                gpu * (weights.gate.input / 8) * 4,
                ane * (weights.gate.input / 8) * 4,
            )
            .map_err(|error| format!("the gate view did not make: {error}"))?;
        let gate_scales = device
            .buffer_view(
                &weights.gate.scales,
                gpu * (weights.gate.input / 64) * 2,
                ane * (weights.gate.input / 64) * 2,
            )
            .map_err(|error| format!("the gate scales view did not make: {error}"))?;
        let gate_biases = device
            .buffer_view(
                &weights.gate.biases,
                gpu * (weights.gate.input / 64) * 2,
                ane * (weights.gate.input / 64) * 2,
            )
            .map_err(|error| format!("the gate biases view did not make: {error}"))?;
        let gate_out = device
            .buffer(rows * ane * 4)
            .map_err(|error| format!("the check's gate buffer did not upload: {error}"))?;
        let up_out = device
            .buffer(rows * ane * 4)
            .map_err(|error| format!("the check's up buffer did not upload: {error}"))?;
        let act = device
            .buffer(rows * ane * 4)
            .map_err(|error| format!("the check's activation buffer did not upload: {error}"))?;
        metal::nn::encode_q4_matmul_wide(
            &encoder,
            rows,
            ane,
            weights.gate.input,
            &normed,
            &gate_rows,
            &gate_scales,
            &gate_biases,
            &gate_out,
        )
        .map_err(|error| format!("the check's gate did not encode: {error}"))?;
        metal::nn::encode_q4_matmul_wide(
            &encoder,
            rows,
            ane,
            weights.up.input,
            &normed,
            &device
                .buffer_view(
                    &weights.up.packed,
                    gpu * (weights.up.input / 8) * 4,
                    ane * (weights.up.input / 8) * 4,
                )
                .map_err(|error| format!("the up view did not make: {error}"))?,
            &device
                .buffer_view(
                    &weights.up.scales,
                    gpu * (weights.up.input / 64) * 2,
                    ane * (weights.up.input / 64) * 2,
                )
                .map_err(|error| format!("the up scales view did not make: {error}"))?,
            &device
                .buffer_view(
                    &weights.up.biases,
                    gpu * (weights.up.input / 64) * 2,
                    ane * (weights.up.input / 64) * 2,
                )
                .map_err(|error| format!("the up biases view did not make: {error}"))?,
            &up_out,
        )
        .map_err(|error| format!("the check's up did not encode: {error}"))?;
        encoder.bind(0, &gate_out);
        encoder.bind(1, &up_out);
        encoder.bind(2, &act);
        encoder
            .dispatch("swiglu_mul", rows * ane, 1, 1)
            .map_err(|error| format!("the check's combine did not encode: {error}"))?;
        metal::ane_ffn::encode_down_gpu(
            &encoder,
            &act,
            &weights.down.packed,
            &weights.down.scales,
            &weights.down.biases,
            &expected,
            &metal::ane_ffn::DownParams {
                tokens: rows as u32,
                rows_out: hidden as u32,
                cols: ane as u32,
                col_offset: gpu as u32,
                words_per_row: (weights.down.input / 8) as u32,
                groups_per_row: (weights.down.input / 64) as u32,
                x_stride: ane as u32,
                out_stride: hidden as u32,
            },
        )
        .map_err(|error| format!("the check's down did not encode: {error}"))?;
        encoder
            .finish()
            .map_err(|error| format!("the GPU's reference did not run: {error}"))?;
    }
    // The split's value, through the lane's own path, its partial surface
    // NaN-prefilled first so a value the ANE leaves unwritten shows. The
    // surface holds the channels along its height and the function's rows
    // along its width.
    let actual = device
        .buffer(rows * hidden * 4)
        .map_err(|error| format!("the check's actual value did not upload: {error}"))?;
    for row in 0..hidden + 1 {
        for column in 0..rows {
            lane.partial.write_f16_bits(row, column, 0x7e00);
        }
    }
    let first_eligible_layer = lane
        .layer_to_ordinal
        .iter()
        .position(|ord| ord.is_some())
        .ok_or_else(|| "no eligible ANE layer to verify".to_string())?;
    {
        let encoder = device
            .encode_plain()
            .map_err(|error| format!("an encoder did not open: {error}"))?;
        lane.begin_block().map_err(|error| error.0)?;
        lane.encode_input(&encoder, first_eligible_layer, &normed, rows)
            .map_err(|error| error.0)?;
        lane.encode_join(&encoder, &actual, rows)
            .map_err(|error| error.0)?;
        let commit = encoder
            .finish_deferred()
            .map_err(|error| format!("the check's buffer did not commit: {error}"))?;
        lane.enqueue().map_err(|error| error.0)?;
        commit
            .wait()
            .map_err(|error| format!("the check's buffer did not complete: {error}"))?;
        lane.finish().map_err(|error| error.0)?;
    }
    let expected = expected.read_f32().map_err(|error| error.to_string())?;
    let actual = actual.read_f32().map_err(|error| error.to_string())?;
    if expected.len() != actual.len() {
        return Err("the check's buffers disagree in length".into());
    }
    let mut difference = 0.0_f64;
    let mut magnitude = 0.0_f64;
    for (left, right) in expected.iter().zip(&actual) {
        if !left.is_finite() || !right.is_finite() {
            return Err("the check's values are not finite".into());
        }
        let delta = f64::from(left - right);
        difference += delta * delta;
        magnitude += f64::from(*left) * f64::from(*left);
    }
    let ratio = difference.sqrt() / magnitude.sqrt().max(1e-9);
    if ratio > MAX_VERIFY_ERROR {
        return Err(format!(
            "the split differs from the GPU by {ratio:.4} RMS, over the {MAX_VERIFY_ERROR} bound"
        ));
    }
    Ok((
        ratio,
        format!(
            "verified on layer 0 at {rows} rows, {ratio:.4} RMS against the GPU's own; {}",
            lane.summary_line()
        ),
    ))
}

/// Fill a buffer with deterministic pseudo-random values in about +-2.
///
/// The lane's own xorshift, seeded once: the same values on every run, so a
/// re-run of the check compares the same inputs.
fn fill_pseudo_random(buffer: &Buffer, values: usize) -> Result<(), String> {
    let mut owned = buffer.clone();
    let mut state: u64 = 20_261_001;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        // The top 24 bits, normalized to [-2, 2): a magnitude the lane's own
        // fp16 token scale carries exactly.
        ((state >> 40) & 0xFF_FFFF) as f32 / 16_777_216.0 * 4.0 - 2.0
    };
    let values: Vec<f32> = (0..values).map(|_| next()).collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    owned
        .write_bytes(&bytes)
        .map_err(|error| format!("the check's inputs did not write: {error}"))
}

impl AneFfnExecutor for AnePrefillLane {
    fn splits(&self, rows: usize) -> bool {
        let ready = self
            .lifecycle
            .lock()
            .expect("the lane's lock holds")
            .is_ready();
        ready && rows >= self.min_rows && rows <= MAX_ROWS
    }

    fn supports_layer(&self, layer: usize) -> bool {
        self.layer_to_ordinal
            .get(layer)
            .copied()
            .flatten()
            .is_some()
    }

    fn gpu_channels(&self) -> usize {
        self.gpu_channels
    }

    fn begin_block(&self) -> Result<(), AneFfnError> {
        // The status word resets before the command that runs the block's
        // joins, and never inside the block: a reset the GPU runs after a
        // join would erase that join's own flag.
        let mut status = self.status.lock().map_err(|_| lock_failure())?;
        status
            .write_u32(&[0])
            .map_err(|error| AneFfnError(format!("the status did not reset: {error}")))?;
        let mut pending = self.encode.lock().map_err(|_| lock_failure())?;
        pending.jobs.clear();
        pending.last_staged_ordinal = None;
        Ok(())
    }

    fn encode_input(
        &self,
        encoder: &Encoder<'_>,
        layer: usize,
        normed: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError> {
        self.encode_layer(encoder, layer, normed, rows)
    }

    fn encode_stage(&self, encoder: &Encoder<'_>, next: usize) -> Result<(), AneFfnError> {
        self.stage_weights(encoder, next)
    }

    fn encode_join(
        &self,
        encoder: &Encoder<'_>,
        output: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError> {
        let job = {
            let pending = self.encode.lock().map_err(|_| lock_failure())?;
            *pending.jobs.last().ok_or_else(|| {
                AneFfnError("a join was encoded with no evaluation started".into())
            })?
        };
        encoder
            .wait_event(self.handoff.event().as_ref(), job.done)
            .map_err(|error| AneFfnError(format!("the event did not wait: {error}")))?;
        let status = self.status.lock().map_err(|_| lock_failure())?;
        metal::ane_ffn::encode_join(
            encoder,
            output,
            self.partial.buffer(),
            self.token_scale.buffer(),
            &status,
            self.shape.hidden,
            self.partial.stride_bytes() / 2,
            rows,
        )
        .map_err(|error| AneFfnError(format!("the join did not encode: {error}")))
    }

    fn enqueue(&self) -> Result<(), AneFfnError> {
        // Evaluations are already enqueued immediately after each layer's
        // signal commit; clear the recorded list so the next block starts clean.
        let mut pending = self.encode.lock().map_err(|_| lock_failure())?;
        pending.jobs.clear();
        pending.last_staged_ordinal = None;
        Ok(())
    }

    fn finish(&self) -> Result<(), AneFfnError> {
        let flagged = {
            let status = self.status.lock().map_err(|_| lock_failure())?;
            status.read_u32().map_err(|error| {
                let reason = format!("the status did not read: {error}");
                self.retire_once(&reason);
                AneFfnError(reason)
            })?[0]
        };
        if flagged != 0 {
            let reason = "the Neural Engine's output or its scales were not finite".to_string();
            self.retire_once(&reason);
            return Err(AneFfnError(reason));
        }
        if let Err(error) = self.handoff.finish() {
            let reason = match error {
                HandoffError::Retired(reason)
                | HandoffError::Start(reason)
                | HandoffError::Failed(reason)
                | HandoffError::Deadline(reason) => reason,
            };
            self.retire_once(&reason);
            return Err(AneFfnError(reason));
        }
        Ok(())
    }

    fn retire(&self, reason: &str) {
        self.retire_once(reason);
    }

    fn retired(&self) -> bool {
        self.lifecycle
            .lock()
            .expect("the lane's lock holds")
            .is_retired()
    }

    fn reason(&self) -> Option<String> {
        self.lifecycle
            .lock()
            .expect("the lane's lock holds")
            .reason()
            .map(str::to_string)
    }

    fn describe(&self) -> String {
        match self.state() {
            LaneState::Retired(reason) => format!("ane-prefill: retired ({reason})"),
            LaneState::Released => format!("ane-prefill: released ({})", self.summary_line()),
            LaneState::Ready => self.summary_line(),
            LaneState::Unavailable => "ane-prefill: unavailable".to_string(),
        }
    }
}

const _: () = {
    // The lane's constants are the reference's own; the assert keeps a
    // future edit from silently splitting them.
    assert!(INT8_PEAK == INT8_UNIT);
    assert!(SIGN_COUNT == 512);
};

#[cfg(test)]
mod tests {
    use super::{
        apple_gpu_family_number, build_eligibility_map, check_memory_headroom, default_share,
        AneInstallOutcome, AnePrefillLane, InstallOptions, LaneLifecycle, LaneState,
        APPLE9_DEFAULT_SHARE, DEFAULT_MAX_BYTES, DEFAULT_MIN_UMA_RESERVE_BYTES, RELOAD_LIMIT,
    };
    use metal::ane_ffn::{
        swa_ring_supports_zero_copy_retry, AneFfnHost, AneFfnLayerWeights, SharedExecutor,
    };
    use metal::identity::GpuFamily;
    use metal::nn::Device;
    use std::time::Duration;

    struct MockHost {
        device: Device,
        layers: usize,
        installed: bool,
    }

    impl AneFfnHost for MockHost {
        fn device(&self) -> &Device {
            &self.device
        }

        fn ffn_dimensions(&self) -> (usize, usize) {
            (6656, 19968)
        }

        fn layer_count(&self) -> usize {
            self.layers
        }

        fn ane_ffn_layer_weights(&self) -> Vec<Option<AneFfnLayerWeights>> {
            vec![None; self.layers]
        }

        fn install_ane_ffn(&mut self, _executor: SharedExecutor) {
            self.installed = true;
        }
    }

    #[test]
    fn all_non_q4g64_layers_degrades_to_pure_gpu_with_reason() {
        let Ok(device) = Device::open(&[]) else {
            return;
        };
        let mut host = MockHost {
            device,
            layers: 4,
            installed: false,
        };
        let outcome = AnePrefillLane::install_auto(&mut host, InstallOptions::default());
        assert!(!host.installed);
        match outcome {
            AneInstallOutcome::PureGpu { reason, .. } => {
                assert!(
                    reason.contains("no Q4G64 FFN layers"),
                    "unexpected reason: {reason}"
                );
            }
            AneInstallOutcome::Enabled { .. } => panic!("all-None host must not enable ANE"),
        }
    }

    #[test]
    fn mixed_eligibility_maps_compact_ordinals_without_double_buffer_collision() {
        let map = build_eligibility_map(&[None, Some(()), None, Some(())]);
        assert_eq!(map.eligible_indices, vec![1, 3]);
        assert_eq!(map.layer_to_ordinal, vec![None, Some(0), None, Some(1)]);
        // Both odd model layers (1 and 3) map to alternating compact parity sets (0 and 1).
        assert_eq!(map.layer_to_ordinal[1].unwrap() & 1, 0);
        assert_eq!(map.layer_to_ordinal[3].unwrap() & 1, 1);
        assert_eq!(
            map.next_eligible_from,
            vec![Some(0), Some(0), Some(1), Some(1), None]
        );
    }

    #[test]
    fn swa_ring_zero_copy_retry_geometry_bounds() {
        assert!(swa_ring_supports_zero_copy_retry(2048, 3072, 2500, 1024));
        assert!(swa_ring_supports_zero_copy_retry(2048, 2048, 0, 1024));
        assert!(!swa_ring_supports_zero_copy_retry(2048, 2048, 512, 128));
        assert!(!swa_ring_supports_zero_copy_retry(2048, 1024, 0, 128));
        assert!(swa_ring_supports_zero_copy_retry(2048, 1024, 0, 0));
    }

    #[test]
    fn apple_gpu_family_number_maps_generations_cleanly() {
        assert_eq!(apple_gpu_family_number(None), 0);
        assert_eq!(apple_gpu_family_number(Some(GpuFamily::Metal4)), 0);
        assert_eq!(apple_gpu_family_number(Some(GpuFamily::Apple7)), 7);
        assert_eq!(apple_gpu_family_number(Some(GpuFamily::Apple8)), 8);
        assert_eq!(apple_gpu_family_number(Some(GpuFamily::Apple9)), 9);
        assert_eq!(apple_gpu_family_number(Some(GpuFamily::Apple10)), 10);
        assert_eq!(default_share(34), APPLE9_DEFAULT_SHARE);
        assert_eq!(default_share(10), 2);
    }

    #[test]
    fn check_memory_headroom_enforces_lane_budget_and_uma_reserve() {
        let lane_bytes = 133 * 1024 * 1024;
        assert!(check_memory_headroom(
            lane_bytes,
            DEFAULT_MAX_BYTES,
            4 * 1024 * 1024 * 1024,
            DEFAULT_MIN_UMA_RESERVE_BYTES,
        )
        .is_ok());

        let over_budget = check_memory_headroom(
            DEFAULT_MAX_BYTES + 1,
            DEFAULT_MAX_BYTES,
            16 * 1024 * 1024 * 1024,
            DEFAULT_MIN_UMA_RESERVE_BYTES,
        )
        .expect_err("over lane budget must be rejected");
        assert!(over_budget.contains("exceeds"), "{over_budget}");

        let tight_uma = check_memory_headroom(
            lane_bytes,
            DEFAULT_MAX_BYTES,
            lane_bytes + DEFAULT_MIN_UMA_RESERVE_BYTES - 1,
            DEFAULT_MIN_UMA_RESERVE_BYTES,
        )
        .expect_err("tight UMA headroom must be rejected");
        assert!(tight_uma.contains("tight UMA headroom"), "{tight_uma}");
    }

    #[test]
    fn install_outcome_formats_enabled_and_pure_gpu_summaries() {
        let enabled = AneInstallOutcome::Enabled {
            share_units: 7,
            total_units: 34,
            min_rows: 512,
            predicted_gain: Some(0.142),
            from_cache: true,
            planned_bytes: 120 * 1024 * 1024,
            verify_rms: 0.0161,
            calibration_ms: 145.0,
        };
        let s = enabled.summary();
        assert!(s.contains("share=7/34 (21%)"), "{s}");
        assert!(s.contains("min_rows=512"), "{s}");
        assert!(s.contains("gain=+14.2%"), "{s}");
        assert!(s.contains("cached"), "{s}");

        let pure_gpu = AneInstallOutcome::PureGpu {
            reason: "net gain +1.8% < 5.0% threshold".to_string(),
            from_cache: false,
            calibration_ms: 1200.0,
        };
        assert_eq!(pure_gpu.summary(), "reason=net gain +1.8% < 5.0% threshold");
    }

    #[test]
    fn ready_releases_and_restores_cleanly() {
        assert_eq!(RELOAD_LIMIT, Duration::from_secs(10));

        let mut life = LaneLifecycle::unavailable();
        assert_eq!(life.state(), &LaneState::Unavailable);
        assert!(!life.is_ready());
        // Release/restore while Unavailable are no-ops.
        assert_eq!(
            life.release_with(false, || panic!("must not unload when unavailable")),
            Ok(false)
        );
        assert_eq!(
            life.restore_with(|| panic!("must not load when unavailable")),
            Ok(false)
        );

        life.mark_ready();
        assert_eq!(life.state(), &LaneState::Ready);
        assert!(life.is_ready());

        // Ready -> Released.
        let mut unloaded = 0usize;
        assert_eq!(
            life.release_with(false, || {
                unloaded += 1;
                Ok(())
            }),
            Ok(true)
        );
        assert_eq!(unloaded, 1);
        assert_eq!(life.state(), &LaneState::Released);
        assert!(life.is_released());
        assert!(!life.is_ready());

        // Second release is an idempotent no-op.
        assert_eq!(
            life.release_with(false, || panic!("already released")),
            Ok(false)
        );

        // Released -> Ready.
        let mut loaded = 0usize;
        assert_eq!(
            life.restore_with(|| {
                loaded += 1;
                Ok(())
            }),
            Ok(true)
        );
        assert_eq!(loaded, 1);
        assert_eq!(life.state(), &LaneState::Ready);
        assert!(life.is_ready());

        // Second restore is an idempotent no-op.
        assert_eq!(life.restore_with(|| panic!("already ready")), Ok(false));
    }

    #[test]
    fn reload_error_retires_permanently_and_stays_retired() {
        let mut life = LaneLifecycle::ready();
        assert_eq!(life.release_with(false, || Ok(())), Ok(true));
        assert_eq!(life.state(), &LaneState::Released);

        // Released -> Retired on reload error.
        let err = life
            .restore_with(|| Err("ANE program is not compiled".into()))
            .expect_err("reload failure must return Err");
        assert!(err.contains("ANE program is not compiled"), "{err}");
        assert!(life.is_retired());
        assert_eq!(life.reason(), Some(err.as_str()));

        // Retired stays Retired: subsequent restore/release/mark_ready/retire
        // never escape Retired or overwrite the original reason.
        assert_eq!(
            life.restore_with(|| panic!("must not reload once retired")),
            Ok(false)
        );
        assert_eq!(
            life.release_with(false, || panic!("must not unload once retired")),
            Ok(false)
        );
        life.mark_ready();
        life.retire("second failure");
        assert!(life.is_retired());
        assert_eq!(life.reason(), Some(err.as_str()));
    }

    #[test]
    fn unload_error_retires_and_in_flight_release_is_refused() {
        let mut life = LaneLifecycle::ready();

        // Refused while a command is in flight; lane stays Ready.
        assert!(life
            .release_with(true, || panic!("must not unload in-flight"))
            .is_err());
        assert_eq!(life.state(), &LaneState::Ready);

        // Unload failure transitions Ready -> Retired.
        let err = life
            .release_with(false, || Err("service timeout".into()))
            .expect_err("unload failure must return Err");
        assert!(err.contains("service timeout"), "{err}");
        assert!(life.is_retired());
        assert_eq!(life.reason(), Some(err.as_str()));
    }
}
