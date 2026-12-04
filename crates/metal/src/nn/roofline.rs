//! Hardware self-sensing Roofline micro-probe and fingerprint-keyed disk cache.
//!
//! Rather than hardcoding speculative concurrency limits per chip generation
//! (`apple8` vs `apple10`), [`Device::probe_spec_roofline`] runs a ~10 ms
//! 3-point `Q4G64` GEMM micro-probe (`M = 8, 16, 32` at `N = K = 5120`) on
//! the device's actual routed kernels and derives the multi-lane speculative
//! batching ceiling directly from the measured scaling curve `(t16/t8, t32/t8)`.
//!
//! Results are persisted atomically under `$GENIE_CACHE_DIR/roofline/` keyed
//! by `(gpu_name, gpu_family, os_build, metallib_digest, supports_tensor)` so
//! repeat engine launches read the profile in `< 0.1 ms` while any hardware,
//! OS, or Metal kernel upgrade automatically triggers a fresh measurement.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::cache::resolve_cache_root;
use crate::identity::sha256_hex;
use crate::metallib::{KERNEL_METALLIB, TENSOR_METALLIB};
use crate::os::os_build;

use super::{
    encode_mma_f32_to_f16, encode_q4_matmul_mma_half, encode_q4_matmul_skinny_f16,
    encode_q4_matmul_tensor, q4_tensor_padded_rows, Device, GpuError, HalfMmaMatmulShape,
    TensorMatmulShape, F32_TO_F16_KERNEL, MMA_F32_TO_F16_KERNEL, Q4_HALF_MMA_KERNEL,
    Q4_TENSOR_M32_KERNEL,
};

/// Schema version tag; bump whenever probe shape or derivation thresholds change.
const ROOFLINE_CACHE_TAG: &str = "roofline-v3";

/// Representative `Q4G64` projection width for the 3-point micro-probe (~13.1 MiB).
const PROBE_OUT: usize = 5120;
const PROBE_IN: usize = 5120;
const PROBE_DISPATCHES_PER_SAMPLE: usize = 16;
const PROBE_TIMED_REPS: usize = 3;

/// Maximum `t32 / t8` latency ratio at which `4×/8×` multi-lane DFlash2 (`M = 32`)
/// beats plain continuous batching (`4×` tokens for `<= 2.15×` time).
const R32_FULL_LANES_THRESHOLD: f64 = 2.15;

/// Maximum `t16 / t8` latency ratio at which `2×` multi-lane DFlash2 (`M = 16`)
/// beats plain continuous batching (`2×` tokens for `<= 1.85×` time).
const R16_DUAL_LANES_THRESHOLD: f64 = 1.85;

/// Probed small-batch Q4G64 scaling profile for one `(device, OS, metallib)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RooflineProfile {
    /// Cache format tag.
    pub tag: String,
    /// Hardware + OS + metallib fingerprint.
    pub fingerprint: String,
    /// Median per-dispatch latency in microseconds at `M = 8` (`1× W=8`).
    pub t8_us: f64,
    /// Median per-dispatch latency in microseconds at `M = 16` (`2× W=8`).
    pub t16_us: f64,
    /// Median per-dispatch latency in microseconds at `M = 32` (`4× W=8` / `8× W=4`).
    pub t32_us: f64,
    /// Derived maximum concurrent lanes kept in multi-lane speculative decode (`1`, `2`, or `8`).
    pub recommended_spec_max_lanes: usize,
    /// Whether the profile was loaded from disk cache (`true`) or freshly probed (`false`).
    #[serde(skip)]
    pub from_cache: bool,
}

/// Derive the multi-lane speculative concurrency ceiling directly from measured
/// `M = 8 / 16 / 32` per-dispatch latencies.
///
/// Pure physical scaling law (no chip names):
/// - `t32 / t8 <= 2.15`: `M = 32` stays near the bandwidth knee → full `8`-lane batching.
/// - `t16 / t8 <= 1.85`: `M = 16` wins at `2×` while `M = 32` hits compute → cap at `2` lanes.
/// - Otherwise: compute-tight SKU → single-lane (`1`) DFlash2 only.
pub fn derive_spec_max_lanes(t8_us: f64, t16_us: f64, t32_us: f64) -> usize {
    if !(t8_us > 0.0 && t16_us > 0.0 && t32_us > 0.0)
        || !(t8_us.is_finite() && t16_us.is_finite() && t32_us.is_finite())
    {
        return 2;
    }
    let r16 = t16_us / t8_us;
    let r32 = t32_us / t8_us;
    if r32 <= R32_FULL_LANES_THRESHOLD {
        8
    } else if r16 <= R16_DUAL_LANES_THRESHOLD {
        2
    } else {
        1
    }
}

fn cache_file_path(fingerprint: &str) -> Option<PathBuf> {
    let root = resolve_cache_root().ok()?;
    Some(root.join("roofline").join(format!("{fingerprint}.json")))
}

fn load_cached_profile(path: &PathBuf, fingerprint: &str) -> Option<RooflineProfile> {
    let raw = fs::read_to_string(path).ok()?;
    let mut profile: RooflineProfile = serde_json::from_str(&raw).ok()?;
    if profile.tag != ROOFLINE_CACHE_TAG || profile.fingerprint != fingerprint {
        return None;
    }
    if !(profile.t8_us > 0.0 && profile.t16_us > 0.0 && profile.t32_us > 0.0) {
        return None;
    }
    if profile.t16_us < profile.t8_us * 0.90 || profile.t32_us < profile.t16_us * 0.90 {
        return None;
    }
    if !matches!(profile.recommended_spec_max_lanes, 1 | 2 | 8) {
        return None;
    }
    profile.from_cache = true;
    Some(profile)
}

fn save_cached_profile(path: &PathBuf, profile: &RooflineProfile) {
    let Some(parent) = path.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let Ok(payload) = serde_json::to_string_pretty(profile) else {
        return;
    };
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if fs::write(&tmp, payload).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

impl Device {
    /// Stable hardware + OS + kernel-library fingerprint for the Roofline cache.
    fn roofline_fingerprint(&self) -> String {
        let gpu_name = self.identity.as_ref().map_or("unknown", |id| id.name());
        let gpu_family = self
            .identity
            .as_ref()
            .map_or("unknown", |id| id.family().name());
        let os = os_build().unwrap_or_else(|_| "unknown".to_string());
        let k_digest = sha256_hex(KERNEL_METALLIB);
        let t_digest = sha256_hex(TENSOR_METALLIB);
        let key = format!(
            "{ROOFLINE_CACHE_TAG}|{gpu_name}|{gpu_family}|{os}|tensor={}|k={k_digest}|t={t_digest}",
            self.supports_tensor_matmul()
        );
        sha256_hex(key.as_bytes())
    }

    /// Measure (or load from hardware-fingerprinted disk cache) the device's
    /// small-batch `Q4G64` scaling profile (`M = 8 / 16 / 32`) and return the
    /// derived multi-lane speculative batching limit.
    ///
    /// Falls back cleanly without panicking if this `Device` was opened with a
    /// minimal test kernel allowlist that lacks the probe kernels.
    pub fn probe_spec_roofline(&self) -> Result<RooflineProfile, GpuError> {
        let fingerprint = self.roofline_fingerprint();
        let cache_path = cache_file_path(&fingerprint);
        if let Some(ref path) = cache_path {
            if let Some(cached) = load_cached_profile(path, &fingerprint) {
                return Ok(cached);
            }
        }

        let use_tensor = self.supports_tensor_matmul();
        let has_skinny = self
            .max_threads_per_threadgroup("q4_matmul_skinny_f16_r1_n2")
            .is_some()
            && self
                .max_threads_per_threadgroup(MMA_F32_TO_F16_KERNEL)
                .is_some();
        let has_m32 = if use_tensor {
            self.max_threads_per_threadgroup(Q4_TENSOR_M32_KERNEL)
                .is_some()
                && self
                    .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                    .is_some()
        } else {
            self.max_threads_per_threadgroup(Q4_HALF_MMA_KERNEL)
                .is_some()
        };
        if !has_skinny || !has_m32 {
            return Err(GpuError::MissingKernel(
                "roofline probe kernels not prepared on this device".to_string(),
            ));
        }

        let x_half_rows = q4_tensor_padded_rows(32).max(32);
        let packed = self.buffer(PROBE_OUT * (PROBE_IN / 8) * 4)?;
        let scales = self.buffer(PROBE_OUT * (PROBE_IN / 64) * 2)?;
        let biases = self.buffer(PROBE_OUT * (PROBE_IN / 64) * 2)?;
        let x_f32 = self.buffer(32 * PROBE_IN * 4)?;
        let x_half = self.buffer(x_half_rows * PROBE_IN * 2)?;
        let row_sums = self.buffer(32 * (PROBE_IN / 64) * 4)?;
        let out = self.buffer(32 * PROBE_OUT * 4)?;

        let run_once = |rows: usize| -> Result<f64, GpuError> {
            let start = Instant::now();
            let encoder = self.encode()?;
            for _ in 0..PROBE_DISPATCHES_PER_SAMPLE {
                if rows == 8 || (!use_tensor && rows == 16) {
                    encode_mma_f32_to_f16(&encoder, rows, PROBE_IN, &x_f32, &x_half)?;
                    encode_q4_matmul_skinny_f16(
                        &encoder, rows, PROBE_OUT, PROBE_IN, &x_half, &row_sums, &packed, &scales,
                        &biases, &out,
                    )?;
                } else if use_tensor {
                    let shape = TensorMatmulShape::new(rows, PROBE_OUT, PROBE_IN)?;
                    encode_q4_matmul_tensor(
                        &encoder, shape, &x_f32, &x_half, &packed, &scales, &biases, &out,
                    )?;
                } else {
                    let shape = HalfMmaMatmulShape::new(rows, PROBE_OUT, PROBE_IN)?;
                    encode_q4_matmul_mma_half(
                        &encoder, shape, &x_f32, &packed, &scales, &biases, &out,
                    )?;
                }
            }
            encoder.finish()?;
            Ok(start.elapsed().as_secs_f64() * 1_000_000.0 / PROBE_DISPATCHES_PER_SAMPLE as f64)
        };

        let measure = |rows: usize| -> Result<f64, GpuError> {
            // 1 warmup + PROBE_TIMED_REPS timed samples.
            let _ = run_once(rows)?;
            let mut samples = [0.0f64; PROBE_TIMED_REPS];
            for slot in &mut samples {
                *slot = run_once(rows)?;
            }
            Ok(median_f64(&mut samples))
        };

        // Warm up GPU DVFS clocks and SLC residency before timing M=8 so cold-clock
        // ramp does not invert t8 > t16 > t32.
        for _ in 0..3 {
            let _ = run_once(32)?;
        }
        let t8_us = measure(8)?;
        let t16_us = measure(16)?;
        let t32_us = measure(32)?;
        let recommended_spec_max_lanes = derive_spec_max_lanes(t8_us, t16_us, t32_us);

        let profile = RooflineProfile {
            tag: ROOFLINE_CACHE_TAG.to_string(),
            fingerprint,
            t8_us,
            t16_us,
            t32_us,
            recommended_spec_max_lanes,
            from_cache: false,
        };
        if let Some(ref path) = cache_path {
            save_cached_profile(path, &profile);
        }
        Ok(profile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_spec_max_lanes_matches_physical_roofline_regimes() {
        // High M_ridge (Apple10 M5 Max): M=32 takes ~1.69x of M=8 -> full 8-lane batching.
        assert_eq!(derive_spec_max_lanes(36.0, 55.0, 61.0), 8);
        // Medium M_ridge (Apple8 M2 Ultra): M=16 stays under 1.85x, M=32 hits compute wall -> 2 lanes.
        assert_eq!(derive_spec_max_lanes(60.0, 95.0, 175.0), 2);
        // Low-core compute-tight SKU: even M=16 saturates compute -> single lane.
        assert_eq!(derive_spec_max_lanes(120.0, 240.0, 480.0), 1);
        // Non-finite or zero guard returns safe default.
        assert_eq!(derive_spec_max_lanes(0.0, 50.0, 100.0), 2);
        assert_eq!(derive_spec_max_lanes(f64::NAN, 50.0, 100.0), 2);
    }

    #[test]
    fn roofline_cache_roundtrip_and_fingerprint_invalidation() {
        let dir = std::env::temp_dir().join(format!(
            "genie-roofline-test-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let path = dir.join("fp123.json");
        let original = RooflineProfile {
            tag: ROOFLINE_CACHE_TAG.to_string(),
            fingerprint: "fp123".to_string(),
            t8_us: 36.5,
            t16_us: 55.2,
            t32_us: 61.8,
            recommended_spec_max_lanes: 8,
            from_cache: false,
        };
        save_cached_profile(&path, &original);
        let loaded = load_cached_profile(&path, "fp123").expect("cached profile should load");
        assert!(loaded.from_cache);
        assert_eq!(loaded.recommended_spec_max_lanes, 8);
        // Mismatched fingerprint invalidates cleanly.
        assert!(load_cached_profile(&path, "other-fp").is_none());
        // Non-monotonic cold-clock probe (`t8 > t16 > t32`) is rejected on load.
        let inverted = RooflineProfile {
            t8_us: 189.3,
            t16_us: 150.2,
            t32_us: 103.2,
            ..original
        };
        save_cached_profile(&path, &inverted);
        assert!(load_cached_profile(&path, "fp123").is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
