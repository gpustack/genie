use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use crate::decode::{DEFAULT_MAX_AUDIO_SECS, TARGET_SAMPLE_RATE_HZ};
use crate::error::AudioError;

/// Maximum supported audio sample rate in Hz (`384 kHz`), shared across decoding and resampling.
pub const MAX_SAMPLE_RATE_HZ: u32 = 384_000;

/// Maximum supported resampling ratio (in either direction) to prevent excessive filter
/// tap tables or unbounded output allocations on extreme sample-rate pairs.
const MAX_RESAMPLE_RATIO: f64 = 64.0;

/// Maximum supported filter half-width in source samples (`num_taps = 2 * half_width + 1`).
/// Covers downsampling up to `64:1` (`ceil(16 / (0.945 / 64)) = 1084`).
const MAX_RESAMPLE_HALF_WIDTH: usize = 1_088;

/// Maximum output sample count permitted from a single `resample_mono` call
/// (`DEFAULT_MAX_AUDIO_SECS` at `TARGET_SAMPLE_RATE_HZ`, ~440 MiB of FP32 PCM).
const MAX_RESAMPLE_OUTPUT_SAMPLES: usize =
    (DEFAULT_MAX_AUDIO_SECS as usize) * (TARGET_SAMPLE_RATE_HZ as usize);

/// Number of sinc zero-crossings per side of the anti-aliasing FIR filter.
const HALF_ZERO_CROSSINGS: usize = 16;

/// Anti-aliasing low-pass cutoff relative to the Nyquist frequency of the lower rate.
const FILTER_ROLLOFF: f64 = 0.945;

/// Kaiser window beta parameter (~92 dB stopband attenuation).
const KAISER_BETA: f64 = 9.0;

/// Number of precomputed polyphase fractional-delay sub-filters.
const PHASE_STEPS: usize = 256;

/// Maximum number of `(source_rate_hz, target_rate_hz)` polyphase tables kept in the
/// process-wide cache so unbounded rate-pair callers cannot leak memory.
const MAX_CACHED_POLYPHASE_TABLES: usize = 16;

struct PolyphaseTable {
    weights: Vec<f32>,
}

type PolyphaseTableMap = HashMap<(u32, u32), Arc<PolyphaseTable>>;

static POLYPHASE_TABLE_CACHE: OnceLock<Mutex<PolyphaseTableMap>> = OnceLock::new();

fn cached_polyphase_table(
    source_rate_hz: u32,
    target_rate_hz: u32,
    cutoff: f64,
    half_width: usize,
    num_taps: usize,
) -> Arc<PolyphaseTable> {
    let cache = POLYPHASE_TABLE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (source_rate_hz, target_rate_hz);
    if let Some(existing) = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&key)
        .cloned()
    {
        return existing;
    }

    let built = Arc::new(PolyphaseTable {
        weights: build_polyphase_table(cutoff, half_width, num_taps),
    });

    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(existing) = guard.get(&key) {
        return Arc::clone(existing);
    }
    if guard.len() < MAX_CACHED_POLYPHASE_TABLES {
        guard.insert(key, Arc::clone(&built));
    }
    built
}

/// Resamples mono FP32 PCM audio to `16_000 Hz` with zero filter group delay.
///
/// Output length is aligned to `round(input.len() * 16000 / source_rate_hz)`
/// so downstream word timestamps do not drift.
pub fn resample_to_16khz(input: &[f32], source_rate_hz: u32) -> Result<Vec<f32>, AudioError> {
    resample_mono(input, source_rate_hz, TARGET_SAMPLE_RATE_HZ)
}

/// Resamples mono FP32 PCM audio from `source_rate_hz` to `target_rate_hz`
/// using a symmetric Kaiser-windowed sinc polyphase filter.
///
/// Because every filter kernel is centered symmetrically on the continuous
/// source sample coordinate `j * (source_rate / target_rate)`, the net filter
/// group delay is exactly zero samples and output length is
/// `round(input.len() * target_rate_hz / source_rate_hz)`.
pub fn resample_mono(
    input: &[f32],
    source_rate_hz: u32,
    target_rate_hz: u32,
) -> Result<Vec<f32>, AudioError> {
    if source_rate_hz == 0
        || target_rate_hz == 0
        || source_rate_hz > MAX_SAMPLE_RATE_HZ
        || target_rate_hz > MAX_SAMPLE_RATE_HZ
    {
        return Err(AudioError::InvalidConfig {
            reason: format!(
                "sample rates must be in 1..={MAX_SAMPLE_RATE_HZ} Hz \
                 (source={source_rate_hz}, target={target_rate_hz})"
            ),
        });
    }
    if input.iter().any(|sample| !sample.is_finite()) {
        return Err(AudioError::CorruptStream {
            reason: "input audio contains non-finite (NaN/Inf) sample".to_string(),
        });
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if source_rate_hz == target_rate_hz {
        return Ok(input.to_vec());
    }

    let ratio = f64::from(target_rate_hz) / f64::from(source_rate_hz);
    let inv_ratio = f64::from(source_rate_hz) / f64::from(target_rate_hz);
    if !ratio.is_finite()
        || !inv_ratio.is_finite()
        || ratio > MAX_RESAMPLE_RATIO
        || inv_ratio > MAX_RESAMPLE_RATIO
    {
        return Err(AudioError::InvalidConfig {
            reason: format!(
                "resampling ratio ({source_rate_hz} Hz -> {target_rate_hz} Hz) \
                 exceeds maximum factor {MAX_RESAMPLE_RATIO}x"
            ),
        });
    }

    let out_len_f64 = (input.len() as f64) * ratio;
    if !out_len_f64.is_finite() || out_len_f64 < 0.0 {
        return Err(AudioError::InvalidConfig {
            reason: format!("computed resampled output length ({out_len_f64}) is invalid"),
        });
    }
    if out_len_f64.round() > (MAX_RESAMPLE_OUTPUT_SAMPLES as f64) {
        return Err(AudioError::TooLong {
            max_duration_secs: (MAX_RESAMPLE_OUTPUT_SAMPLES as u64) / u64::from(target_rate_hz),
            max_samples: MAX_RESAMPLE_OUTPUT_SAMPLES,
            sample_rate_hz: target_rate_hz,
        });
    }
    let out_len = out_len_f64.round() as usize;
    if out_len == 0 {
        return Ok(Vec::new());
    }

    let cutoff = FILTER_ROLLOFF * ratio.min(1.0);
    let half_width_f64 = ((HALF_ZERO_CROSSINGS as f64) / cutoff).ceil();
    if !half_width_f64.is_finite()
        || half_width_f64 < 1.0
        || half_width_f64 > (MAX_RESAMPLE_HALF_WIDTH as f64)
    {
        return Err(AudioError::InvalidConfig {
            reason: format!(
                "resampler filter half-width ({half_width_f64}) exceeds cap {MAX_RESAMPLE_HALF_WIDTH}"
            ),
        });
    }
    let half_width = half_width_f64 as usize;
    let num_taps = 2 * half_width + 1;
    let table_arc =
        cached_polyphase_table(source_rate_hz, target_rate_hz, cutoff, half_width, num_taps);
    let table = &table_arc.weights;

    let mut output = Vec::with_capacity(out_len);
    let in_len = input.len();
    let half_width_isize = half_width as isize;
    let in_len_isize = in_len as isize;

    for out_idx in 0..out_len {
        let src_pos = (out_idx as f64) * inv_ratio;
        let base_f = src_pos.floor();
        let base = base_f as isize;
        let frac = src_pos - base_f;

        let scaled_phase = frac * (PHASE_STEPS as f64);
        let phase_idx = (scaled_phase.floor() as usize).min(PHASE_STEPS - 1);
        let alpha = (scaled_phase - (phase_idx as f64)) as f32;
        let one_minus_alpha = 1.0_f32 - alpha;

        let row0 = &table[phase_idx * num_taps..(phase_idx + 1) * num_taps];
        let row1 = &table[(phase_idx + 1) * num_taps..(phase_idx + 2) * num_taps];

        let start = base - half_width_isize;
        let end = base + half_width_isize;

        let acc = if start >= 0 && end < in_len_isize {
            let slice = &input[start as usize..=(end as usize)];
            let mut sum0 = 0.0_f32;
            let mut sum1 = 0.0_f32;
            for ((&s, &w0), &w1) in slice.iter().zip(row0.iter()).zip(row1.iter()) {
                sum0 += s * w0;
                sum1 += s * w1;
            }
            one_minus_alpha * sum0 + alpha * sum1
        } else {
            let mut sum0 = 0.0_f32;
            let mut sum1 = 0.0_f32;
            for tap in 0..num_taps {
                let idx = start + (tap as isize);
                if idx >= 0 && idx < in_len_isize {
                    let s = input[idx as usize];
                    sum0 += s * row0[tap];
                    sum1 += s * row1[tap];
                }
            }
            one_minus_alpha * sum0 + alpha * sum1
        };

        output.push(acc);
    }

    Ok(output)
}

fn build_polyphase_table(cutoff: f64, half_width: usize, num_taps: usize) -> Vec<f32> {
    let i0_beta = bessel_i0(KAISER_BETA);
    let radius = (half_width as f64) + 1.0;
    let half_width_isize = half_width as isize;
    let mut table = vec![0.0_f32; (PHASE_STEPS + 1) * num_taps];

    for phase in 0..=PHASE_STEPS {
        let frac = (phase as f64) / (PHASE_STEPS as f64);
        let row = &mut table[phase * num_taps..(phase + 1) * num_taps];
        let mut weights = vec![0.0_f64; num_taps];
        let mut sum = 0.0_f64;

        for (tap, weight_slot) in weights.iter_mut().enumerate() {
            let k = (tap as isize) - half_width_isize;
            let delta = (k as f64) - frac;
            let u = delta / radius;
            if u.abs() >= 1.0 {
                continue;
            }
            let window = bessel_i0(KAISER_BETA * (1.0 - u * u).sqrt()) / i0_beta;
            let sinc = if delta.abs() < 1e-12 {
                1.0
            } else {
                let x = PI * cutoff * delta;
                x.sin() / x
            };
            let w = cutoff * sinc * window;
            *weight_slot = w;
            sum += w;
        }

        let norm = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for (dst, &w) in row.iter_mut().zip(weights.iter()) {
            *dst = (w * norm) as f32;
        }
    }

    table
}

/// Zeroth-order modified Bessel function of the first kind `I0(x)` via power series.
fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x_sq = half_x * half_x;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..64 {
        let kf = f64::from(k);
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term <= 1e-16 * sum {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        cached_polyphase_table, FILTER_ROLLOFF, HALF_ZERO_CROSSINGS, MAX_CACHED_POLYPHASE_TABLES,
        POLYPHASE_TABLE_CACHE,
    };

    #[test]
    fn polyphase_table_cache_reuses_entries_and_bounds_size() {
        let cutoff = FILTER_ROLLOFF * (16_000.0_f64 / 48_000.0_f64);
        let half_width = ((HALF_ZERO_CROSSINGS as f64) / cutoff).ceil() as usize;
        let num_taps = 2 * half_width + 1;

        let t1 = cached_polyphase_table(48_000, 16_000, cutoff, half_width, num_taps);
        let t2 = cached_polyphase_table(48_000, 16_000, cutoff, half_width, num_taps);
        assert!(Arc::ptr_eq(&t1, &t2));

        // Exercising more than MAX_CACHED_POLYPHASE_TABLES distinct pairs must not exceed cap.
        for offset in 0..(MAX_CACHED_POLYPHASE_TABLES + 8) {
            let src = 20_000 + (offset as u32) * 100;
            let c = FILTER_ROLLOFF * (16_000.0_f64 / f64::from(src));
            let hw = ((HALF_ZERO_CROSSINGS as f64) / c).ceil() as usize;
            let _ = cached_polyphase_table(src, 16_000, c, hw, 2 * hw + 1);
        }
        let len = POLYPHASE_TABLE_CACHE
            .get()
            .expect("cache initialized")
            .lock()
            .unwrap()
            .len();
        assert!(len <= MAX_CACHED_POLYPHASE_TABLES);
    }
}
