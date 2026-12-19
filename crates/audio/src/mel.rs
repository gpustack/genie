use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::error::AudioError;

/// Default sampling rate in Hz expected by `CohereAsrFeatureExtractor`.
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Default FFT size (`512` samples = `32 ms` at `16 kHz`).
pub const DEFAULT_N_FFT: usize = 512;

/// Default STFT window length (`400` samples = `25 ms` at `16 kHz`).
pub const DEFAULT_WIN_LENGTH: usize = 400;

/// Default STFT hop length (`160` samples = `10 ms` at `16 kHz`).
pub const DEFAULT_HOP_LENGTH: usize = 160;

/// Default number of Mel filterbank bins.
pub const DEFAULT_NUM_MELS: usize = 128;

/// Default minimum Mel frequency in Hz.
pub const DEFAULT_FMIN_HZ: f64 = 0.0;

/// Default maximum Mel frequency in Hz (`Nyquist` at `16 kHz`).
pub const DEFAULT_FMAX_HZ: f64 = 8_000.0;

/// Default preemphasis coefficient.
pub const DEFAULT_PREEMPHASIS: f32 = 0.97;

/// Default Gaussian dither amplitude (`0.0` for deterministic parity mode).
pub const DEFAULT_DITHER: f32 = 1e-5;

/// Additive log zero guard (`2^-24 = 5.9604644775390625e-8`).
pub const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;

/// Additive epsilon in Bessel z-normalization denominator (`std + 1e-5`).
pub const NORMALIZE_EPS: f32 = 1e-5;

/// Minimum number of valid Mel frames required to avoid `0 / 0 = NaN` in Bessel variance (`ddof = 1`).
pub const MIN_VALID_MEL_FRAMES: usize = 2;

/// Configuration for [`CohereAsrFeatureExtractor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogMelConfig {
    /// Expected input sample rate in Hz (`16_000`).
    pub sample_rate_hz: u32,
    /// FFT size (must be a power of two, `>= win_length`, default `512`).
    pub n_fft: usize,
    /// Symmetric Hann window length in samples (`400`).
    pub win_length: usize,
    /// STFT hop length in samples (`160`).
    pub hop_length: usize,
    /// Number of Mel bins (`128`).
    pub num_mels: usize,
    /// Lowest Mel filterbank frequency in Hz (`0.0`).
    pub fmin_hz: f64,
    /// Highest Mel filterbank frequency in Hz (`8_000.0`).
    pub fmax_hz: f64,
    /// Preemphasis filter coefficient (`0.97`). Set to `0.0` to disable.
    pub preemphasis: f32,
    /// Gaussian dither amplitude (`1e-5` default; `0.0` for deterministic mode).
    pub dither: f32,
}

impl Default for LogMelConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            n_fft: DEFAULT_N_FFT,
            win_length: DEFAULT_WIN_LENGTH,
            hop_length: DEFAULT_HOP_LENGTH,
            num_mels: DEFAULT_NUM_MELS,
            fmin_hz: DEFAULT_FMIN_HZ,
            fmax_hz: DEFAULT_FMAX_HZ,
            preemphasis: DEFAULT_PREEMPHASIS,
            dither: DEFAULT_DITHER,
        }
    }
}

impl LogMelConfig {
    /// Returns the default configuration with `dither = 0.0` (deterministic parity mode).
    pub fn deterministic() -> Self {
        Self {
            dither: 0.0,
            ..Self::default()
        }
    }

    /// Sets the Gaussian dither amplitude.
    pub fn with_dither(mut self, dither: f32) -> Self {
        self.dither = dither;
        self
    }

    fn validate(&self) -> Result<(), AudioError> {
        if self.sample_rate_hz == 0 {
            return Err(AudioError::InvalidConfig {
                reason: "sample_rate_hz must be non-zero".to_string(),
            });
        }
        if self.n_fft < 2 || !self.n_fft.is_power_of_two() {
            return Err(AudioError::InvalidConfig {
                reason: format!("n_fft must be a power of two >= 2, got {}", self.n_fft),
            });
        }
        if self.win_length == 0 || self.win_length > self.n_fft {
            return Err(AudioError::InvalidConfig {
                reason: format!(
                    "win_length ({}) must be in 1..=n_fft ({})",
                    self.win_length, self.n_fft
                ),
            });
        }
        if self.hop_length == 0 {
            return Err(AudioError::InvalidConfig {
                reason: "hop_length must be non-zero".to_string(),
            });
        }
        if self.num_mels == 0 {
            return Err(AudioError::InvalidConfig {
                reason: "num_mels must be non-zero".to_string(),
            });
        }
        let nyquist = f64::from(self.sample_rate_hz) * 0.5;
        if !self.fmin_hz.is_finite()
            || !self.fmax_hz.is_finite()
            || self.fmin_hz < 0.0
            || self.fmax_hz <= self.fmin_hz
            || self.fmax_hz > nyquist
        {
            return Err(AudioError::InvalidConfig {
                reason: format!(
                    "invalid Mel frequency bounds [{}, {}] for Nyquist {nyquist}",
                    self.fmin_hz, self.fmax_hz
                ),
            });
        }
        if !self.preemphasis.is_finite() {
            return Err(AudioError::InvalidConfig {
                reason: "preemphasis must be finite".to_string(),
            });
        }
        if !self.dither.is_finite() || self.dither < 0.0 {
            return Err(AudioError::InvalidConfig {
                reason: format!("dither must be finite and >= 0.0, got {}", self.dither),
            });
        }
        Ok(())
    }
}

/// Extracted FP32 log-Mel spectrogram matching `transformers` `CohereAsrFeatureExtractor`.
///
/// Layout is row-major `[total_frames, num_mels]`, where `valid_frames = audio_samples / hop_length`
/// and `total_frames = valid_frames + 1` (the trailing STFT frame at index `valid_frames` is masked
/// to `0.0`, matching PyTorch `torch.stft(..., center=True)` + `attention_mask`).
#[derive(Debug, Clone, PartialEq)]
pub struct LogMelFeatures {
    /// Row-major FP32 features of shape `[total_frames, num_mels]`.
    pub data: Vec<f32>,
    /// Total STFT frame count (`valid_frames + 1`), matching `input_features.shape[1]`.
    pub total_frames: usize,
    /// Valid unmasked frame count (`audio_samples / hop_length`), matching `attention_mask.sum()`.
    pub valid_frames: usize,
    /// Number of Mel bins per frame (`128`).
    pub num_mels: usize,
}

impl LogMelFeatures {
    /// Returns the flat FP32 slice covering only `[0..valid_frames, num_mels]`.
    pub fn valid_data(&self) -> &[f32] {
        &self.data[..self.valid_frames * self.num_mels]
    }

    /// Returns frame `frame_idx` (`num_mels` elements), or `None` if out of bounds.
    pub fn frame(&self, frame_idx: usize) -> Option<&[f32]> {
        if frame_idx >= self.total_frames {
            return None;
        }
        let start = frame_idx * self.num_mels;
        Some(&self.data[start..start + self.num_mels])
    }

    /// Returns the boolean attention mask of length `total_frames` (`true` for `< valid_frames`).
    pub fn attention_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.total_frames];
        for slot in mask.iter_mut().take(self.valid_frames) {
            *slot = true;
        }
        mask
    }
}

/// Exact FP32 log-Mel feature extractor matching `CohereLabs/cohere-transcribe-2.0`
/// and upstream `transformers` `CohereAsrFeatureExtractor`.
#[derive(Debug, Clone)]
pub struct CohereAsrFeatureExtractor {
    config: LogMelConfig,
    /// Centered symmetric Hann window promoted to FP64 for STFT windowing.
    window_f64: Vec<f64>,
    /// Row-major FP32 Slaney Mel filterbank of shape `[num_mels, n_fft / 2 + 1]`.
    mel_filters: Vec<f32>,
    /// Inclusive-start / exclusive-end non-zero bin range `[start, end)` per Mel filter.
    /// IEEE-754 guarantees skipping exact `0.0` weights yields 0-ULP identical sums.
    mel_spans: Vec<(usize, usize)>,
    /// Number of positive-frequency FFT bins (`n_fft / 2 + 1`).
    num_freq_bins: usize,
    /// Precomputed radix-2 FFT bit-reversal permutation table.
    bit_rev: Vec<usize>,
    /// Flat contiguous radix-2 FFT twiddle factors `(cos, -sin)` across all stages.
    twiddles_re: Vec<f64>,
    twiddles_im: Vec<f64>,
    stage_offsets: Vec<usize>,
}

static DEFAULT_EXTRACTOR: OnceLock<CohereAsrFeatureExtractor> = OnceLock::new();

impl CohereAsrFeatureExtractor {
    /// Creates a new feature extractor from `config`, precomputing the Hann window,
    /// Slaney Mel filterbank, sparse non-zero filter spans, and flat FFT tables.
    pub fn new(config: LogMelConfig) -> Result<Self, AudioError> {
        config.validate()?;
        let num_freq_bins = config.n_fft / 2 + 1;
        let window = build_centered_hann_window(config.n_fft, config.win_length);
        let window_f64 = window.iter().map(|&v| f64::from(v)).collect();
        let mel_filters = build_slaney_mel_filterbank(
            num_freq_bins,
            config.num_mels,
            config.fmin_hz,
            config.fmax_hz,
            config.sample_rate_hz,
        );
        let mel_spans = build_mel_spans(&mel_filters, config.num_mels, num_freq_bins);
        let (bit_rev, twiddles_re, twiddles_im, stage_offsets) = build_fft_tables(config.n_fft);

        Ok(Self {
            config,
            window_f64,
            mel_filters,
            mel_spans,
            num_freq_bins,
            bit_rev,
            twiddles_re,
            twiddles_im,
            stage_offsets,
        })
    }

    /// Creates a deterministic extractor (`dither = 0.0`) with standard Cohere ASR defaults.
    pub fn default_deterministic() -> Self {
        Self::new(LogMelConfig::deterministic()).expect("default LogMelConfig is valid")
    }

    /// Returns a process-wide cached default extractor (`dither = 0.0` base config).
    pub fn cached_default() -> &'static Self {
        DEFAULT_EXTRACTOR.get_or_init(Self::default_deterministic)
    }

    /// Returns the extractor configuration.
    pub fn config(&self) -> LogMelConfig {
        self.config
    }

    /// Returns the precomputed FP32 Slaney Mel filterbank of shape `[num_mels, n_fft / 2 + 1]`.
    pub fn mel_filters(&self) -> &[f32] {
        &self.mel_filters
    }

    /// Extracts normalized FP32 log-Mel features from `16 kHz` mono PCM samples.
    ///
    /// Rejects empty audio with [`AudioError::EmptyInput`] and audio producing fewer than
    /// `2` valid Mel frames (`< 2 * hop_length` samples) with [`AudioError::TooShort`] to
    /// guard against `0 / 0 = NaN` in Bessel (`ddof = 1`) normalization.
    pub fn extract_log_mel(&self, pcm_samples: &[f32]) -> Result<LogMelFeatures, AudioError> {
        self.extract_log_mel_with_dither(pcm_samples, self.config.dither)
    }

    /// Extracts normalized FP32 log-Mel features overriding only `dither`, reusing all
    /// precomputed Hann window, sparse Mel filterbank, and FFT tables.
    pub fn extract_log_mel_with_dither(
        &self,
        pcm_samples: &[f32],
        dither: f32,
    ) -> Result<LogMelFeatures, AudioError> {
        if !dither.is_finite() || dither < 0.0 {
            return Err(AudioError::InvalidConfig {
                reason: format!("dither must be finite and >= 0.0, got {dither}"),
            });
        }
        if pcm_samples.is_empty() {
            return Err(AudioError::EmptyInput);
        }
        if pcm_samples.iter().any(|sample| !sample.is_finite()) {
            return Err(AudioError::CorruptStream {
                reason: "input audio contains non-finite (NaN/Inf) sample".to_string(),
            });
        }

        let min_samples = MIN_VALID_MEL_FRAMES.saturating_mul(self.config.hop_length);
        let valid_frames = pcm_samples.len() / self.config.hop_length;
        if valid_frames < MIN_VALID_MEL_FRAMES {
            return Err(AudioError::TooShort {
                actual_samples: pcm_samples.len(),
                min_samples,
                sample_rate_hz: self.config.sample_rate_hz,
            });
        }

        // Build constant zero-padded buffer: [pad zeros | preemphasized signal | pad zeros].
        let pad = self.config.n_fft / 2;
        let len = pcm_samples.len();
        let mut padded = vec![0.0_f32; len + 2 * pad];
        let signal = &mut padded[pad..pad + len];
        signal.copy_from_slice(pcm_samples);

        // Optional deterministic Gaussian dither seeded by valid waveform length.
        if dither > 0.0 {
            apply_seeded_dither(signal, dither);
        }

        // Preemphasis: y[0] = x[0], y[t] = x[t] - preemphasis * x[t - 1].
        if self.config.preemphasis != 0.0 {
            let coef = self.config.preemphasis;
            let mut prev = signal[0];
            for sample in signal.iter_mut().skip(1) {
                let curr = *sample;
                *sample = curr - coef * prev;
                prev = curr;
            }
        }

        let total_frames = valid_frames + 1;
        let num_mels = self.config.num_mels;
        let n_fft = self.config.n_fft;
        let half_n = n_fft / 2;
        let hop = self.config.hop_length;
        let mut features = vec![0.0_f32; total_frames * num_mels];

        let mut fft_re = vec![0.0_f64; n_fft];
        let mut fft_im = vec![0.0_f64; n_fft];
        let mut power0 = vec![0.0_f32; self.num_freq_bins];
        let mut power1 = vec![0.0_f32; self.num_freq_bins];

        // Pack pairs of real windowed frames into one complex FP64 FFT (`z = x0 + i*x1`),
        // cutting FFT butterflies in half with <= 1e-15 FP64 precision (0-ULP FP32 parity).
        let mut frame_idx = 0usize;
        while frame_idx + 1 < valid_frames {
            let s0 = frame_idx * hop;
            let s1 = (frame_idx + 1) * hop;
            let f0 = &padded[s0..s0 + n_fft];
            let f1 = &padded[s1..s1 + n_fft];

            for (((&rev, &w), &x0), &x1) in self
                .bit_rev
                .iter()
                .zip(self.window_f64.iter())
                .zip(f0.iter())
                .zip(f1.iter())
            {
                fft_re[rev] = f64::from(x0) * w;
                fft_im[rev] = f64::from(x1) * w;
            }

            run_radix2_fft(
                &mut fft_re,
                &mut fft_im,
                &self.twiddles_re,
                &self.twiddles_im,
                &self.stage_offsets,
            );

            // Unpack conjugate-symmetric real transforms X0 and X1.
            let r0 = fft_re[0] as f32;
            let i0 = fft_im[0] as f32;
            power0[0] = r0.abs() * r0.abs();
            power1[0] = i0.abs() * i0.abs();

            let rh = fft_re[half_n] as f32;
            let ih = fft_im[half_n] as f32;
            power0[half_n] = rh.abs() * rh.abs();
            power1[half_n] = ih.abs() * ih.abs();

            for k in 1..half_n {
                let nk = n_fft - k;
                let z_re = fft_re[k];
                let z_im = fft_im[k];
                let zn_re = fft_re[nk];
                let zn_im = fft_im[nk];

                let x0_re = (0.5 * (z_re + zn_re)) as f32;
                let x0_im = (0.5 * (z_im - zn_im)) as f32;
                let m0 = (x0_re * x0_re + x0_im * x0_im).sqrt();
                power0[k] = m0 * m0;

                let x1_re = (0.5 * (z_im + zn_im)) as f32;
                let x1_im = (0.5 * (zn_re - z_re)) as f32;
                let m1 = (x1_re * x1_re + x1_im * x1_im).sqrt();
                power1[k] = m1 * m1;
            }

            self.apply_sparse_mel_log(
                &power0,
                &mut features[frame_idx * num_mels..(frame_idx + 1) * num_mels],
            );
            self.apply_sparse_mel_log(
                &power1,
                &mut features[(frame_idx + 1) * num_mels..(frame_idx + 2) * num_mels],
            );

            frame_idx += 2;
        }

        if frame_idx < valid_frames {
            let start = frame_idx * hop;
            let frame_slice = &padded[start..start + n_fft];
            for ((&rev, &w), &sample) in self
                .bit_rev
                .iter()
                .zip(self.window_f64.iter())
                .zip(frame_slice.iter())
            {
                fft_re[rev] = f64::from(sample) * w;
                fft_im[rev] = 0.0;
            }
            run_radix2_fft(
                &mut fft_re,
                &mut fft_im,
                &self.twiddles_re,
                &self.twiddles_im,
                &self.stage_offsets,
            );
            for ((out_p, &re_f64), &im_f64) in
                power0.iter_mut().zip(fft_re.iter()).zip(fft_im.iter())
            {
                let re = re_f64 as f32;
                let im = im_f64 as f32;
                let mag = (re * re + im * im).sqrt();
                *out_p = mag * mag;
            }
            self.apply_sparse_mel_log(
                &power0,
                &mut features[frame_idx * num_mels..(frame_idx + 1) * num_mels],
            );
        }

        // Row-major cache-friendly per-bin Bessel z-normalization (ddof = 1) over [0..valid_frames].
        // Sweeps contiguous Mel rows in exact ascending frame order (0-ULP identical to column-major).
        let count_f64 = valid_frames as f64;
        let denom_var_f64 = (valid_frames - 1) as f64;
        let mut sums = vec![0.0_f64; num_mels];
        for frame_idx in 0..valid_frames {
            let row = &features[frame_idx * num_mels..(frame_idx + 1) * num_mels];
            for (acc, &val) in sums.iter_mut().zip(row.iter()) {
                *acc += f64::from(val);
            }
        }
        let mut means = vec![0.0_f32; num_mels];
        for (m, &s) in means.iter_mut().zip(sums.iter()) {
            *m = (s / count_f64) as f32;
        }

        let mut sq_sums = vec![0.0_f64; num_mels];
        for frame_idx in 0..valid_frames {
            let row = &features[frame_idx * num_mels..(frame_idx + 1) * num_mels];
            for ((acc, &val), &mean) in sq_sums.iter_mut().zip(row.iter()).zip(means.iter()) {
                let diff = f64::from(val - mean);
                *acc += diff * diff;
            }
        }
        let mut denoms = vec![0.0_f32; num_mels];
        for (d, &sq) in denoms.iter_mut().zip(sq_sums.iter()) {
            *d = ((sq / denom_var_f64) as f32).sqrt() + NORMALIZE_EPS;
        }

        for frame_idx in 0..valid_frames {
            let row = &mut features[frame_idx * num_mels..(frame_idx + 1) * num_mels];
            for ((slot, &mean), &denom) in row.iter_mut().zip(means.iter()).zip(denoms.iter()) {
                *slot = (*slot - mean) / denom;
            }
        }

        Ok(LogMelFeatures {
            data: features,
            total_frames,
            valid_frames,
            num_mels,
        })
    }

    #[inline]
    fn apply_sparse_mel_log(&self, power: &[f32], out_row: &mut [f32]) {
        for (mel_idx, (out_val, &(start, end))) in
            out_row.iter_mut().zip(self.mel_spans.iter()).enumerate()
        {
            let row_base = mel_idx * self.num_freq_bins;
            let filt_slice = &self.mel_filters[row_base + start..row_base + end];
            let pow_slice = &power[start..end];
            let mut mel_energy = 0.0_f32;
            for (&w, &p) in filt_slice.iter().zip(pow_slice.iter()) {
                mel_energy += w * p;
            }
            *out_val = (mel_energy + LOG_ZERO_GUARD).ln();
        }
    }
}

/// Convenience helper extracting standard `CohereAsrFeatureExtractor` FP32 log-Mel features
/// with the specified `dither` amplitude (`0.0` for deterministic parity mode).
pub fn extract_log_mel(pcm_samples: &[f32], dither: f32) -> Result<LogMelFeatures, AudioError> {
    CohereAsrFeatureExtractor::cached_default().extract_log_mel_with_dither(pcm_samples, dither)
}

/// Builds a symmetric FP32 Hann window (`periodic = false`, `N - 1`) centered in `n_fft`,
/// matching PyTorch `torch.hann_window(win_length, periodic=False)` (`0.5 * (1 - cos(step * n))`).
fn build_centered_hann_window(n_fft: usize, win_length: usize) -> Vec<f32> {
    let mut window = vec![0.0_f32; n_fft];
    let pad_left = (n_fft - win_length) / 2;
    if win_length == 1 {
        window[pad_left] = 1.0;
        return window;
    }
    let step = ((2.0 * PI) / ((win_length - 1) as f64)) as f32;
    for (n, slot) in window[pad_left..pad_left + win_length]
        .iter_mut()
        .enumerate()
    {
        *slot = 0.5_f32 * (1.0_f32 - (step * (n as f32)).cos());
    }
    window
}

/// Builds the FP32 Slaney Mel filterbank `[num_mels, num_freq_bins]` matching
/// `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney", dtype=np.float32)`.
fn build_slaney_mel_filterbank(
    num_freq_bins: usize,
    num_mels: usize,
    fmin_hz: f64,
    fmax_hz: f64,
    sample_rate_hz: u32,
) -> Vec<f32> {
    let mel_min = hertz_to_mel_slaney(fmin_hz);
    let mel_max = hertz_to_mel_slaney(fmax_hz);

    let num_points = num_mels + 2;
    let mut filter_freqs = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let frac = (i as f64) / ((num_points - 1) as f64);
        let mel = mel_min + (mel_max - mel_min) * frac;
        filter_freqs.push(mel_to_hertz_slaney(mel));
    }

    let nyquist_int = f64::from(sample_rate_hz / 2);
    let mut fft_freqs = Vec::with_capacity(num_freq_bins);
    for k in 0..num_freq_bins {
        let frac = (k as f64) / ((num_freq_bins - 1) as f64);
        fft_freqs.push(nyquist_int * frac);
    }

    let mut filters = vec![0.0_f32; num_mels * num_freq_bins];
    for mel_idx in 0..num_mels {
        let f_left = filter_freqs[mel_idx];
        let f_center = filter_freqs[mel_idx + 1];
        let f_right = filter_freqs[mel_idx + 2];
        let left_diff = f_center - f_left;
        let right_diff = f_right - f_center;
        let enorm = 2.0 / (f_right - f_left);

        let row = &mut filters[mel_idx * num_freq_bins..(mel_idx + 1) * num_freq_bins];
        for (k, &fft_freq) in fft_freqs.iter().enumerate() {
            let down_slope = (fft_freq - f_left) / left_diff;
            let up_slope = (f_right - fft_freq) / right_diff;
            // Match transformers: triangular filter computed in f64, cast to f32, then scaled by f64 enorm.
            let tri_f32 = down_slope.min(up_slope).max(0.0) as f32;
            row[k] = (f64::from(tri_f32) * enorm) as f32;
        }
    }

    filters
}

fn hertz_to_mel_slaney(freq_hz: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    if freq_hz >= MIN_LOG_HERTZ {
        let logstep = 27.0 / 6.4_f64.ln();
        MIN_LOG_MEL + (freq_hz / MIN_LOG_HERTZ).ln() * logstep
    } else {
        3.0 * freq_hz / 200.0
    }
}

fn mel_to_hertz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    if mel >= MIN_LOG_MEL {
        let logstep = 6.4_f64.ln() / 27.0;
        MIN_LOG_HERTZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

fn build_mel_spans(
    mel_filters: &[f32],
    num_mels: usize,
    num_freq_bins: usize,
) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(num_mels);
    for mel_idx in 0..num_mels {
        let row = &mel_filters[mel_idx * num_freq_bins..(mel_idx + 1) * num_freq_bins];
        let first = row.iter().position(|&w| w != 0.0);
        let last = row.iter().rposition(|&w| w != 0.0);
        match (first, last) {
            (Some(s), Some(e)) => spans.push((s, e + 1)),
            _ => spans.push((0, 0)),
        }
    }
    spans
}

fn build_fft_tables(n_fft: usize) -> (Vec<usize>, Vec<f64>, Vec<f64>, Vec<usize>) {
    let bits = n_fft.trailing_zeros();
    let mut bit_rev = vec![0usize; n_fft];
    for (i, slot) in bit_rev.iter_mut().enumerate() {
        *slot = i.reverse_bits() >> (usize::BITS - bits);
    }

    let mut twiddles_re = Vec::with_capacity(n_fft);
    let mut twiddles_im = Vec::with_capacity(n_fft);
    let mut stage_offsets = Vec::with_capacity(bits as usize);
    let mut half_size = 1usize;
    while half_size < n_fft {
        stage_offsets.push(twiddles_re.len());
        let step = half_size * 2;
        let angle_step = -2.0 * PI / (step as f64);
        for k in 0..half_size {
            let angle = angle_step * (k as f64);
            twiddles_re.push(angle.cos());
            twiddles_im.push(angle.sin());
        }
        half_size = step;
    }

    (bit_rev, twiddles_re, twiddles_im, stage_offsets)
}

fn run_radix2_fft(
    re: &mut [f64],
    im: &mut [f64],
    twiddles_re: &[f64],
    twiddles_im: &[f64],
    stage_offsets: &[usize],
) {
    let n = re.len();
    // Stage 0 (half_size = 1, w = (1, 0)): pure add/sub without multiplies.
    if !stage_offsets.is_empty() {
        let mut base = 0usize;
        while base < n {
            let e_re = re[base];
            let e_im = im[base];
            let o_re = re[base + 1];
            let o_im = im[base + 1];
            re[base] = e_re + o_re;
            im[base] = e_im + o_im;
            re[base + 1] = e_re - o_re;
            im[base + 1] = e_im - o_im;
            base += 2;
        }
    }
    // Stage 1 (half_size = 2, w0 = (1, 0), w1 = (0, -1)): zero trig multiplies.
    if stage_offsets.len() >= 2 {
        let mut base = 0usize;
        while base < n {
            // k = 0: w = (1, 0)
            let e0_re = re[base];
            let e0_im = im[base];
            let o0_re = re[base + 2];
            let o0_im = im[base + 2];
            re[base] = e0_re + o0_re;
            im[base] = e0_im + o0_im;
            re[base + 2] = e0_re - o0_re;
            im[base + 2] = e0_im - o0_im;

            // k = 1: w = (0, -1) => t = (o_im, -o_re)
            let e1_re = re[base + 1];
            let e1_im = im[base + 1];
            let o1_re = re[base + 3];
            let o1_im = im[base + 3];
            re[base + 1] = e1_re + o1_im;
            im[base + 1] = e1_im - o1_re;
            re[base + 3] = e1_re - o1_im;
            im[base + 3] = e1_im + o1_re;
            base += 4;
        }
    }
    for (stage_idx, &offset) in stage_offsets.iter().enumerate().skip(2) {
        let half_size = 1usize << stage_idx;
        let step = half_size << 1;
        let w_re_slice = &twiddles_re[offset..offset + half_size];
        let w_im_slice = &twiddles_im[offset..offset + half_size];
        let mut base = 0usize;
        while base < n {
            for k in 0..half_size {
                let even = base + k;
                let odd = even + half_size;
                let w_re = w_re_slice[k];
                let w_im = w_im_slice[k];
                let o_re = re[odd];
                let o_im = im[odd];
                let t_re = w_re * o_re - w_im * o_im;
                let t_im = w_re * o_im + w_im * o_re;
                let e_re = re[even];
                let e_im = im[even];
                re[even] = e_re + t_re;
                im[even] = e_im + t_im;
                re[odd] = e_re - t_re;
                im[odd] = e_im - t_im;
            }
            base += step;
        }
    }
}

/// Applies deterministic Gaussian dither seeded by the waveform's valid sample length,
/// matching `CohereAsrFeatureExtractor`'s batch-composition-invariant seeding contract.
///
/// Note: this uses a deterministic Rust-side `splitmix64` PRNG rather than PyTorch's RNG
/// stream, so non-zero dither is reproducible across Rust runs but not bit-identical to
/// PyTorch; upstream oracle parity mode uses `dither = 0.0`.
fn apply_seeded_dither(signal: &mut [f32], dither: f32) {
    let mut state = signal.len() as u64;
    let mut i = 0usize;
    while i < signal.len() {
        let u1 = next_open_unit_f64(&mut state);
        let u2 = next_unit_f64(&mut state);
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        signal[i] += dither * (radius * theta.cos()) as f32;
        if i + 1 < signal.len() {
            signal[i + 1] += dither * (radius * theta.sin()) as f32;
        }
        i += 2;
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_unit_f64(state: &mut u64) -> f64 {
    let bits = splitmix64(state) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn next_open_unit_f64(state: &mut u64) -> f64 {
    let u = next_unit_f64(state);
    u.max(f64::MIN_POSITIVE)
}
