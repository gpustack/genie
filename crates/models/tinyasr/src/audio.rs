#![forbid(unsafe_code)]

//! TinyASR Kaldi-style 80-bin log-Mel features.
//!
//! Algorithm reference: dkaraush/tinyasr `src/fbank.rs`, Apache-2.0.

use thiserror::Error;

pub const TINYASR_BINS: usize = 80;
pub const TINYASR_FRAME_LENGTH: usize = 400;
pub const TINYASR_HOP_LENGTH: usize = 160;
pub const TINYASR_FFT_SIZE: usize = 512;

const BINS: usize = TINYASR_BINS;
const LEN: usize = TINYASR_FRAME_LENGTH;
const SHIFT: usize = TINYASR_HOP_LENGTH;
const FFT: usize = TINYASR_FFT_SIZE;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TinyAsrAudioError {
    #[error("audio input is empty")]
    EmptyInput,
    #[error("audio input contains a non-finite sample")]
    NonFiniteSample,
    #[error("audio input is empty")]
    EmptyFrameInput,
    #[error("frame output must contain {TINYASR_BINS} values")]
    InvalidOutputLength,
    #[error("feature data does not match the frame count")]
    InvalidFeatureShape,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TinyAsrFeatures {
    data: Vec<f32>,
    num_frames: usize,
}

impl TinyAsrFeatures {
    pub fn from_data(data: Vec<f32>, num_frames: usize) -> Result<Self, TinyAsrAudioError> {
        if data.len() != num_frames * TINYASR_BINS {
            return Err(TinyAsrAudioError::InvalidFeatureShape);
        }
        Ok(Self { data, num_frames })
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn num_frames(&self) -> usize {
        self.num_frames
    }

    pub fn num_mels(&self) -> usize {
        BINS
    }

    pub fn frame(&self, index: usize) -> Option<&[f32]> {
        if index >= self.num_frames {
            return None;
        }
        let start = index * BINS;
        Some(&self.data[start..start + BINS])
    }
}

#[derive(Debug)]
struct Mel {
    first: usize,
    weights: Vec<f32>,
}

#[derive(Debug)]
pub struct TinyAsrFeatureExtractor {
    window: Vec<f32>,
    mel: Vec<Mel>,
    tw: Vec<(f32, f32)>,
}

impl Default for TinyAsrFeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl TinyAsrFeatureExtractor {
    pub fn new() -> Self {
        let window = (0..LEN)
            .map(|index| {
                (0.5 - 0.5 * (2.0 * core::f64::consts::PI * index as f64 / (LEN - 1) as f64).cos())
                    .powf(0.85) as f32
            })
            .collect();
        let (low, high) = (mel_scale(20.0), mel_scale(8000.0 - 400.0));
        let delta = (high - low) / (BINS + 1) as f64;
        let mel = (0..BINS)
            .map(|bin| {
                let left = low + bin as f64 * delta;
                let center = low + (bin + 1) as f64 * delta;
                let right = low + (bin + 2) as f64 * delta;
                let mut first = usize::MAX;
                let mut weights = Vec::new();
                for index in 0..FFT / 2 {
                    let frequency = mel_scale(index as f64 * 16000.0 / FFT as f64);
                    if frequency > left && frequency < right {
                        if first == usize::MAX {
                            first = index;
                        }
                        weights.push(if frequency <= center {
                            (frequency - left) / (center - left)
                        } else {
                            (right - frequency) / (right - center)
                        } as f32);
                    }
                }
                Mel { first, weights }
            })
            .collect();
        let tw = (0..FFT / 2)
            .map(|index| {
                let angle = -2.0 * core::f64::consts::PI * index as f64 / FFT as f64;
                (angle.cos() as f32, angle.sin() as f32)
            })
            .collect();
        Self { window, mel, tw }
    }

    pub fn num_frames(sample_count: usize) -> usize {
        (sample_count + SHIFT / 2) / SHIFT
    }

    pub fn num_ready(sample_count: usize) -> usize {
        if sample_count < 280 {
            0
        } else {
            (sample_count - 280) / SHIFT + 1
        }
    }

    pub fn extract(&self, pcm: &[f32]) -> Result<TinyAsrFeatures, TinyAsrAudioError> {
        if pcm.is_empty() {
            return Err(TinyAsrAudioError::EmptyInput);
        }
        if pcm.iter().any(|sample| !sample.is_finite()) {
            return Err(TinyAsrAudioError::NonFiniteSample);
        }
        let num_frames = Self::num_frames(pcm.len());
        let data = self.frames(pcm, 0, num_frames);
        Ok(TinyAsrFeatures { data, num_frames })
    }

    pub fn frame(
        &self,
        pcm: &[f32],
        frame_index: usize,
        output: &mut [f32],
    ) -> Result<(), TinyAsrAudioError> {
        if pcm.is_empty() {
            return Err(TinyAsrAudioError::EmptyFrameInput);
        }
        if output.len() != BINS {
            return Err(TinyAsrAudioError::InvalidOutputLength);
        }
        self.frame_at(pcm, 0, frame_index, output);
        Ok(())
    }

    fn frames(&self, pcm: &[f32], first: usize, last: usize) -> Vec<f32> {
        self.frames_at(pcm, 0, first, last)
    }

    fn frames_at(&self, pcm: &[f32], offset: usize, first: usize, last: usize) -> Vec<f32> {
        let mut output = vec![0.0; (last - first) * BINS];
        for frame in first..last {
            let start = (frame - first) * BINS;
            self.frame_at(pcm, offset, frame, &mut output[start..start + BINS]);
        }
        output
    }

    fn frame_at(&self, pcm: &[f32], offset: usize, frame_index: usize, output: &mut [f32]) {
        let sample_count = (offset + pcm.len()) as isize;
        let start = (frame_index * SHIFT) as isize + (SHIFT / 2) as isize - (LEN / 2) as isize;
        let mut window = [0.0_f32; LEN];
        if start >= offset as isize && (start as usize + LEN) <= offset + pcm.len() {
            let start = start as usize - offset;
            window.copy_from_slice(&pcm[start..start + LEN]);
        } else {
            for (index, sample) in window.iter_mut().enumerate() {
                let mut position = start + index as isize;
                while position < 0 || position >= sample_count {
                    position = if position < 0 {
                        -position - 1
                    } else {
                        2 * sample_count - 1 - position
                    };
                }
                *sample = pcm[position as usize - offset];
            }
        }
        let mean = window.iter().sum::<f32>() / LEN as f32;
        window.iter_mut().for_each(|value| *value -= mean);
        for index in (1..LEN).rev() {
            window[index] -= 0.97 * window[index - 1];
        }
        window[0] -= 0.97 * window[0];

        const HALF_FFT: usize = FFT / 2;
        let mut real = [0.0_f32; HALF_FFT];
        let mut imaginary = [0.0_f32; HALF_FFT];
        for index in 0..LEN / 2 {
            real[index] = window[index * 2] * self.window[index * 2];
            imaginary[index] = window[index * 2 + 1] * self.window[index * 2 + 1];
        }
        self.fft_half(&mut real, &mut imaginary);
        let mut power = [0.0_f32; HALF_FFT];
        let first = real[0] + imaginary[0];
        power[0] = first * first;
        for index in 1..HALF_FFT / 2 {
            let opposite = HALF_FFT - index;
            let (real_a, imaginary_a) = (real[index], imaginary[index]);
            let (real_b, imaginary_b) = (real[opposite], imaginary[opposite]);
            let even_real = 0.5 * (real_a + real_b);
            let even_imaginary = 0.5 * (imaginary_a - imaginary_b);
            let odd_real = 0.5 * (imaginary_a + imaginary_b);
            let odd_imaginary = 0.5 * (real_b - real_a);
            let (cosine, sine) = self.tw[index];
            let rotated_real = odd_real * cosine - odd_imaginary * sine;
            let rotated_imaginary = odd_real * sine + odd_imaginary * cosine;
            let sum_real = even_real + rotated_real;
            let sum_imaginary = even_imaginary + rotated_imaginary;
            let difference_real = even_real - rotated_real;
            let difference_imaginary = even_imaginary - rotated_imaginary;
            power[index] = sum_real * sum_real + sum_imaginary * sum_imaginary;
            power[opposite] =
                difference_real * difference_real + difference_imaginary * difference_imaginary;
        }
        let midpoint = HALF_FFT / 2;
        power[midpoint] =
            real[midpoint] * real[midpoint] + imaginary[midpoint] * imaginary[midpoint];
        for (output, filter) in output.iter_mut().zip(&self.mel) {
            let energy = filter
                .weights
                .iter()
                .zip(&power[filter.first..])
                .map(|(weight, value)| weight * value)
                .sum::<f32>();
            *output = energy.max(f32::EPSILON).ln();
        }
    }

    fn fft_half(&self, real: &mut [f32; FFT / 2], imaginary: &mut [f32; FFT / 2]) {
        const HALF_FFT: usize = FFT / 2;
        let mut reversed = 0usize;
        for index in 1..HALF_FFT {
            let mut bit = HALF_FFT >> 1;
            while reversed & bit != 0 {
                reversed ^= bit;
                bit >>= 1;
            }
            reversed |= bit;
            if index < reversed {
                real.swap(index, reversed);
                imaginary.swap(index, reversed);
            }
        }
        let mut length = 2;
        while length <= HALF_FFT {
            let step = FFT / length;
            for start in (0..HALF_FFT).step_by(length) {
                for index in 0..length / 2 {
                    let (cosine, sine) = self.tw[index * step];
                    let even = start + index;
                    let odd = even + length / 2;
                    let rotated_real = real[odd] * cosine - imaginary[odd] * sine;
                    let rotated_imaginary = real[odd] * sine + imaginary[odd] * cosine;
                    real[odd] = real[even] - rotated_real;
                    imaginary[odd] = imaginary[even] - rotated_imaginary;
                    real[even] += rotated_real;
                    imaginary[even] += rotated_imaginary;
                }
            }
            length <<= 1;
        }
    }
}

fn mel_scale(frequency: f64) -> f64 {
    1127.0 * (1.0 + frequency / 700.0).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_frame_counts() {
        assert_eq!(TinyAsrFeatureExtractor::num_frames(0), 0);
        assert_eq!(TinyAsrFeatureExtractor::num_frames(80), 1);
        assert_eq!(TinyAsrFeatureExtractor::num_frames(160), 1);
        assert_eq!(TinyAsrFeatureExtractor::num_frames(240), 2);
        assert_eq!(TinyAsrFeatureExtractor::num_ready(279), 0);
        assert_eq!(TinyAsrFeatureExtractor::num_ready(280), 1);
    }

    #[test]
    fn silence_has_log_epsilon_features() {
        let extractor = TinyAsrFeatureExtractor::new();
        let features = extractor.extract(&[0.0; 400]).unwrap();
        assert_eq!(features.num_frames(), 3);
        assert!(features
            .data()
            .iter()
            .all(|value| *value == f32::EPSILON.ln()));
        assert!(features.frame(3).is_none());
    }

    #[test]
    fn matches_mlx_reference_features() {
        let pcm: Vec<f32> = (0..400)
            .map(|index| (index % 17) as f32 / 17.0 - 0.5)
            .collect();
        let features = TinyAsrFeatureExtractor::new().extract(&pcm).unwrap();
        let expected = [
            [
                -6.27383, -5.53954, -5.27816, -3.53531, -0.00430, 3.25129, 4.74168, 4.33668,
            ],
            [
                -8.53000, -8.51332, -8.51009, -7.63200, -4.06750, 1.99282, 4.83726, 4.35791,
            ],
            [
                -7.00490, -5.93139, -5.67091, -4.05536, -0.14519, 3.63003, 4.98117, 4.30570,
            ],
        ];
        let bins = [0, 1, 2, 7, 20, 40, 60, 79];
        for (frame, expected_frame) in expected.iter().enumerate() {
            for (index, bin) in bins.iter().enumerate() {
                let actual = features.frame(frame).unwrap()[*bin];
                assert!(
                    (actual - expected_frame[index]).abs() <= 0.0005,
                    "frame {frame} bin {bin}: expected {}, got {actual}",
                    expected_frame[index]
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_input() {
        let extractor = TinyAsrFeatureExtractor::new();
        assert_eq!(extractor.extract(&[]), Err(TinyAsrAudioError::EmptyInput));
        assert_eq!(
            extractor.extract(&[f32::NAN]),
            Err(TinyAsrAudioError::NonFiniteSample)
        );
        assert_eq!(
            extractor.frame(&[0.0], 0, &mut [0.0; 79]),
            Err(TinyAsrAudioError::InvalidOutputLength)
        );
    }
}
