use crate::decode::TARGET_SAMPLE_RATE_HZ;
use crate::error::AudioError;
use crate::mel::DEFAULT_HOP_LENGTH;

/// Maximum clip duration in seconds before splitting (`35 s` = `560_000` samples at `16 kHz`).
pub const DEFAULT_MAX_AUDIO_CLIP_SECS: f64 = 35.0;

/// Boundary search window in seconds (`5 s` = `80_000` samples at `16 kHz`).
///
/// Despite the upstream `overlap_chunk_second` name, chunks are **disjoint**;
/// this parameter sets how far back from `idx + 35s` to search for a quiet split point
/// (`[idx + 30s, idx + 35s]`).
pub const DEFAULT_OVERLAP_CHUNK_SECS: f64 = 5.0;

/// RMS energy window step size in samples (`1_600` samples = `100 ms` at `16 kHz`).
pub const DEFAULT_MIN_ENERGY_WINDOW_SAMPLES: usize = 1_600;

/// Configuration for disjoint quiet-point audio chunking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkConfig {
    /// Audio sampling rate in Hz (`16_000`).
    pub sample_rate_hz: u32,
    /// Mel hop length in samples (`160`), used for frame-exact timestamp offset accumulation.
    pub hop_length: usize,
    /// Maximum chunk duration in seconds (`35.0`).
    pub max_audio_clip_secs: f64,
    /// Quiet-point lookback window in seconds (`5.0`).
    pub overlap_chunk_secs: f64,
    /// RMS energy window length in samples (`1_600` = `100 ms`).
    pub min_energy_window_samples: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            hop_length: DEFAULT_HOP_LENGTH,
            max_audio_clip_secs: DEFAULT_MAX_AUDIO_CLIP_SECS,
            overlap_chunk_secs: DEFAULT_OVERLAP_CHUNK_SECS,
            min_energy_window_samples: DEFAULT_MIN_ENERGY_WINDOW_SAMPLES,
        }
    }
}

impl ChunkConfig {
    fn validate(&self) -> Result<(), AudioError> {
        if self.sample_rate_hz == 0 {
            return Err(AudioError::InvalidConfig {
                reason: "sample_rate_hz must be non-zero".to_string(),
            });
        }
        if self.hop_length == 0 {
            return Err(AudioError::InvalidConfig {
                reason: "hop_length must be non-zero".to_string(),
            });
        }
        if !self.max_audio_clip_secs.is_finite() || self.max_audio_clip_secs <= 0.0 {
            return Err(AudioError::InvalidConfig {
                reason: format!(
                    "max_audio_clip_secs must be finite and > 0, got {}",
                    self.max_audio_clip_secs
                ),
            });
        }
        if !self.overlap_chunk_secs.is_finite() || self.overlap_chunk_secs < 0.0 {
            return Err(AudioError::InvalidConfig {
                reason: format!(
                    "overlap_chunk_secs must be finite and >= 0, got {}",
                    self.overlap_chunk_secs
                ),
            });
        }
        if self.min_energy_window_samples == 0 {
            return Err(AudioError::InvalidConfig {
                reason: "min_energy_window_samples must be non-zero".to_string(),
            });
        }
        let max_chunk_samples = (self.max_audio_clip_secs * f64::from(self.sample_rate_hz)).round();
        let min_chunk_floor = self
            .min_energy_window_samples
            .max(self.hop_length.saturating_mul(2));
        if !max_chunk_samples.is_finite() || max_chunk_samples < (min_chunk_floor as f64) {
            return Err(AudioError::InvalidConfig {
                reason: format!(
                    "max_audio_clip_secs ({}) at {} Hz yields fewer samples than minimum chunk floor ({})",
                    self.max_audio_clip_secs, self.sample_rate_hz, min_chunk_floor
                ),
            });
        }
        Ok(())
    }
}

/// One disjoint audio chunk produced by [`split_audio_chunks`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioChunk<'a> {
    /// Zero-based sequential chunk index.
    pub chunk_index: usize,
    /// Start sample offset in the original `16 kHz` waveform.
    pub start_sample: usize,
    /// Exclusive end sample offset in the original `16 kHz` waveform.
    pub end_sample: usize,
    /// Exact frame-aligned start timestamp offset in seconds, accumulated as
    /// `sum(preceding_chunk_samples / hop_length) * (hop_length / sample_rate_hz)`
    /// (`(preceding_chunk_samples / 160) as f64 * 0.01` at `16 kHz`).
    pub timestamp_offset_secs: f64,
    /// Disjoint slice of `16 kHz` mono FP32 PCM samples.
    pub samples: &'a [f32],
}

/// Splits `16 kHz` mono PCM audio into disjoint chunks of at most `35 s`, choosing
/// minimum-RMS quiet split points inside `[idx + 30s, idx + 35s]` in `1_600`-sample (`100 ms`)
/// windows.
///
/// Guarantees `sum(chunk.samples.len()) == pcm_samples.len()` and zero overlap.
pub fn split_audio_chunks(pcm_samples: &[f32]) -> Vec<AudioChunk<'_>> {
    split_audio_chunks_with_config(pcm_samples, ChunkConfig::default())
        .expect("default ChunkConfig is valid")
}

/// Splits mono PCM audio into disjoint chunks using an explicit [`ChunkConfig`].
pub fn split_audio_chunks_with_config(
    pcm_samples: &[f32],
    config: ChunkConfig,
) -> Result<Vec<AudioChunk<'_>>, AudioError> {
    config.validate()?;
    let total_samples = pcm_samples.len();
    if total_samples == 0 {
        return Ok(Vec::new());
    }

    let rate_f64 = f64::from(config.sample_rate_hz);
    let chunk_size = ((config.max_audio_clip_secs * rate_f64).round() as usize).max(1);
    let boundary_context_size = (config.overlap_chunk_secs * rate_f64).round() as usize;
    let hop_duration_secs = (config.hop_length as f64) / rate_f64;
    // Reserve at least 2 Mel frames (`MIN_VALID_MEL_FRAMES * hop_length`) for any trailing chunk
    // so downstream log-Mel extraction never rejects an orphan tail with `AudioError::TooShort`.
    let min_tail_samples = config.hop_length.saturating_mul(2);

    if total_samples <= chunk_size {
        return Ok(vec![AudioChunk {
            chunk_index: 0,
            start_sample: 0,
            end_sample: total_samples,
            timestamp_offset_secs: 0.0,
            samples: pcm_samples,
        }]);
    }

    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let mut preceding_valid_frames = 0usize;

    while idx < total_samples {
        let end = if idx.saturating_add(chunk_size) >= total_samples {
            total_samples
        } else {
            let search_start = idx
                .saturating_add(chunk_size)
                .saturating_sub(boundary_context_size)
                .max(idx);
            let search_end = idx.saturating_add(chunk_size).min(total_samples);
            let split_point = if search_end <= search_start {
                idx.saturating_add(chunk_size)
            } else {
                find_split_point_energy(
                    pcm_samples,
                    search_start,
                    search_end,
                    config.min_energy_window_samples,
                )
            };
            let min_chunk = idx
                .saturating_add(config.min_energy_window_samples.max(min_tail_samples))
                .min(search_end);
            let mut chosen_end = split_point.clamp(min_chunk, search_end);
            let remaining = total_samples.saturating_sub(chosen_end);
            if remaining > 0 && remaining < min_tail_samples {
                let min_split = idx.saturating_add(min_tail_samples);
                let pulled = total_samples.saturating_sub(min_tail_samples);
                if pulled >= min_split {
                    chosen_end = pulled;
                } else {
                    chosen_end = total_samples;
                }
            }
            chosen_end
        };

        let slice = &pcm_samples[idx..end];
        let timestamp_offset_secs = (preceding_valid_frames as f64) * hop_duration_secs;
        chunks.push(AudioChunk {
            chunk_index: chunks.len(),
            start_sample: idx,
            end_sample: end,
            timestamp_offset_secs,
            samples: slice,
        });
        preceding_valid_frames += slice.len() / config.hop_length;
        idx = end;
    }

    Ok(chunks)
}

/// Finds the quietest `window_samples`-sample window inside `waveform[start_idx..end_idx]`,
/// matching `CohereAsrFeatureExtractor._find_split_point_energy`.
fn find_split_point_energy(
    waveform: &[f32],
    start_idx: usize,
    end_idx: usize,
    window_samples: usize,
) -> usize {
    let segment = &waveform[start_idx..end_idx];
    if segment.len() <= window_samples {
        return usize::midpoint(start_idx, end_idx);
    }

    let mut min_energy = f64::INFINITY;
    let mut quietest_idx = start_idx;
    let upper = segment.len() - window_samples;
    let inv_len = 1.0_f64 / (window_samples as f64);

    let mut offset = 0usize;
    while offset < upper {
        let window = &segment[offset..offset + window_samples];
        let mut sq_sum = 0.0_f64;
        for &sample in window {
            let v = f64::from(sample);
            sq_sum += v * v;
        }
        let rms = (sq_sum * inv_len).sqrt();
        if rms < min_energy {
            min_energy = rms;
            quietest_idx = start_idx + offset;
        }
        offset += window_samples;
    }

    quietest_idx
}

/// Joins per-chunk transcription texts into a single transcript string.
///
/// Uses `""` (no separator) for `"zh"` or `"ja"`, or when `language` is `None` / empty / `"auto"`
/// and the majority of alphabetic characters in the joined text are CJK ideographs or Japanese
/// kana. Uses `" "` otherwise. Whitespace-only chunks are skipped and surrounding whitespace is
/// trimmed, matching upstream `CohereAsrV2Processor`.
pub fn join_chunk_texts(chunks: &[&str], language: Option<&str>) -> String {
    let non_empty: Vec<&str> = chunks
        .iter()
        .map(|text| text.trim())
        .filter(|text| !text.is_empty())
        .collect();
    if non_empty.is_empty() {
        return String::new();
    }

    let normalized_lang = language.map(|lang| lang.trim().to_ascii_lowercase());
    let no_space = match normalized_lang.as_deref() {
        Some("zh" | "ja") => true,
        None | Some("" | "auto") => {
            let combined = non_empty.concat();
            is_chinese_or_japanese_script(&combined)
        }
        Some(_) => false,
    };

    let separator = if no_space { "" } else { " " };
    non_empty.join(separator)
}

/// Returns `true` if `ch` is a CJK Unified/Compatibility Ideograph or Japanese kana
/// (Hiragana, Katakana, Katakana Phonetic Extensions, Halfwidth Katakana), matching
/// upstream `CohereAsrV2Processor._is_chinese_or_japanese_char`.
pub fn is_cjk_or_kana_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F
    )
}

/// Returns `true` when strictly more than half of the alphabetic characters in `text`
/// are CJK ideographs or Japanese kana, matching upstream `_is_chinese_or_japanese_script`.
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut letter_count = 0usize;
    let mut cjk_count = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            letter_count += 1;
            if is_cjk_or_kana_char(ch) {
                cjk_count += 1;
            }
        }
    }
    2 * cjk_count > letter_count
}
