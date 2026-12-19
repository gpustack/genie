//! Pure-Rust audio ingress, exact FP32 log-Mel feature extraction, and disjoint
//! quiet-point chunking for ASR models.
//!
//! All stages are `#![forbid(unsafe_code)]` (inherited from workspace lints)
//! and have no C/FFI or external subprocess dependencies.

pub mod chunk;
pub mod decode;
pub mod error;
pub mod mel;
pub mod resample;

pub use chunk::{
    is_chinese_or_japanese_script, is_cjk_or_kana_char, join_chunk_texts, split_audio_chunks,
    split_audio_chunks_with_config, AudioChunk, ChunkConfig, DEFAULT_MAX_AUDIO_CLIP_SECS,
    DEFAULT_MIN_ENERGY_WINDOW_SAMPLES, DEFAULT_OVERLAP_CHUNK_SECS,
};
pub use decode::{
    decode_audio, decode_audio_owned, decode_audio_owned_with_hint, decode_audio_with_options,
    DecodeOptions, DecodedAudio, DEFAULT_MAX_AUDIO_SECS, MIN_AUDIO_SAMPLES, TARGET_SAMPLE_RATE_HZ,
};
pub use error::AudioError;
pub use mel::{
    extract_log_mel, CohereAsrFeatureExtractor, LogMelConfig, LogMelFeatures, DEFAULT_DITHER,
    DEFAULT_FMAX_HZ, DEFAULT_FMIN_HZ, DEFAULT_HOP_LENGTH, DEFAULT_NUM_MELS, DEFAULT_N_FFT,
    DEFAULT_PREEMPHASIS, DEFAULT_SAMPLE_RATE_HZ, DEFAULT_WIN_LENGTH, LOG_ZERO_GUARD,
    MIN_VALID_MEL_FRAMES, NORMALIZE_EPS,
};
pub use resample::{resample_mono, resample_to_16khz, MAX_SAMPLE_RATE_HZ};
