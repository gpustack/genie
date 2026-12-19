use thiserror::Error;

/// Errors returned by audio decoding, resampling, feature extraction, and chunking.
///
/// Variants are structured so HTTP frontends can map them unambiguously:
/// - `EmptyInput`, `CorruptStream`, `TooShort`, `InvalidConfig` -> HTTP `400 Bad Request`
/// - `TooLong` -> HTTP `413 Payload Too Large`
/// - `UnsupportedFormat` -> HTTP `415 Unsupported Media Type`
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AudioError {
    /// Input byte buffer or waveform is empty (zero bytes or zero decoded samples).
    #[error("audio input is empty")]
    EmptyInput,

    /// Input container, format, or codec is unsupported.
    #[error("unsupported audio format or codec: {reason}")]
    UnsupportedFormat { reason: String },

    /// Input audio stream is corrupt, malformed, or truncated.
    #[error("corrupt or truncated audio stream: {reason}")]
    CorruptStream { reason: String },

    /// Audio is shorter than the minimum length required for valid Mel extraction (`< 2` frames).
    #[error(
        "audio too short: got {actual_samples} samples at {sample_rate_hz} Hz, \
         minimum is {min_samples} samples"
    )]
    TooShort {
        actual_samples: usize,
        min_samples: usize,
        sample_rate_hz: u32,
    },

    /// Decoded audio exceeds the configured maximum duration/sample cap.
    #[error(
        "audio duration exceeds limit of {max_duration_secs}s \
         ({max_samples} samples at {sample_rate_hz} Hz)"
    )]
    TooLong {
        max_duration_secs: u64,
        max_samples: usize,
        sample_rate_hz: u32,
    },

    /// Extractor or chunker configuration contains an invalid parameter.
    #[error("invalid audio configuration: {reason}")]
    InvalidConfig { reason: String },
}
