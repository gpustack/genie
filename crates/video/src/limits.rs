//! Resource limits, decompression-bomb pre-checks, and structured errors for
//! isolated video decoding.

use std::fmt;

/// Default maximum compressed MP4/QuickTime input size (`64 MiB`).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;

/// Default sampling rate applied during decode (`2.0 fps`).
pub const DEFAULT_TARGET_FPS: f64 = 2.0;

/// Default maximum sampled frames returned per video (`600`, matching Muse Glimmer).
pub const DEFAULT_MAX_FRAMES: u32 = 600;

/// Default cumulative decoded RGB byte budget per request (`512 MiB`).
pub const DEFAULT_MAX_DECODED_BYTES: u64 = 512 * 1024 * 1024;

/// Default maximum decoded frame width or height in pixels (`8K` edge).
pub const DEFAULT_MAX_FRAME_EXTENT_PIXELS: u32 = 8_192;

/// Default maximum decoded pixels per frame (`4096 * 4096`).
pub const DEFAULT_MAX_FRAME_PIXELS: u64 = 16_777_216;

/// Default maximum container decode workload (`duration * fps * pixels`),
/// derived from a 5-minute 4K60 clip (`300 * 60 * 3840 * 2160 ≈ 1.49e11`).
pub const DEFAULT_MAX_CONTAINER_WORKLOAD_PIXELS: u64 = 150_000_000_000;

/// Default wall-clock timeout in milliseconds for the isolated helper process.
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// RGB24 bytes per decoded pixel.
pub const RGB_BYTES_PER_PIXEL: u64 = 3;

/// Floating-point moment tolerance matching `crates/vision` timestamp sampling.
const FRAME_MOMENT_TOLERANCE: f64 = 1e-9;

/// Resource limits enforced before and during video decoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoDecodeLimits {
    /// Maximum compressed container payload size in bytes (`DEFAULT_MAX_INPUT_BYTES`).
    pub max_input_bytes: usize,
    /// Target sampling rate in frames per second (`DEFAULT_TARGET_FPS`).
    pub target_fps: f64,
    /// Maximum sampled frames admitted per video (`DEFAULT_MAX_FRAMES`).
    pub max_frames: u32,
    /// Maximum cumulative decoded RGB24 bytes admitted per request (`DEFAULT_MAX_DECODED_BYTES`).
    pub max_decoded_bytes: u64,
    /// Maximum width or height per frame in pixels (`DEFAULT_MAX_FRAME_EXTENT_PIXELS`).
    pub max_frame_extent_pixels: u32,
    /// Maximum pixel count per frame (`DEFAULT_MAX_FRAME_PIXELS`).
    pub max_frame_pixels: u64,
    /// Maximum estimated container decode workload (`duration * effective_fps * width * height`).
    pub max_container_workload_pixels: u64,
    /// Wall-clock timeout in milliseconds for the out-of-process helper.
    pub timeout_ms: u64,
}

impl Default for VideoDecodeLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            target_fps: DEFAULT_TARGET_FPS,
            max_frames: DEFAULT_MAX_FRAMES,
            max_decoded_bytes: DEFAULT_MAX_DECODED_BYTES,
            max_frame_extent_pixels: DEFAULT_MAX_FRAME_EXTENT_PIXELS,
            max_frame_pixels: DEFAULT_MAX_FRAME_PIXELS,
            max_container_workload_pixels: DEFAULT_MAX_CONTAINER_WORKLOAD_PIXELS,
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
    }
}

impl VideoDecodeLimits {
    /// Overrides the maximum compressed container size in bytes.
    pub const fn with_max_input_bytes(mut self, max_input_bytes: usize) -> Self {
        self.max_input_bytes = max_input_bytes;
        self
    }

    /// Overrides the sampling rate in frames per second.
    pub const fn with_target_fps(mut self, target_fps: f64) -> Self {
        self.target_fps = target_fps;
        self
    }

    /// Overrides the maximum sampled frame count.
    pub const fn with_max_frames(mut self, max_frames: u32) -> Self {
        self.max_frames = max_frames;
        self
    }

    /// Overrides the cumulative decoded RGB byte budget.
    pub const fn with_max_decoded_bytes(mut self, max_decoded_bytes: u64) -> Self {
        self.max_decoded_bytes = max_decoded_bytes;
        self
    }

    /// Overrides the wall-clock helper timeout in milliseconds.
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Validates that all limit fields are finite, non-zero, and within hard ceilings.
    pub fn validate(&self) -> Result<(), VideoDecodeError> {
        if self.max_input_bytes == 0 || self.max_input_bytes > DEFAULT_MAX_INPUT_BYTES {
            return Err(VideoDecodeError::InvalidLimits {
                reason: format!(
                    "max_input_bytes must be in 1..={DEFAULT_MAX_INPUT_BYTES} (got {})",
                    self.max_input_bytes
                ),
            });
        }
        if !self.target_fps.is_finite() || self.target_fps <= 0.0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "target_fps must be finite and positive".to_owned(),
            });
        }
        if self.max_frames == 0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "max_frames must be greater than zero".to_owned(),
            });
        }
        if self.max_decoded_bytes == 0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "max_decoded_bytes must be greater than zero".to_owned(),
            });
        }
        if self.max_frame_extent_pixels == 0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "max_frame_extent_pixels must be greater than zero".to_owned(),
            });
        }
        if self.max_frame_pixels == 0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "max_frame_pixels must be greater than zero".to_owned(),
            });
        }
        if self.max_container_workload_pixels == 0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "max_container_workload_pixels must be greater than zero".to_owned(),
            });
        }
        if self.timeout_ms == 0 {
            return Err(VideoDecodeError::InvalidLimits {
                reason: "timeout_ms must be greater than zero".to_owned(),
            });
        }
        Ok(())
    }
}

/// Container metadata read during the pre-decode probe step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoProbeMetadata {
    /// Display-oriented frame width in pixels.
    pub width: u32,
    /// Display-oriented frame height in pixels.
    pub height: u32,
    /// Track orientation rotation in clockwise degrees (`0`, `90`, `180`, `270`).
    pub rotation_degrees: u32,
    /// Container duration in seconds.
    pub duration_secs: f64,
    /// Reported nominal stream frame rate in frames per second (`0.0` if absent).
    pub nominal_fps: f64,
}

/// Structured error returned by video probing, pre-checks, and isolated decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoDecodeError {
    /// Compressed input payload exceeded `max_input_bytes`.
    InputTooLarge {
        limit_bytes: usize,
        demand_bytes: usize,
    },
    /// Input container format is not MP4 or QuickTime MOV.
    UnsupportedFormat { reason: String },
    /// Container structure or headers are malformed or truncated.
    MalformedContainer { reason: String },
    /// Container reported zero, negative, or non-finite duration.
    ZeroDuration,
    /// Container has no decodable video track.
    NoVideoTrack,
    /// Pre-decode metadata check rejected a decompression bomb (`duration * fps * pixels`).
    DecompressionBomb {
        metric: String,
        limit: u64,
        demand: u64,
    },
    /// Sampled frame count exceeded `max_frames`.
    FrameLimitExceeded { limit: u32, demand: u64 },
    /// Decoded RGB byte footprint exceeded `max_decoded_bytes`.
    DecodedBytesExceeded { limit_bytes: u64, demand_bytes: u64 },
    /// Frame width or height exceeded `max_frame_extent_pixels`.
    FrameExtentExceeded {
        axis: String,
        limit_pixels: u32,
        demand_pixels: u32,
    },
    /// Frame pixel area exceeded `max_frame_pixels`.
    FramePixelsExceeded {
        limit_pixels: u64,
        demand_pixels: u64,
    },
    /// Caller supplied invalid `VideoDecodeLimits`.
    InvalidLimits { reason: String },
    /// AVFoundation failed while decoding video frames (e.g. corrupt NAL).
    DecodeFailed { reason: String },
    /// Out-of-process helper exceeded `timeout_ms` and was killed.
    TimedOut { timeout_ms: u64 },
    /// Out-of-process helper crashed or returned a corrupted IPC frame.
    HelperCrashed { detail: String },
    /// Host I/O error creating temporary file or communicating with helper.
    Io { reason: String },
    /// Native AVFoundation video decoding is unavailable on this platform.
    UnsupportedPlatform,
}

impl VideoDecodeError {
    /// True when the error indicates an oversized payload (HTTP 413).
    pub const fn is_payload_too_large(&self) -> bool {
        matches!(self, Self::InputTooLarge { .. })
    }

    /// True when the error indicates an unsupported media container (HTTP 415).
    pub const fn is_unsupported_media(&self) -> bool {
        matches!(self, Self::UnsupportedFormat { .. })
    }

    /// True when the error stems from invalid or over-budget client media (HTTP 400).
    pub const fn is_client_error(&self) -> bool {
        matches!(
            self,
            Self::MalformedContainer { .. }
                | Self::ZeroDuration
                | Self::NoVideoTrack
                | Self::DecompressionBomb { .. }
                | Self::FrameLimitExceeded { .. }
                | Self::DecodedBytesExceeded { .. }
                | Self::FrameExtentExceeded { .. }
                | Self::FramePixelsExceeded { .. }
                | Self::DecodeFailed { .. }
        )
    }
}

impl fmt::Display for VideoDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge {
                limit_bytes,
                demand_bytes,
            } => write!(
                f,
                "compressed video input limit {limit_bytes} bytes exceeded by demand {demand_bytes} bytes"
            ),
            Self::UnsupportedFormat { reason } => {
                write!(f, "unsupported video format: {reason}")
            }
            Self::MalformedContainer { reason } => {
                write!(f, "malformed video container: {reason}")
            }
            Self::ZeroDuration => write!(f, "video clip has zero or invalid duration"),
            Self::NoVideoTrack => write!(f, "video container has no video track"),
            Self::DecompressionBomb {
                metric,
                limit,
                demand,
            } => write!(
                f,
                "video decompression bomb rejected ({metric} limit {limit} exceeded by demand {demand})"
            ),
            Self::FrameLimitExceeded { limit, demand } => write!(
                f,
                "video frame limit {limit} exceeded by demand {demand}"
            ),
            Self::DecodedBytesExceeded {
                limit_bytes,
                demand_bytes,
            } => write!(
                f,
                "video decoded byte budget {limit_bytes} exceeded by demand {demand_bytes}"
            ),
            Self::FrameExtentExceeded {
                axis,
                limit_pixels,
                demand_pixels,
            } => write!(
                f,
                "video frame {axis} limit {limit_pixels} pixels exceeded by demand {demand_pixels}"
            ),
            Self::FramePixelsExceeded {
                limit_pixels,
                demand_pixels,
            } => write!(
                f,
                "video frame pixel limit {limit_pixels} exceeded by demand {demand_pixels}"
            ),
            Self::InvalidLimits { reason } => write!(f, "invalid video decode limits: {reason}"),
            Self::DecodeFailed { reason } => write!(f, "video decode failed: {reason}"),
            Self::TimedOut { timeout_ms } => {
                write!(f, "video decode helper timed out after {timeout_ms} ms")
            }
            Self::HelperCrashed { detail } => {
                write!(f, "video decode helper terminated abnormally: {detail}")
            }
            Self::Io { reason } => write!(f, "video decode I/O error: {reason}"),
            Self::UnsupportedPlatform => {
                write!(f, "AVFoundation video decoding is only supported on macOS")
            }
        }
    }
}

impl std::error::Error for VideoDecodeError {}

/// Pre-decode security gate checking container metadata against all resource
/// bounds and decompression-bomb ceilings (`duration * fps * pixels`) BEFORE
/// creating an `AVAssetReader` or allocating any pixel buffer.
pub fn validate_probe_against_limits(
    probe: &VideoProbeMetadata,
    limits: &VideoDecodeLimits,
) -> Result<(), VideoDecodeError> {
    limits.validate()?;

    if !probe.duration_secs.is_finite() || probe.duration_secs <= 0.0 {
        return Err(VideoDecodeError::ZeroDuration);
    }
    if probe.width == 0 || probe.height == 0 {
        return Err(VideoDecodeError::MalformedContainer {
            reason: "video track reports zero width or height".to_owned(),
        });
    }
    if probe.width > limits.max_frame_extent_pixels {
        return Err(VideoDecodeError::FrameExtentExceeded {
            axis: "width".to_owned(),
            limit_pixels: limits.max_frame_extent_pixels,
            demand_pixels: probe.width,
        });
    }
    if probe.height > limits.max_frame_extent_pixels {
        return Err(VideoDecodeError::FrameExtentExceeded {
            axis: "height".to_owned(),
            limit_pixels: limits.max_frame_extent_pixels,
            demand_pixels: probe.height,
        });
    }

    let frame_pixels = u64::from(probe.width)
        .checked_mul(u64::from(probe.height))
        .ok_or_else(|| VideoDecodeError::MalformedContainer {
            reason: "frame pixel product overflowed".to_owned(),
        })?;
    if frame_pixels > limits.max_frame_pixels {
        return Err(VideoDecodeError::FramePixelsExceeded {
            limit_pixels: limits.max_frame_pixels,
            demand_pixels: frame_pixels,
        });
    }

    // 1. Container decompression-bomb pre-check on `duration * fps * pixels`.
    // Uses the greater of nominal stream FPS and target sampling FPS so both
    // huge-duration bombs and extreme-FPS bombs are refused before decode.
    let nominal_fps = if probe.nominal_fps.is_finite() && probe.nominal_fps > 0.0 {
        probe.nominal_fps
    } else {
        limits.target_fps
    };
    let effective_fps = nominal_fps.max(limits.target_fps);
    let container_workload = probe.duration_secs * effective_fps * (frame_pixels as f64);
    if !container_workload.is_finite()
        || container_workload > (limits.max_container_workload_pixels as f64)
    {
        let demand = if container_workload.is_finite() && container_workload <= (u64::MAX as f64) {
            container_workload.ceil() as u64
        } else {
            u64::MAX
        };
        return Err(VideoDecodeError::DecompressionBomb {
            metric: "duration * fps * pixels".to_owned(),
            limit: limits.max_container_workload_pixels,
            demand,
        });
    }

    // 2. Estimated sampled frames at `target_fps`.
    let raw_sampled = probe.duration_secs * limits.target_fps + FRAME_MOMENT_TOLERANCE;
    if !raw_sampled.is_finite() || raw_sampled >= (u64::MAX as f64) {
        return Err(VideoDecodeError::FrameLimitExceeded {
            limit: limits.max_frames,
            demand: u64::MAX,
        });
    }
    let est_sampled_frames = (raw_sampled.floor() as u64).saturating_add(1);
    if est_sampled_frames > u64::from(limits.max_frames) {
        return Err(VideoDecodeError::FrameLimitExceeded {
            limit: limits.max_frames,
            demand: est_sampled_frames,
        });
    }

    // 3. Estimated decoded RGB24 footprint for the sampled frames.
    let frame_rgb_bytes = frame_pixels.checked_mul(RGB_BYTES_PER_PIXEL).ok_or(
        VideoDecodeError::DecodedBytesExceeded {
            limit_bytes: limits.max_decoded_bytes,
            demand_bytes: u64::MAX,
        },
    )?;
    let est_decoded_bytes = est_sampled_frames.saturating_mul(frame_rgb_bytes);
    if est_decoded_bytes > limits.max_decoded_bytes {
        return Err(VideoDecodeError::DecodedBytesExceeded {
            limit_bytes: limits.max_decoded_bytes,
            demand_bytes: est_decoded_bytes,
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_probe() -> VideoProbeMetadata {
        VideoProbeMetadata {
            width: 1280,
            height: 720,
            rotation_degrees: 0,
            duration_secs: 10.0,
            nominal_fps: 30.0,
        }
    }

    #[test]
    fn valid_clip_passes_pre_check() {
        assert!(
            validate_probe_against_limits(&valid_probe(), &VideoDecodeLimits::default()).is_ok()
        );
    }

    #[test]
    fn zero_or_negative_duration_is_refused() {
        let mut probe = valid_probe();
        probe.duration_secs = 0.0;
        assert_eq!(
            validate_probe_against_limits(&probe, &VideoDecodeLimits::default()),
            Err(VideoDecodeError::ZeroDuration)
        );
        probe.duration_secs = -1.0;
        assert_eq!(
            validate_probe_against_limits(&probe, &VideoDecodeLimits::default()),
            Err(VideoDecodeError::ZeroDuration)
        );
    }

    #[test]
    fn decompression_bomb_duration_times_fps_times_pixels_is_refused_before_decode() {
        let bomb = VideoProbeMetadata {
            width: 3840,
            height: 2160,
            rotation_degrees: 0,
            duration_secs: 100_000.0,
            nominal_fps: 60.0,
        };
        let err = validate_probe_against_limits(&bomb, &VideoDecodeLimits::default())
            .expect_err("huge duration bomb must be rejected");
        assert!(matches!(err, VideoDecodeError::DecompressionBomb { .. }));
        assert!(err.is_client_error());
    }

    #[test]
    fn extreme_nominal_fps_bomb_is_refused_even_for_short_duration() {
        let bomb = VideoProbeMetadata {
            width: 1920,
            height: 1080,
            rotation_degrees: 0,
            duration_secs: 5.0,
            nominal_fps: 50_000.0,
        };
        let err = validate_probe_against_limits(&bomb, &VideoDecodeLimits::default())
            .expect_err("extreme nominal fps bomb must be rejected");
        assert!(matches!(err, VideoDecodeError::DecompressionBomb { .. }));
    }

    #[test]
    fn estimated_sampled_frames_above_max_frames_is_refused() {
        let long_clip = VideoProbeMetadata {
            width: 64,
            height: 64,
            rotation_degrees: 0,
            duration_secs: 400.0,
            nominal_fps: 2.0,
        };
        let err = validate_probe_against_limits(&long_clip, &VideoDecodeLimits::default())
            .expect_err("400s at 2fps exceeds 600 frames");
        assert_eq!(
            err,
            VideoDecodeError::FrameLimitExceeded {
                limit: 600,
                demand: 801,
            }
        );
    }

    #[test]
    fn estimated_decoded_bytes_above_budget_is_refused_before_decode() {
        let big_frames = VideoProbeMetadata {
            width: 4096,
            height: 4096,
            rotation_degrees: 0,
            duration_secs: 10.0,
            nominal_fps: 2.0,
        };
        // 21 sampled frames * 4096 * 4096 * 3 = 1_056_964_608 > 512 MiB
        let err = validate_probe_against_limits(&big_frames, &VideoDecodeLimits::default())
            .expect_err("exceeds 512 MiB decoded byte cap");
        assert!(matches!(err, VideoDecodeError::DecodedBytesExceeded { .. }));
    }
}
