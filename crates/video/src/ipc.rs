//! Compact, versioned binary IPC protocol between the parent process and the
//! isolated `genie __decode-video` helper subprocess over `stdin`/`stdout`.
//!
//! Zero external serialization crates are used; every read is strictly bounded
//! before allocating so a compromised or malfunctioning helper cannot OOM the
//! parent process.

use std::io::{Read, Write};

use crate::limits::{VideoDecodeError, VideoDecodeLimits};
use crate::{DecodedVideo, DecodedVideoFrame};

const IPC_MAGIC: &[u8; 4] = b"GVID";
const IPC_VERSION: u32 = 1;
const MAX_ERROR_TEXT_BYTES: usize = 8 * 1024;
/// Fixed per-frame wire overhead (`f64` timestamp + `u32` byte length) plus header margin.
const RESPONSE_HEADER_OVERHEAD_BYTES: u64 = 64 * 1024;

// Error discriminants for lossless round-tripping across process boundaries.
const STATUS_OK: u8 = 0;
const STATUS_INPUT_TOO_LARGE: u8 = 1;
const STATUS_UNSUPPORTED_FORMAT: u8 = 2;
const STATUS_MALFORMED_CONTAINER: u8 = 3;
const STATUS_ZERO_DURATION: u8 = 4;
const STATUS_NO_VIDEO_TRACK: u8 = 5;
const STATUS_DECOMPRESSION_BOMB: u8 = 6;
const STATUS_FRAME_LIMIT_EXCEEDED: u8 = 7;
const STATUS_DECODED_BYTES_EXCEEDED: u8 = 8;
const STATUS_FRAME_EXTENT_EXCEEDED: u8 = 9;
const STATUS_FRAME_PIXELS_EXCEEDED: u8 = 10;
const STATUS_INVALID_LIMITS: u8 = 11;
const STATUS_DECODE_FAILED: u8 = 12;
const STATUS_TIMED_OUT: u8 = 13;
const STATUS_HELPER_CRASHED: u8 = 14;
const STATUS_IO: u8 = 15;
const STATUS_UNSUPPORTED_PLATFORM: u8 = 16;

fn write_u8(w: &mut impl Write, v: u8) -> Result<(), VideoDecodeError> {
    w.write_all(&[v]).map_err(io_err)
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), VideoDecodeError> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), VideoDecodeError> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}

fn write_f64(w: &mut impl Write, v: f64) -> Result<(), VideoDecodeError> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}

fn read_u8(r: &mut impl Read) -> Result<u8, VideoDecodeError> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf).map_err(ipc_eof_err)?;
    Ok(buf[0])
}

fn read_u32(r: &mut impl Read) -> Result<u32, VideoDecodeError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(ipc_eof_err)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64, VideoDecodeError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(ipc_eof_err)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f64(r: &mut impl Read) -> Result<f64, VideoDecodeError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(ipc_eof_err)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_string_bounded(r: &mut impl Read) -> Result<String, VideoDecodeError> {
    let len = read_u32(r)? as usize;
    if len > MAX_ERROR_TEXT_BYTES {
        return Err(VideoDecodeError::HelperCrashed {
            detail: format!("IPC error text length {len} exceeds bound {MAX_ERROR_TEXT_BYTES}"),
        });
    }
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes).map_err(ipc_eof_err)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn write_string(w: &mut impl Write, text: &str) -> Result<(), VideoDecodeError> {
    let bytes = text.as_bytes();
    let clamped = &bytes[..bytes.len().min(MAX_ERROR_TEXT_BYTES)];
    write_u32(w, clamped.len() as u32)?;
    w.write_all(clamped).map_err(io_err)
}

fn io_err(err: std::io::Error) -> VideoDecodeError {
    VideoDecodeError::Io {
        reason: err.to_string(),
    }
}

fn ipc_eof_err(err: std::io::Error) -> VideoDecodeError {
    VideoDecodeError::HelperCrashed {
        detail: format!("truncated IPC stream: {err}"),
    }
}

/// Computes the maximum bytes a parent will read from a helper's `stdout`.
pub(crate) fn max_response_wire_bytes(limits: &VideoDecodeLimits) -> u64 {
    let per_frame_meta = u64::from(limits.max_frames).saturating_mul(12);
    limits
        .max_decoded_bytes
        .saturating_add(per_frame_meta)
        .saturating_add(RESPONSE_HEADER_OVERHEAD_BYTES)
}

/// Writes a decode request (`limits` + compressed container bytes) to `w`,
/// preserving the raw `std::io::Error` so callers can inspect `ErrorKind`.
pub(crate) fn write_request_io(
    w: &mut impl Write,
    limits: &VideoDecodeLimits,
    payload: &[u8],
) -> std::io::Result<()> {
    w.write_all(IPC_MAGIC)?;
    w.write_all(&IPC_VERSION.to_le_bytes())?;
    w.write_all(&(limits.max_input_bytes as u64).to_le_bytes())?;
    w.write_all(&limits.target_fps.to_le_bytes())?;
    w.write_all(&limits.max_frames.to_le_bytes())?;
    w.write_all(&limits.max_decoded_bytes.to_le_bytes())?;
    w.write_all(&limits.max_frame_extent_pixels.to_le_bytes())?;
    w.write_all(&limits.max_frame_pixels.to_le_bytes())?;
    w.write_all(&limits.max_container_workload_pixels.to_le_bytes())?;
    w.write_all(&limits.timeout_ms.to_le_bytes())?;
    w.write_all(&(payload.len() as u64).to_le_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

/// Reads a bounded decode request inside the helper process.
pub(crate) fn read_request(
    r: &mut impl Read,
) -> Result<(VideoDecodeLimits, Vec<u8>), VideoDecodeError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(ipc_eof_err)?;
    if &magic != IPC_MAGIC {
        return Err(VideoDecodeError::MalformedContainer {
            reason: "invalid helper IPC magic".to_owned(),
        });
    }
    let version = read_u32(r)?;
    if version != IPC_VERSION {
        return Err(VideoDecodeError::MalformedContainer {
            reason: format!("unsupported helper IPC version {version}"),
        });
    }

    let max_input_bytes_u64 = read_u64(r)?;
    let max_input_bytes =
        usize::try_from(max_input_bytes_u64).map_err(|_| VideoDecodeError::InvalidLimits {
            reason: format!("max_input_bytes {max_input_bytes_u64} exceeds usize range"),
        })?;
    let target_fps = read_f64(r)?;
    let max_frames = read_u32(r)?;
    let max_decoded_bytes = read_u64(r)?;
    let max_frame_extent_pixels = read_u32(r)?;
    let max_frame_pixels = read_u64(r)?;
    let max_container_workload_pixels = read_u64(r)?;
    let timeout_ms = read_u64(r)?;

    let limits = VideoDecodeLimits {
        max_input_bytes,
        target_fps,
        max_frames,
        max_decoded_bytes,
        max_frame_extent_pixels,
        max_frame_pixels,
        max_container_workload_pixels,
        timeout_ms,
    };
    limits.validate()?;

    let payload_len = read_u64(r)?;
    // `limits.validate()` enforces `max_input_bytes <= DEFAULT_MAX_INPUT_BYTES`.
    if payload_len > limits.max_input_bytes as u64 {
        return Err(VideoDecodeError::InputTooLarge {
            limit_bytes: limits.max_input_bytes,
            demand_bytes: usize::try_from(payload_len).unwrap_or(usize::MAX),
        });
    }
    let mut payload = vec![0u8; payload_len as usize];
    r.read_exact(&mut payload).map_err(ipc_eof_err)?;
    Ok((limits, payload))
}

/// Writes a decode result (`Ok(DecodedVideo)` or `Err(VideoDecodeError)`) to `w`.
pub(crate) fn write_response(
    w: &mut impl Write,
    result: &Result<DecodedVideo, VideoDecodeError>,
) -> Result<(), VideoDecodeError> {
    w.write_all(IPC_MAGIC).map_err(io_err)?;
    write_u32(w, IPC_VERSION)?;
    match result {
        Ok(video) => {
            write_u8(w, STATUS_OK)?;
            write_u32(w, video.width)?;
            write_u32(w, video.height)?;
            write_f64(w, video.duration_secs)?;
            let frame_count =
                u32::try_from(video.frames.len()).map_err(|_| VideoDecodeError::HelperCrashed {
                    detail: "frame count exceeds u32".to_owned(),
                })?;
            write_u32(w, frame_count)?;
            for frame in &video.frames {
                write_f64(w, frame.timestamp_secs)?;
                let rgb_len = u32::try_from(frame.rgb_bytes.len()).map_err(|_| {
                    VideoDecodeError::HelperCrashed {
                        detail: "frame rgb byte length exceeds u32".to_owned(),
                    }
                })?;
                write_u32(w, rgb_len)?;
                w.write_all(&frame.rgb_bytes).map_err(io_err)?;
            }
        }
        Err(err) => {
            let (status, limit, demand, text): (u8, u64, u64, &str) = match err {
                VideoDecodeError::InputTooLarge {
                    limit_bytes,
                    demand_bytes,
                } => (
                    STATUS_INPUT_TOO_LARGE,
                    *limit_bytes as u64,
                    *demand_bytes as u64,
                    "",
                ),
                VideoDecodeError::UnsupportedFormat { reason } => {
                    (STATUS_UNSUPPORTED_FORMAT, 0, 0, reason.as_str())
                }
                VideoDecodeError::MalformedContainer { reason } => {
                    (STATUS_MALFORMED_CONTAINER, 0, 0, reason.as_str())
                }
                VideoDecodeError::ZeroDuration => (STATUS_ZERO_DURATION, 0, 0, ""),
                VideoDecodeError::NoVideoTrack => (STATUS_NO_VIDEO_TRACK, 0, 0, ""),
                VideoDecodeError::DecompressionBomb {
                    metric,
                    limit,
                    demand,
                } => (STATUS_DECOMPRESSION_BOMB, *limit, *demand, metric.as_str()),
                VideoDecodeError::FrameLimitExceeded { limit, demand } => {
                    (STATUS_FRAME_LIMIT_EXCEEDED, u64::from(*limit), *demand, "")
                }
                VideoDecodeError::DecodedBytesExceeded {
                    limit_bytes,
                    demand_bytes,
                } => (
                    STATUS_DECODED_BYTES_EXCEEDED,
                    *limit_bytes,
                    *demand_bytes,
                    "",
                ),
                VideoDecodeError::FrameExtentExceeded {
                    axis,
                    limit_pixels,
                    demand_pixels,
                } => (
                    STATUS_FRAME_EXTENT_EXCEEDED,
                    u64::from(*limit_pixels),
                    u64::from(*demand_pixels),
                    axis.as_str(),
                ),
                VideoDecodeError::FramePixelsExceeded {
                    limit_pixels,
                    demand_pixels,
                } => (
                    STATUS_FRAME_PIXELS_EXCEEDED,
                    *limit_pixels,
                    *demand_pixels,
                    "",
                ),
                VideoDecodeError::InvalidLimits { reason } => {
                    (STATUS_INVALID_LIMITS, 0, 0, reason.as_str())
                }
                VideoDecodeError::DecodeFailed { reason } => {
                    (STATUS_DECODE_FAILED, 0, 0, reason.as_str())
                }
                VideoDecodeError::TimedOut { timeout_ms } => (STATUS_TIMED_OUT, *timeout_ms, 0, ""),
                VideoDecodeError::HelperCrashed { detail } => {
                    (STATUS_HELPER_CRASHED, 0, 0, detail.as_str())
                }
                VideoDecodeError::Io { reason } => (STATUS_IO, 0, 0, reason.as_str()),
                VideoDecodeError::UnsupportedPlatform => (STATUS_UNSUPPORTED_PLATFORM, 0, 0, ""),
            };
            write_u8(w, status)?;
            write_u64(w, limit)?;
            write_u64(w, demand)?;
            write_string(w, text)?;
        }
    }
    w.flush().map_err(io_err)
}

/// Reads a bounded decode response in the parent process.
pub(crate) fn read_response(
    r: &mut impl Read,
    limits: &VideoDecodeLimits,
) -> Result<DecodedVideo, VideoDecodeError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(ipc_eof_err)?;
    if &magic != IPC_MAGIC {
        return Err(VideoDecodeError::HelperCrashed {
            detail: "invalid helper response magic".to_owned(),
        });
    }
    let version = read_u32(r)?;
    if version != IPC_VERSION {
        return Err(VideoDecodeError::HelperCrashed {
            detail: format!("unsupported helper response version {version}"),
        });
    }

    let status = read_u8(r)?;
    if status == STATUS_OK {
        let width = read_u32(r)?;
        let height = read_u32(r)?;
        let duration_secs = read_f64(r)?;
        let frame_count = read_u32(r)?;
        if frame_count > limits.max_frames {
            return Err(VideoDecodeError::FrameLimitExceeded {
                limit: limits.max_frames,
                demand: u64::from(frame_count),
            });
        }
        if width == 0 || height == 0 {
            return Err(VideoDecodeError::HelperCrashed {
                detail: format!("helper returned zero frame dimensions {width}x{height}"),
            });
        }
        if width > limits.max_frame_extent_pixels {
            return Err(VideoDecodeError::FrameExtentExceeded {
                axis: "width".to_owned(),
                limit_pixels: limits.max_frame_extent_pixels,
                demand_pixels: width,
            });
        }
        if height > limits.max_frame_extent_pixels {
            return Err(VideoDecodeError::FrameExtentExceeded {
                axis: "height".to_owned(),
                limit_pixels: limits.max_frame_extent_pixels,
                demand_pixels: height,
            });
        }
        let frame_pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| VideoDecodeError::HelperCrashed {
                detail: "helper returned overflowing frame dimensions".to_owned(),
            })?;
        if frame_pixels > limits.max_frame_pixels {
            return Err(VideoDecodeError::FramePixelsExceeded {
                limit_pixels: limits.max_frame_pixels,
                demand_pixels: frame_pixels,
            });
        }
        let expected_rgb_len =
            frame_pixels
                .checked_mul(3)
                .ok_or_else(|| VideoDecodeError::HelperCrashed {
                    detail: "helper returned overflowing frame dimensions".to_owned(),
                })?;

        let mut total_bytes: u64 = 0;
        let mut frames = Vec::with_capacity(frame_count as usize);
        for _ in 0..frame_count {
            let timestamp_secs = read_f64(r)?;
            let rgb_len = read_u32(r)?;
            if u64::from(rgb_len) != expected_rgb_len {
                return Err(VideoDecodeError::HelperCrashed {
                    detail: format!(
                        "helper frame rgb length {rgb_len} disagrees with {width}x{height}x3 ({expected_rgb_len})"
                    ),
                });
            }
            total_bytes = total_bytes.saturating_add(u64::from(rgb_len));
            if total_bytes > limits.max_decoded_bytes {
                return Err(VideoDecodeError::DecodedBytesExceeded {
                    limit_bytes: limits.max_decoded_bytes,
                    demand_bytes: total_bytes,
                });
            }
            let mut rgb_bytes = vec![0u8; rgb_len as usize];
            r.read_exact(&mut rgb_bytes).map_err(ipc_eof_err)?;
            frames.push(DecodedVideoFrame {
                timestamp_secs,
                rgb_bytes,
            });
        }
        return Ok(DecodedVideo {
            width,
            height,
            duration_secs,
            frames,
        });
    }

    let limit = read_u64(r)?;
    let demand = read_u64(r)?;
    let text = read_string_bounded(r)?;
    Err(match status {
        STATUS_INPUT_TOO_LARGE => VideoDecodeError::InputTooLarge {
            limit_bytes: usize::try_from(limit).unwrap_or(usize::MAX),
            demand_bytes: usize::try_from(demand).unwrap_or(usize::MAX),
        },
        STATUS_UNSUPPORTED_FORMAT => VideoDecodeError::UnsupportedFormat { reason: text },
        STATUS_MALFORMED_CONTAINER => VideoDecodeError::MalformedContainer { reason: text },
        STATUS_ZERO_DURATION => VideoDecodeError::ZeroDuration,
        STATUS_NO_VIDEO_TRACK => VideoDecodeError::NoVideoTrack,
        STATUS_DECOMPRESSION_BOMB => VideoDecodeError::DecompressionBomb {
            metric: text,
            limit,
            demand,
        },
        STATUS_FRAME_LIMIT_EXCEEDED => VideoDecodeError::FrameLimitExceeded {
            limit: u32::try_from(limit).unwrap_or(u32::MAX),
            demand,
        },
        STATUS_DECODED_BYTES_EXCEEDED => VideoDecodeError::DecodedBytesExceeded {
            limit_bytes: limit,
            demand_bytes: demand,
        },
        STATUS_FRAME_EXTENT_EXCEEDED => VideoDecodeError::FrameExtentExceeded {
            axis: text,
            limit_pixels: u32::try_from(limit).unwrap_or(u32::MAX),
            demand_pixels: u32::try_from(demand).unwrap_or(u32::MAX),
        },
        STATUS_FRAME_PIXELS_EXCEEDED => VideoDecodeError::FramePixelsExceeded {
            limit_pixels: limit,
            demand_pixels: demand,
        },
        STATUS_INVALID_LIMITS => VideoDecodeError::InvalidLimits { reason: text },
        STATUS_DECODE_FAILED => VideoDecodeError::DecodeFailed { reason: text },
        STATUS_TIMED_OUT => VideoDecodeError::TimedOut { timeout_ms: limit },
        STATUS_HELPER_CRASHED => VideoDecodeError::HelperCrashed { detail: text },
        STATUS_IO => VideoDecodeError::Io { reason: text },
        STATUS_UNSUPPORTED_PLATFORM => VideoDecodeError::UnsupportedPlatform,
        other => VideoDecodeError::HelperCrashed {
            detail: format!("unknown helper IPC status code {other}: {text}"),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn read_response_revalidates_helper_frame_extent_and_pixels() {
        let mut wire = Vec::new();
        let fake = DecodedVideo {
            width: 8_000_000,
            height: 1,
            duration_secs: 1.0,
            frames: Vec::new(),
        };
        write_response(&mut wire, &Ok(fake)).expect("encode fake response");
        let limits = VideoDecodeLimits::default();
        let err = read_response(&mut Cursor::new(wire), &limits)
            .expect_err("parent must reject helper extent above limits");
        assert!(matches!(
            err,
            VideoDecodeError::FrameExtentExceeded { axis, .. } if axis == "width"
        ));

        let mut wire2 = Vec::new();
        let fake2 = DecodedVideo {
            width: 1000,
            height: 1000,
            duration_secs: 1.0,
            frames: Vec::new(),
        };
        write_response(&mut wire2, &Ok(fake2)).expect("encode fake response");
        let tight = VideoDecodeLimits {
            max_frame_pixels: 500_000,
            ..Default::default()
        };
        let err2 = read_response(&mut Cursor::new(wire2), &tight)
            .expect_err("parent must reject helper pixel area above limits");
        assert!(matches!(err2, VideoDecodeError::FramePixelsExceeded { .. }));
    }

    #[test]
    fn limits_validate_rejects_max_input_above_default_cap() {
        let bad = VideoDecodeLimits::default()
            .with_max_input_bytes(crate::limits::DEFAULT_MAX_INPUT_BYTES + 1);
        assert!(matches!(
            bad.validate(),
            Err(VideoDecodeError::InvalidLimits { .. })
        ));
    }
}
