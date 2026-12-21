//! Isolated macOS `AVFoundation` (`AVAssetReader`) MP4/QuickTime video decoder.
//!
//! `crates/vision` stays `#![forbid(unsafe_code)]`; this crate isolates all
//! Objective-C `AVAssetReader` FFI behind `src/ffi.rs` (`#![deny(unsafe_code)]`
//! at the crate root) and executes decoding out-of-process via
//! [`decode_video_isolated`] (`std::env::current_exe()` + `__decode-video`)
//! with strict input size caps, container metadata decompression-bomb
//! pre-checks, sampling-at-decode, per-request decoded byte budgets, and
//! wall-clock timeout termination.

#![deny(unsafe_code)]

pub mod container;
mod ffi;
mod ipc;
pub mod limits;
pub mod runner;

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub use container::{sniff_container_format, VideoContainerFormat};
pub use limits::{
    validate_probe_against_limits, VideoDecodeError, VideoDecodeLimits, VideoProbeMetadata,
    DEFAULT_MAX_CONTAINER_WORKLOAD_PIXELS, DEFAULT_MAX_DECODED_BYTES, DEFAULT_MAX_FRAMES,
    DEFAULT_MAX_FRAME_EXTENT_PIXELS, DEFAULT_MAX_FRAME_PIXELS, DEFAULT_MAX_INPUT_BYTES,
    DEFAULT_TARGET_FPS, DEFAULT_TIMEOUT_MS, RGB_BYTES_PER_PIXEL,
};
pub use runner::{
    decode_video_isolated, decode_video_with_command, run_helper_stdio, HELPER_SUBCOMMAND,
};

/// One sampled RGB24 video frame and its presentation timestamp in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedVideoFrame {
    /// Presentation timestamp in seconds.
    pub timestamp_secs: f64,
    /// Tightly packed interleaved 8-bit RGB bytes (`width * height * 3`).
    pub rgb_bytes: Vec<u8>,
}

/// Decoded, sampled RGB24 frames from an MP4 or QuickTime clip.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedVideo {
    /// Display-oriented frame width in pixels.
    pub width: u32,
    /// Display-oriented frame height in pixels.
    pub height: u32,
    /// Container duration in seconds.
    pub duration_secs: f64,
    /// Sampled frames in presentation order.
    pub frames: Vec<DecodedVideoFrame>,
}

impl DecodedVideo {
    /// Presentation timestamps of all sampled frames in seconds.
    pub fn timestamps(&self) -> Vec<f64> {
        self.frames.iter().map(|f| f.timestamp_secs).collect()
    }

    /// Total decoded RGB24 bytes held across all sampled frames.
    pub fn total_rgb_bytes(&self) -> usize {
        self.frames.iter().map(|f| f.rgb_bytes.len()).sum()
    }
}

/// RAII private temporary file removed unconditionally on drop.
struct TempVideoFile {
    path: PathBuf,
}

impl TempVideoFile {
    fn write_private(bytes: &[u8], extension: &str) -> Result<Self, VideoDecodeError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let base_dir = std::env::temp_dir();

        for _ in 0..16 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base_dir.join(format!("genie-video-{pid}-{seq}.{extension}"));
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(mut file) => {
                    let guard = Self { path };
                    file.write_all(bytes).map_err(|err| VideoDecodeError::Io {
                        reason: format!("failed writing temporary video file: {err}"),
                    })?;
                    file.flush().map_err(|err| VideoDecodeError::Io {
                        reason: format!("failed flushing temporary video file: {err}"),
                    })?;
                    return Ok(guard);
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(VideoDecodeError::Io {
                        reason: format!("failed creating temporary video file: {err}"),
                    });
                }
            }
        }

        Err(VideoDecodeError::Io {
            reason: "exhausted unique temporary file names for video decode".to_owned(),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempVideoFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Probes container metadata in-process and validates it against `limits`.
///
/// Enforces `max_input_bytes`, container magic sniffing, AVFoundation track
/// metadata inspection, and the decompression-bomb pre-check without starting
/// `AVAssetReader`.
pub fn probe_video_in_process(
    bytes: &[u8],
    limits: &VideoDecodeLimits,
) -> Result<VideoProbeMetadata, VideoDecodeError> {
    limits.validate()?;
    if bytes.len() > limits.max_input_bytes {
        return Err(VideoDecodeError::InputTooLarge {
            limit_bytes: limits.max_input_bytes,
            demand_bytes: bytes.len(),
        });
    }
    let format = sniff_container_format(bytes)?;
    let temp = TempVideoFile::write_private(bytes, format.extension())?;
    let probe = ffi::probe_file(temp.path())?;
    validate_probe_against_limits(&probe, limits)?;
    Ok(probe)
}

/// Decodes an MP4 or QuickTime clip in-process using macOS `AVAssetReader`.
///
/// Intended to be invoked inside the isolated `genie __decode-video` helper
/// subprocess (via [`run_helper_stdio`]). Callers in the main inference server
/// process should call [`decode_video_isolated`] instead.
pub fn decode_video_in_process(
    bytes: &[u8],
    limits: &VideoDecodeLimits,
) -> Result<DecodedVideo, VideoDecodeError> {
    limits.validate()?;
    if bytes.len() > limits.max_input_bytes {
        return Err(VideoDecodeError::InputTooLarge {
            limit_bytes: limits.max_input_bytes,
            demand_bytes: bytes.len(),
        });
    }
    let format = sniff_container_format(bytes)?;
    let temp = TempVideoFile::write_private(bytes, format.extension())?;

    // Step 1: Probe container metadata and reject decompression bombs BEFORE
    // creating an AVAssetReader or allocating any pixel buffer.
    let probe = ffi::probe_file(temp.path())?;
    validate_probe_against_limits(&probe, limits)?;

    // Step 2: Decode with sampling-at-decode (`limits.target_fps`) and live
    // per-frame / cumulative decoded-byte budget enforcement.
    let (width, height, frames) = ffi::decode_file(temp.path(), &probe, limits)?;
    Ok(DecodedVideo {
        width,
        height,
        duration_secs: probe.duration_secs,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a real H.264 MP4 or QuickTime MOV clip in memory via the
    /// test-only AVAssetWriter helper (zero external ffmpeg binary), serialized
    /// across threads to avoid concurrent VideoToolbox/WindowServer contention.
    #[cfg(target_os = "macos")]
    fn make_valid_clip(
        is_mov: bool,
        width: u32,
        height: u32,
        frame_count: u32,
        fps: f64,
    ) -> Vec<u8> {
        static WRITER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
        let _guard = WRITER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ext = if is_mov { "mov" } else { "mp4" };
        let path = std::env::temp_dir().join(format!(
            "genie-video-fixture-{}-{}.{ext}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        ffi::write_test_clip(&path, is_mov, width, height, frame_count, fps)
            .expect("AVAssetWriter fixture generation must succeed");
        let bytes = fs::read(&path).expect("read generated fixture");
        let _ = fs::remove_file(&path);
        bytes
    }

    /// Cached 2.0-second 64x64 H.264 MP4 fixture (20 frames @ 10 fps) reused
    /// across all MP4 tests so `AVAssetWriter` runs once per test process.
    #[cfg(target_os = "macos")]
    fn cached_mp4_clip() -> &'static [u8] {
        static MP4: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        MP4.get_or_init(|| make_valid_clip(false, 64, 64, 20, 10.0))
    }

    /// Cached QuickTime MOV fixture reused so `AVAssetWriter` runs once per test process.
    #[cfg(target_os = "macos")]
    fn cached_mov_clip() -> &'static [u8] {
        static MOV: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        MOV.get_or_init(|| make_valid_clip(true, 64, 64, 8, 4.0))
    }

    /// Finds the first ISO-BMFF box with fourcc `target` inside `data` and
    /// returns `(box_start, payload_start, box_end)`.
    fn find_box(data: &[u8], target: &[u8; 4]) -> Option<(usize, usize, usize)> {
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let size32 =
                u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
            let kind = &data[pos + 4..pos + 8];
            let (header_len, box_len) = if size32 == 1 {
                if pos + 16 > data.len() {
                    return None;
                }
                let size64 = u64::from_be_bytes([
                    data[pos + 8],
                    data[pos + 9],
                    data[pos + 10],
                    data[pos + 11],
                    data[pos + 12],
                    data[pos + 13],
                    data[pos + 14],
                    data[pos + 15],
                ]) as usize;
                (16usize, size64)
            } else if size32 == 0 {
                (8usize, data.len() - pos)
            } else {
                (8usize, size32 as usize)
            };
            if box_len < header_len || pos + box_len > data.len() {
                return None;
            }
            if kind == target {
                return Some((pos, pos + header_len, pos + box_len));
            }
            pos += box_len;
        }
        None
    }

    /// Recursively patches `mvhd`, `tkhd`, `mdhd`, `elst`, and `stts` durations
    /// inside an ISO-BMFF container (handling 64-bit extended box sizes such as
    /// `AVAssetWriter`'s `mdat`) to fabricate zero-duration or huge-duration
    /// decompression-bomb fixtures directly from a valid H.264 MP4.
    fn patch_box_durations(buf: &mut [u8], new_duration: u32) {
        let mut pos = 0usize;
        while pos + 8 <= buf.len() {
            let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            let kind: [u8; 4] = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
            let (header_len, box_len) = if size32 == 1 {
                if pos + 16 > buf.len() {
                    break;
                }
                let size64 = u64::from_be_bytes([
                    buf[pos + 8],
                    buf[pos + 9],
                    buf[pos + 10],
                    buf[pos + 11],
                    buf[pos + 12],
                    buf[pos + 13],
                    buf[pos + 14],
                    buf[pos + 15],
                ]) as usize;
                (16usize, size64)
            } else if size32 == 0 {
                (8usize, buf.len() - pos)
            } else {
                (8usize, size32 as usize)
            };
            if box_len < header_len || pos + box_len > buf.len() {
                break;
            }
            let payload = &mut buf[pos + header_len..pos + box_len];
            match &kind {
                b"moov" | b"trak" | b"mdia" | b"edts" | b"minf" | b"stbl" => {
                    patch_box_durations(payload, new_duration);
                }
                b"mvhd" | b"mdhd" => {
                    if !payload.is_empty() {
                        let version = payload[0];
                        if version == 0 && payload.len() >= 20 {
                            // FullBox(4) + creation(4) + mod(4) + timescale(4) + duration(4)
                            payload[16..20].copy_from_slice(&new_duration.to_be_bytes());
                        } else if version == 1 && payload.len() >= 32 {
                            // FullBox(4) + creation(8) + mod(8) + timescale(4) + duration(8)
                            payload[24..32].copy_from_slice(&u64::from(new_duration).to_be_bytes());
                        }
                    }
                }
                b"tkhd" => {
                    if !payload.is_empty() {
                        let version = payload[0];
                        if version == 0 && payload.len() >= 24 {
                            // FullBox(4) + creation(4) + mod(4) + track_id(4) + reserved(4) + duration(4)
                            payload[20..24].copy_from_slice(&new_duration.to_be_bytes());
                        } else if version == 1 && payload.len() >= 36 {
                            payload[28..36].copy_from_slice(&u64::from(new_duration).to_be_bytes());
                        }
                    }
                }
                b"elst" => {
                    if payload.len() >= 8 {
                        let version = payload[0];
                        let entries =
                            u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]])
                                as usize;
                        if version == 0 && payload.len() >= 8 + entries * 12 {
                            for i in 0..entries {
                                let off = 8 + i * 12;
                                payload[off..off + 4].copy_from_slice(&new_duration.to_be_bytes());
                            }
                        } else if version == 1 && payload.len() >= 8 + entries * 20 {
                            for i in 0..entries {
                                let off = 8 + i * 20;
                                payload[off..off + 8]
                                    .copy_from_slice(&u64::from(new_duration).to_be_bytes());
                            }
                        }
                    }
                }
                b"stts" if payload.len() >= 8 => {
                    let entries =
                        u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]])
                            as usize;
                    if payload.len() >= 8 + entries * 8 {
                        for i in 0..entries {
                            let off = 8 + i * 8;
                            // Each stts entry is (sample_count: u32, sample_delta: u32).
                            payload[off + 4..off + 8].copy_from_slice(&new_duration.to_be_bytes());
                        }
                    }
                }
                _ => {}
            }
            pos += box_len;
        }
    }

    #[test]
    fn enforces_64_mib_input_cap_before_decode() {
        let oversized = vec![0u8; DEFAULT_MAX_INPUT_BYTES + 1];
        let err = decode_video_in_process(&oversized, &VideoDecodeLimits::default())
            .expect_err("64 MiB + 1 must be refused");
        assert_eq!(
            err,
            VideoDecodeError::InputTooLarge {
                limit_bytes: DEFAULT_MAX_INPUT_BYTES,
                demand_bytes: DEFAULT_MAX_INPUT_BYTES + 1,
            }
        );
        assert!(err.is_payload_too_large());

        // Custom exact boundary check.
        let tight = VideoDecodeLimits::default().with_max_input_bytes(16);
        let at_limit = vec![0u8; 16];
        let past_limit = vec![0u8; 17];
        assert!(!matches!(
            decode_video_in_process(&at_limit, &tight),
            Err(VideoDecodeError::InputTooLarge { .. })
        ));
        assert_eq!(
            decode_video_in_process(&past_limit, &tight),
            Err(VideoDecodeError::InputTooLarge {
                limit_bytes: 16,
                demand_bytes: 17,
            })
        );
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn decodes_valid_h264_mp4_and_quicktime_mov_with_2fps_sampling() {
        // 2.0-second 10 fps clip (20 source frames) sampled at 2.0 fps => ~4 frames.
        let mp4 = cached_mp4_clip();
        let decoded = decode_video_in_process(mp4, &VideoDecodeLimits::default())
            .expect("valid H.264 MP4 must decode");
        assert_eq!((decoded.width, decoded.height), (64, 64));
        assert!(
            decoded.duration_secs >= 1.5 && decoded.duration_secs <= 2.5,
            "unexpected duration {}",
            decoded.duration_secs
        );
        assert!(
            (4..=5).contains(&decoded.frames.len()),
            "2s @ 10fps sampled at 2.0fps should yield 4..=5 frames, got {}",
            decoded.frames.len()
        );
        for frame in &decoded.frames {
            assert_eq!(frame.rgb_bytes.len(), 64 * 64 * 3);
            assert!(
                frame.rgb_bytes.iter().any(|&b| b > 0),
                "decoded pixels should not be all zeros"
            );
        }
        for pair in decoded.frames.windows(2) {
            assert!(
                pair[1].timestamp_secs - pair[0].timestamp_secs >= 0.45,
                "sampled timestamps must advance by ~0.5s: {} -> {}",
                pair[0].timestamp_secs,
                pair[1].timestamp_secs
            );
        }

        // QuickTime MOV container.
        let mov = cached_mov_clip();
        assert_eq!(
            sniff_container_format(mov),
            Ok(VideoContainerFormat::QuickTime)
        );
        let mov_decoded = decode_video_in_process(mov, &VideoDecodeLimits::default())
            .expect("valid QuickTime MOV must decode");
        assert_eq!((mov_decoded.width, mov_decoded.height), (64, 64));
        assert!(!mov_decoded.frames.is_empty());
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn rejects_truncated_moov_corrupt_nal_and_zero_duration_clips() {
        let valid_mp4 = cached_mp4_clip();

        // 1. Truncated moov box.
        let (moov_start, _, moov_end) =
            find_box(valid_mp4, b"moov").expect("valid MP4 must contain moov");
        let cut = moov_start + (moov_end - moov_start) / 2;
        let truncated_moov = &valid_mp4[..cut];
        let err = decode_video_in_process(truncated_moov, &VideoDecodeLimits::default())
            .expect_err("truncated moov must fail");
        assert!(
            err.is_client_error(),
            "truncated moov should be a client error, got {err:?}"
        );

        // 2. Corrupt NAL payload inside mdat.
        let mut corrupt_nal = valid_mp4.to_vec();
        let (_, mdat_payload, mdat_end) =
            find_box(&corrupt_nal, b"mdat").expect("valid MP4 must contain mdat");
        for byte in &mut corrupt_nal[mdat_payload..mdat_end] {
            *byte = 0xFF;
        }
        let err = decode_video_in_process(&corrupt_nal, &VideoDecodeLimits::default())
            .expect_err("corrupt NAL in mdat must fail");
        assert!(
            err.is_client_error(),
            "corrupt NAL should be a client error, got {err:?}"
        );

        // 3. Zero-duration clip (mvhd/tkhd/mdhd/elst durations patched to 0).
        let mut zero_dur = valid_mp4.to_vec();
        patch_box_durations(&mut zero_dur, 0);
        let err = decode_video_in_process(&zero_dur, &VideoDecodeLimits::default())
            .expect_err("zero-duration clip must be refused");
        assert!(
            matches!(
                err,
                VideoDecodeError::ZeroDuration | VideoDecodeError::MalformedContainer { .. }
            ),
            "expected ZeroDuration/MalformedContainer, got {err:?}"
        );
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn refuses_tiny_byte_huge_duration_decompression_bomb_before_decode() {
        // Start from a tiny (~2-5 KiB) valid MP4 and patch its header duration
        // to ~3,500,000 seconds (~40 days at timescale 600).
        let mut bomb = cached_mp4_clip().to_vec();
        assert!(
            bomb.len() < 64 * 1024,
            "bomb fixture should be tiny compressed bytes"
        );
        patch_box_durations(&mut bomb, u32::MAX / 2);

        let err = probe_video_in_process(&bomb, &VideoDecodeLimits::default())
            .expect_err("huge-duration decompression bomb must fail pre-check");
        assert!(
            matches!(
                err,
                VideoDecodeError::DecompressionBomb { .. }
                    | VideoDecodeError::FrameLimitExceeded { .. }
                    | VideoDecodeError::DecodedBytesExceeded { .. }
            ),
            "expected decompression-bomb or frame/byte pre-check refusal, got {err:?}"
        );
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn enforces_per_request_decoded_byte_budget() {
        let mp4 = cached_mp4_clip();
        // One 64x64 RGB24 frame is 12,288 bytes; cap below 2 frames.
        let tight = VideoDecodeLimits::default().with_max_decoded_bytes(15_000);
        let err = decode_video_in_process(mp4, &tight)
            .expect_err("tight decoded byte budget must reject multi-frame clip");
        assert!(
            matches!(err, VideoDecodeError::DecodedBytesExceeded { .. }),
            "expected DecodedBytesExceeded, got {err:?}"
        );
    }

    #[test]
    fn wall_clock_timeout_kills_stalled_helper_process() {
        // Minimal valid MP4 header passes the parent sniffer and launches the
        // command; `/bin/sleep 60` simulates a hung decoder helper.
        let mut fake_mp4 = vec![0, 0, 0, 20];
        fake_mp4.extend_from_slice(b"ftypisom\0\0\0\0isom");

        let limits = VideoDecodeLimits::default().with_timeout_ms(120);
        let start = std::time::Instant::now();
        let mut cmd = std::process::Command::new("/bin/sleep");
        cmd.arg("60");

        let err = decode_video_with_command(&mut cmd, &fake_mp4, &limits)
            .expect_err("hung helper must time out");
        let elapsed = start.elapsed();

        assert_eq!(err, VideoDecodeError::TimedOut { timeout_ms: 120 });
        assert!(
            elapsed < std::time::Duration::from_secs(3),
            "timeout kill should return promptly, took {elapsed:?}"
        );
    }
}
