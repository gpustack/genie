//! Audited FFI boundary into the macOS Objective-C `AVAssetReader` shim.
//!
//! This is the ONLY module in `crates/video` permitted to contain `unsafe`
//! code. Every `unsafe` block states its soundness invariants explicitly.

#![allow(unsafe_code)]

use std::path::Path;

use crate::limits::{VideoDecodeError, VideoDecodeLimits, VideoProbeMetadata};
use crate::DecodedVideoFrame;

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use crate::limits::{
        VideoDecodeError, VideoDecodeLimits, VideoProbeMetadata, RGB_BYTES_PER_PIXEL,
    };
    use crate::DecodedVideoFrame;

    const GENIE_VIDEO_OK: i32 = 0;
    const GENIE_VIDEO_ERR_INVALID_ARG: i32 = 1;
    const GENIE_VIDEO_ERR_MALFORMED_CONTAINER: i32 = 2;
    const GENIE_VIDEO_ERR_NO_VIDEO_TRACK: i32 = 3;
    const GENIE_VIDEO_ERR_ZERO_DURATION: i32 = 4;
    const GENIE_VIDEO_ERR_DECODE_FAILED: i32 = 5;
    const GENIE_VIDEO_ERR_CALLBACK_ABORT: i32 = 6;
    const GENIE_VIDEO_ERR_NO_FRAMES: i32 = 7;
    const GENIE_VIDEO_ERR_EXCEPTION: i32 = 8;

    const ERR_BUF_LEN: usize = 512;

    #[repr(C)]
    #[derive(Default)]
    struct GenieVideoProbe {
        width: u32,
        height: u32,
        rotation_degrees: u32,
        _reserved: u32,
        duration_secs: f64,
        nominal_fps: f64,
    }

    #[repr(C)]
    struct GenieVideoDecodeParams {
        target_fps: f64,
        max_frames: u32,
        _reserved: u32,
    }

    type GenieVideoFrameCallback = unsafe extern "C" fn(
        user_ctx: *mut c_void,
        timestamp_secs: f64,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        bgra_ptr: *const u8,
        bgra_len: usize,
    ) -> i32;

    extern "C" {
        fn genie_video_probe_file(
            path: *const c_char,
            out_probe: *mut GenieVideoProbe,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        fn genie_video_decode_file(
            path: *const c_char,
            params: *const GenieVideoDecodeParams,
            on_frame: GenieVideoFrameCallback,
            user_ctx: *mut c_void,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        #[cfg(test)]
        fn genie_video_test_write_clip(
            path: *const c_char,
            is_quicktime_mov: u32,
            width: u32,
            height: u32,
            frame_count: u32,
            fps: f64,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;
    }

    fn path_to_cstring(path: &Path) -> Result<CString, VideoDecodeError> {
        CString::new(path.as_os_str().as_bytes()).map_err(|_| VideoDecodeError::Io {
            reason: "temporary video path contains interior NUL byte".to_owned(),
        })
    }

    fn err_buf_to_string(buf: &[c_char; ERR_BUF_LEN]) -> String {
        // SAFETY: `buf` is zero-initialized and null-terminated by `snprintf`
        // in `avfoundation_shim.m`; we also guarantee a trailing NUL byte.
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
        cstr.to_string_lossy().into_owned()
    }

    fn map_shim_error(code: i32, msg: String) -> VideoDecodeError {
        match code {
            GENIE_VIDEO_ERR_INVALID_ARG => VideoDecodeError::InvalidLimits { reason: msg },
            GENIE_VIDEO_ERR_MALFORMED_CONTAINER => {
                VideoDecodeError::MalformedContainer { reason: msg }
            }
            GENIE_VIDEO_ERR_NO_VIDEO_TRACK => VideoDecodeError::NoVideoTrack,
            GENIE_VIDEO_ERR_ZERO_DURATION => VideoDecodeError::ZeroDuration,
            GENIE_VIDEO_ERR_DECODE_FAILED
            | GENIE_VIDEO_ERR_NO_FRAMES
            | GENIE_VIDEO_ERR_EXCEPTION => VideoDecodeError::DecodeFailed { reason: msg },
            other => VideoDecodeError::DecodeFailed {
                reason: format!("unexpected AVFoundation shim status {other}: {msg}"),
            },
        }
    }

    pub(super) fn probe_file(path: &Path) -> Result<VideoProbeMetadata, VideoDecodeError> {
        let c_path = path_to_cstring(path)?;
        let mut raw = GenieVideoProbe::default();
        let mut err_buf = [0 as c_char; ERR_BUF_LEN];

        // SAFETY: `c_path` is a valid NUL-terminated string, `raw` is valid
        // writable memory for `GenieVideoProbe`, and `err_buf` has length
        // `ERR_BUF_LEN`. The C shim catches ObjC exceptions internally.
        let rc = unsafe {
            genie_video_probe_file(c_path.as_ptr(), &mut raw, err_buf.as_mut_ptr(), ERR_BUF_LEN)
        };
        err_buf[ERR_BUF_LEN - 1] = 0;

        if rc != GENIE_VIDEO_OK {
            return Err(map_shim_error(rc, err_buf_to_string(&err_buf)));
        }

        Ok(VideoProbeMetadata {
            width: raw.width,
            height: raw.height,
            rotation_degrees: raw.rotation_degrees,
            duration_secs: raw.duration_secs,
            nominal_fps: raw.nominal_fps,
        })
    }

    struct DecodeCollector<'a> {
        limits: &'a VideoDecodeLimits,
        rotation_degrees: u32,
        expected_width: Option<u32>,
        expected_height: Option<u32>,
        accumulated_bytes: u64,
        frames: Vec<DecodedVideoFrame>,
        abort_error: Option<VideoDecodeError>,
    }

    /// Converts a strided 32BGRA buffer into tightly packed RGB24, applying
    /// orthogonal clockwise track rotation (`0`, `90`, `180`, `270`).
    pub(super) fn bgra_to_rgb24_oriented(
        bgra: &[u8],
        src_width: usize,
        src_height: usize,
        bytes_per_row: usize,
        rotation_degrees: u32,
    ) -> (u32, u32, Vec<u8>) {
        let (dst_w, dst_h) = match rotation_degrees {
            90 | 270 => (src_height, src_width),
            _ => (src_width, src_height),
        };
        let mut rgb = vec![0u8; dst_w * dst_h * 3];

        match rotation_degrees {
            90 => {
                for y in 0..src_height {
                    let row = &bgra[y * bytes_per_row..y * bytes_per_row + src_width * 4];
                    for x in 0..src_width {
                        let dst_x = src_height - 1 - y;
                        let dst_y = x;
                        let dst = (dst_y * dst_w + dst_x) * 3;
                        let src = x * 4;
                        rgb[dst] = row[src + 2];
                        rgb[dst + 1] = row[src + 1];
                        rgb[dst + 2] = row[src];
                    }
                }
            }
            180 => {
                for y in 0..src_height {
                    let row = &bgra[y * bytes_per_row..y * bytes_per_row + src_width * 4];
                    let dst_y = src_height - 1 - y;
                    for x in 0..src_width {
                        let dst_x = src_width - 1 - x;
                        let dst = (dst_y * dst_w + dst_x) * 3;
                        let src = x * 4;
                        rgb[dst] = row[src + 2];
                        rgb[dst + 1] = row[src + 1];
                        rgb[dst + 2] = row[src];
                    }
                }
            }
            270 => {
                for y in 0..src_height {
                    let row = &bgra[y * bytes_per_row..y * bytes_per_row + src_width * 4];
                    for x in 0..src_width {
                        let dst_x = y;
                        let dst_y = src_width - 1 - x;
                        let dst = (dst_y * dst_w + dst_x) * 3;
                        let src = x * 4;
                        rgb[dst] = row[src + 2];
                        rgb[dst + 1] = row[src + 1];
                        rgb[dst + 2] = row[src];
                    }
                }
            }
            _ => {
                for y in 0..src_height {
                    let row = &bgra[y * bytes_per_row..y * bytes_per_row + src_width * 4];
                    let dst_row = &mut rgb[y * dst_w * 3..(y + 1) * dst_w * 3];
                    for (dst_px, src_px) in dst_row
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(row.as_chunks::<4>().0.iter())
                    {
                        dst_px[0] = src_px[2];
                        dst_px[1] = src_px[1];
                        dst_px[2] = src_px[0];
                    }
                }
            }
        }

        (dst_w as u32, dst_h as u32, rgb)
    }

    unsafe extern "C" fn collect_frame_cb(
        user_ctx: *mut c_void,
        timestamp_secs: f64,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        bgra_ptr: *const u8,
        bgra_len: usize,
    ) -> i32 {
        // SAFETY: `user_ctx` points to a live `DecodeCollector` on the stack of
        // `decode_file` for the duration of `genie_video_decode_file`, invoked
        // synchronously on the same thread.
        let collector = unsafe { &mut *(user_ctx as *mut DecodeCollector<'_>) };

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let next_count = (collector.frames.len() as u64).saturating_add(1);
            if next_count > u64::from(collector.limits.max_frames) {
                return Err(VideoDecodeError::FrameLimitExceeded {
                    limit: collector.limits.max_frames,
                    demand: next_count,
                });
            }

            let (oriented_w, oriented_h) = match collector.rotation_degrees {
                90 | 270 => (height, width),
                _ => (width, height),
            };
            if oriented_w > collector.limits.max_frame_extent_pixels {
                return Err(VideoDecodeError::FrameExtentExceeded {
                    axis: "width".to_owned(),
                    limit_pixels: collector.limits.max_frame_extent_pixels,
                    demand_pixels: oriented_w,
                });
            }
            if oriented_h > collector.limits.max_frame_extent_pixels {
                return Err(VideoDecodeError::FrameExtentExceeded {
                    axis: "height".to_owned(),
                    limit_pixels: collector.limits.max_frame_extent_pixels,
                    demand_pixels: oriented_h,
                });
            }

            let pixels = u64::from(oriented_w)
                .checked_mul(u64::from(oriented_h))
                .ok_or_else(|| VideoDecodeError::DecodeFailed {
                    reason: "frame pixel product overflowed".to_owned(),
                })?;
            if pixels > collector.limits.max_frame_pixels {
                return Err(VideoDecodeError::FramePixelsExceeded {
                    limit_pixels: collector.limits.max_frame_pixels,
                    demand_pixels: pixels,
                });
            }

            let frame_rgb_bytes = pixels.checked_mul(RGB_BYTES_PER_PIXEL).ok_or(
                VideoDecodeError::DecodedBytesExceeded {
                    limit_bytes: collector.limits.max_decoded_bytes,
                    demand_bytes: u64::MAX,
                },
            )?;
            let next_bytes = collector.accumulated_bytes.saturating_add(frame_rgb_bytes);
            if next_bytes > collector.limits.max_decoded_bytes {
                return Err(VideoDecodeError::DecodedBytesExceeded {
                    limit_bytes: collector.limits.max_decoded_bytes,
                    demand_bytes: next_bytes,
                });
            }

            if let (Some(exp_w), Some(exp_h)) =
                (collector.expected_width, collector.expected_height)
            {
                if exp_w != oriented_w || exp_h != oriented_h {
                    return Err(VideoDecodeError::DecodeFailed {
                        reason: format!(
                            "video stream changed resolution mid-stream from {exp_w}x{exp_h} to {oriented_w}x{oriented_h}"
                        ),
                    });
                }
            } else {
                collector.expected_width = Some(oriented_w);
                collector.expected_height = Some(oriented_h);
            }

            let src_w = width as usize;
            let src_h = height as usize;
            let stride = bytes_per_row as usize;
            let needed =
                src_h
                    .checked_mul(stride)
                    .ok_or_else(|| VideoDecodeError::DecodeFailed {
                        reason: "BGRA buffer stride overflowed".to_owned(),
                    })?;
            if bgra_ptr.is_null() || bgra_len < needed || stride < src_w.saturating_mul(4) {
                return Err(VideoDecodeError::DecodeFailed {
                    reason: "CVPixelBuffer slice is shorter than height * bytes_per_row".to_owned(),
                });
            }

            // SAFETY: `avfoundation_shim.m` locked the CVPixelBuffer read-only
            // and verified `bgra_len == height * bytes_per_row` before invoking
            // this callback; the memory remains valid until we return.
            let bgra_slice = unsafe { std::slice::from_raw_parts(bgra_ptr, bgra_len) };
            let (_, _, rgb_bytes) = bgra_to_rgb24_oriented(
                bgra_slice,
                src_w,
                src_h,
                stride,
                collector.rotation_degrees,
            );

            collector.accumulated_bytes = next_bytes;
            collector.frames.push(DecodedVideoFrame {
                timestamp_secs,
                rgb_bytes,
            });
            Ok(())
        }));

        match result {
            Ok(Ok(())) => 0,
            Ok(Err(err)) => {
                collector.abort_error = Some(err);
                1
            }
            Err(_) => {
                collector.abort_error = Some(VideoDecodeError::DecodeFailed {
                    reason: "internal panic inside video frame collector".to_owned(),
                });
                1
            }
        }
    }

    pub(super) fn decode_file(
        path: &Path,
        probe: &VideoProbeMetadata,
        limits: &VideoDecodeLimits,
    ) -> Result<(u32, u32, Vec<DecodedVideoFrame>), VideoDecodeError> {
        let c_path = path_to_cstring(path)?;
        let params = GenieVideoDecodeParams {
            target_fps: limits.target_fps,
            max_frames: limits.max_frames,
            _reserved: 0,
        };
        let mut collector = DecodeCollector {
            limits,
            rotation_degrees: probe.rotation_degrees,
            expected_width: None,
            expected_height: None,
            accumulated_bytes: 0,
            frames: Vec::new(),
            abort_error: None,
        };
        let mut err_buf = [0 as c_char; ERR_BUF_LEN];

        // SAFETY: All pointers remain valid for the synchronous duration of
        // `genie_video_decode_file`. The callback never unwinds across FFI and
        // the Objective-C shim catches ObjC exceptions internally.
        let rc = unsafe {
            genie_video_decode_file(
                c_path.as_ptr(),
                &params,
                collect_frame_cb,
                (&mut collector as *mut DecodeCollector<'_>).cast::<c_void>(),
                err_buf.as_mut_ptr(),
                ERR_BUF_LEN,
            )
        };
        err_buf[ERR_BUF_LEN - 1] = 0;

        if rc == GENIE_VIDEO_ERR_CALLBACK_ABORT {
            return Err(collector
                .abort_error
                .unwrap_or_else(|| VideoDecodeError::DecodeFailed {
                    reason: "video decode aborted by frame budget".to_owned(),
                }));
        }
        if rc != GENIE_VIDEO_OK {
            return Err(map_shim_error(rc, err_buf_to_string(&err_buf)));
        }

        let width = collector.expected_width.unwrap_or(probe.width);
        let height = collector.expected_height.unwrap_or(probe.height);
        Ok((width, height, collector.frames))
    }

    #[cfg(test)]
    pub(super) fn write_test_clip(
        path: &Path,
        is_quicktime_mov: bool,
        width: u32,
        height: u32,
        frame_count: u32,
        fps: f64,
    ) -> Result<(), String> {
        let c_path = path_to_cstring(path).map_err(|e| e.to_string())?;
        let mut err_buf = [0 as c_char; ERR_BUF_LEN];
        // SAFETY: `c_path` and `err_buf` are valid for the duration of the call.
        let rc = unsafe {
            genie_video_test_write_clip(
                c_path.as_ptr(),
                u32::from(is_quicktime_mov),
                width,
                height,
                frame_count,
                fps,
                err_buf.as_mut_ptr(),
                ERR_BUF_LEN,
            )
        };
        err_buf[ERR_BUF_LEN - 1] = 0;
        if rc == GENIE_VIDEO_OK {
            Ok(())
        } else {
            Err(err_buf_to_string(&err_buf))
        }
    }
}

pub(crate) fn probe_file(path: &Path) -> Result<VideoProbeMetadata, VideoDecodeError> {
    #[cfg(target_os = "macos")]
    {
        macos::probe_file(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        Err(VideoDecodeError::UnsupportedPlatform)
    }
}

pub(crate) fn decode_file(
    path: &Path,
    probe: &VideoProbeMetadata,
    limits: &VideoDecodeLimits,
) -> Result<(u32, u32, Vec<DecodedVideoFrame>), VideoDecodeError> {
    #[cfg(target_os = "macos")]
    {
        macos::decode_file(path, probe, limits)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (path, probe, limits);
        Err(VideoDecodeError::UnsupportedPlatform)
    }
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn write_test_clip(
    path: &Path,
    is_quicktime_mov: bool,
    width: u32,
    height: u32,
    frame_count: u32,
    fps: f64,
) -> Result<(), String> {
    macos::write_test_clip(path, is_quicktime_mov, width, height, frame_count, fps)
}

#[cfg(all(test, target_os = "macos"))]
mod rotation_tests {
    use super::macos::bgra_to_rgb24_oriented;

    #[test]
    fn bgra_to_rgb24_oriented_rotates_0_90_180_270_clockwise() {
        // 3x2 BGRA image with unique RGB per pixel (row-major):
        //   (0,0)=A(1,2,3)   (1,0)=B(4,5,6)   (2,0)=C(7,8,9)
        //   (0,1)=D(10,11,12) (1,1)=E(13,14,15) (2,1)=F(16,17,18)
        let pixels = [
            [1u8, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
            [13, 14, 15],
            [16, 17, 18],
        ];
        // Add 4 trailing padding bytes per row to exercise strided `bytes_per_row`.
        let stride = 3 * 4 + 4;
        let mut bgra = vec![0u8; 2 * stride];
        for y in 0..2 {
            for x in 0..3 {
                let rgb = pixels[y * 3 + x];
                let off = y * stride + x * 4;
                bgra[off] = rgb[2];
                bgra[off + 1] = rgb[1];
                bgra[off + 2] = rgb[0];
                bgra[off + 3] = 255;
            }
        }

        let (w0, h0, rgb0) = bgra_to_rgb24_oriented(&bgra, 3, 2, stride, 0);
        assert_eq!((w0, h0), (3, 2));
        assert_eq!(&rgb0[0..3], &[1, 2, 3]);
        assert_eq!(&rgb0[15..18], &[16, 17, 18]);

        // 90° CW: 2x3 -> top-left is D(0,1), top-right is A(0,0), bottom-right is C(2,0)
        let (w90, h90, rgb90) = bgra_to_rgb24_oriented(&bgra, 3, 2, stride, 90);
        assert_eq!((w90, h90), (2, 3));
        assert_eq!(&rgb90[0..3], &[10, 11, 12]);
        assert_eq!(&rgb90[3..6], &[1, 2, 3]);
        assert_eq!(&rgb90[15..18], &[7, 8, 9]);

        // 180°: 3x2 -> top-left is F(2,1), bottom-right is A(0,0)
        let (w180, h180, rgb180) = bgra_to_rgb24_oriented(&bgra, 3, 2, stride, 180);
        assert_eq!((w180, h180), (3, 2));
        assert_eq!(&rgb180[0..3], &[16, 17, 18]);
        assert_eq!(&rgb180[15..18], &[1, 2, 3]);

        // 270° CW: 2x3 -> top-left is C(2,0), top-right is F(2,1), bottom-left is A(0,0)
        let (w270, h270, rgb270) = bgra_to_rgb24_oriented(&bgra, 3, 2, stride, 270);
        assert_eq!((w270, h270), (2, 3));
        assert_eq!(&rgb270[0..3], &[7, 8, 9]);
        assert_eq!(&rgb270[3..6], &[16, 17, 18]);
        assert_eq!(&rgb270[12..15], &[1, 2, 3]);
    }
}
