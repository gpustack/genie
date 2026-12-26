//! MP4/QuickTime `video_url` ingress, route-scoped bounded body reading,
//! `crates/video` error mapping, and lossless stored-PNG frame encoding.
//!
//! Keeps `crates/server` strictly `#![forbid(unsafe_code)]` with zero new
//! third-party dependencies while translating decoded [`video::DecodedVideo`]
//! RGB24 frames into [`VisualKind::FrameSequence`] [`RawFrame`] payloads that
//! every resident vision engine consumes directly via `vision::decode`.

use std::pin::Pin;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{header, HeaderMap};
use serde_json::Value;
use tokio_stream::Stream;

use crate::engine::{RawFrame, VisualKind, VisualPart, VisualSource};
use crate::error::ApiError;
use crate::protocol::base64_decode;

/// Maximum concurrent generation requests permitted to buffer a `> max_body_bytes`
/// video-bearing payload simultaneously, preventing memory-amplification DoS while
/// still allowing trailing video blocks after `> 1 MiB` of leading text/images.
pub const MAX_CONCURRENT_LARGE_VIDEO_BODIES: usize = 4;

/// Maximum number of video inputs admitted in a single request (mirroring
/// [`crate::DEFAULT_MAX_IMAGES`] for images).
pub const DEFAULT_MAX_VIDEOS: usize = 8;

/// Overall wall-clock timeout for resolving and decoding all pending videos in
/// one request (`120 s`), bounding tokio blocking-pool residency.
pub const REQUEST_VIDEO_RESOLUTION_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(120);

/// Route-scoped maximum HTTP request body size for image-bearing generation
/// requests (`32 MiB`, symmetric with `SYSTEMONE_MAX_BODY_BYTES`), leaving
/// headroom for multi-MiB base64 PNG/JPEG/WebP payloads while pure-text
/// requests remain capped at `max_body_bytes` (`1 MiB` default).
pub const DEFAULT_IMAGE_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Route-scoped maximum HTTP request body size for video-bearing generation
/// requests (`96 MiB`), leaving ~10.67 MiB JSON headroom above a `64 MiB`
/// base64-encoded MP4/QuickTime clip (~85.33 MiB) while non-media requests
/// remain capped at `max_body_bytes` (`1 MiB` default).
pub const DEFAULT_VIDEO_MAX_BODY_BYTES: usize = 96 * 1024 * 1024;

/// Maximum compressed MP4/QuickTime payload size (`64 MiB`), matching `crates/video`.
pub const DEFAULT_VIDEO_MAX_INPUT_BYTES: usize = video::DEFAULT_MAX_INPUT_BYTES;

/// Injectable video decoder function; defaults to [`video::decode_video_isolated`].
pub type VideoDecodeFn = Arc<
    dyn Fn(&[u8], &video::VideoDecodeLimits) -> Result<video::DecodedVideo, video::VideoDecodeError>
        + Send
        + Sync,
>;

/// Production video decoder delegating out-of-process via `genie __decode-video`.
pub(crate) fn default_video_decoder() -> VideoDecodeFn {
    Arc::new(video::decode_video_isolated)
}

/// Raw video source captured during synchronous JSON request parsing, before
/// async HTTP fetch and isolated out-of-process decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VideoPayloadSource {
    /// Decoded MP4/QuickTime bytes from an inline data URI or Anthropic base64 block.
    Inline(Vec<u8>),
    /// Remote `http://` or `https://` URL awaiting bounded SSRF-checked fetch.
    Reference(String),
}

/// One `video_url` / `input_video` / Anthropic `video` slot waiting to be
/// resolved into [`VisualKind::FrameSequence`] frames before engine admission.
///
/// Corresponds 1:1 in traversal order with empty-frame `FrameSequence`
/// placeholder parts inserted into `Message.content`, making resolution
/// invariant to system-message insertion, merging, or `tool_result` splitting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingVideo {
    pub field: String,
    pub source: VideoPayloadSource,
}

/// Placeholder visual part inserted in-order for a parsed video block before
/// async fetch and isolated decoding populates its sampled PNG frames.
pub(crate) fn placeholder_visual_part() -> VisualPart {
    VisualPart {
        kind: VisualKind::FrameSequence,
        frames: Vec::new(),
    }
}

/// Whether `mime` is an admitted MP4 or QuickTime video container MIME type.
pub(crate) fn is_supported_video_mime(mime: &str) -> bool {
    let base = mime.split(';').next().unwrap_or("").trim();
    base.eq_ignore_ascii_case("video/mp4") || base.eq_ignore_ascii_case("video/quicktime")
}

/// Parse an OpenAI `video_url` (or Responses `input_video` `video_url`) value.
///
/// Accepts either `{"url": "..."}` or a bare URL string. Supports:
/// - `data:video/mp4;base64,...` and `data:video/quicktime;base64,...` (<= 64 MiB decoded)
/// - `http://...` and `https://...` (resolved asynchronously with SSRF protection)
///
/// Maps unsupported MIME types to HTTP `415`, oversized payloads to HTTP `413`,
/// and malformed URLs/base64 to HTTP `400`.
pub(crate) fn parse_video_url_value(
    value: &Value,
    field: &str,
) -> Result<VideoPayloadSource, ApiError> {
    let (url_field, url) = match value {
        Value::String(text) => (field.to_string(), text.as_str()),
        Value::Object(object) => {
            let url_field = format!("{field}.url");
            let url = object
                .get("url")
                .ok_or_else(|| ApiError::missing_parameter(&url_field))?
                .as_str()
                .ok_or_else(|| {
                    ApiError::invalid_value(&url_field, "'url' must be a string".into())
                })?;
            (url_field, url)
        }
        _ => {
            return Err(ApiError::invalid_value(
                field,
                format!("'{field}' must be an object with a 'url' string or a URL string"),
            ));
        }
    };
    parse_video_url_str(url, &url_field)
}

fn parse_video_url_str(url: &str, url_field: &str) -> Result<VideoPayloadSource, ApiError> {
    if url.is_empty() {
        return Err(ApiError::invalid_value(
            url_field,
            "'url' must not be empty".into(),
        ));
    }
    if let Some(rest) = url.strip_prefix("data:") {
        let (header, payload) = rest.split_once(',').ok_or_else(|| {
            ApiError::invalid_value(
                url_field,
                "data URL is missing a ',' between header and payload".to_string(),
            )
        })?;
        if payload.is_empty() {
            return Err(ApiError::invalid_value(
                url_field,
                "data URL is empty".into(),
            ));
        }
        let mut header_parts = header.split(';');
        let mime = header_parts.next().unwrap_or("").trim();
        if !is_supported_video_mime(mime) {
            return Err(ApiError::unsupported_media_type(format!(
                "data URL mime '{mime}' is not supported; use video/mp4 or video/quicktime"
            ))
            .with_param(url_field));
        }
        let is_base64 = header_parts.any(|part| part.trim().eq_ignore_ascii_case("base64"));
        if !is_base64 {
            return Err(ApiError::invalid_value(
                url_field,
                "data URL must be base64-encoded; no other encoding is accepted".to_string(),
            ));
        }
        let bytes = decode_bounded_video_base64(payload, url_field)?;
        Ok(VideoPayloadSource::Inline(bytes))
    } else if url.starts_with("http://") || url.starts_with("https://") {
        Ok(VideoPayloadSource::Reference(url.to_string()))
    } else {
        Err(ApiError::invalid_value(
            url_field,
            "url must be a data:video/{mp4|quicktime};base64,... URL or http(s) URL".into(),
        ))
    }
}

/// Parse an Anthropic `{"type": "video", "source": ...}` source object.
pub(crate) fn parse_anthropic_video_source(
    value: &Value,
    field: &str,
) -> Result<VideoPayloadSource, ApiError> {
    let obj = value
        .as_object()
        .ok_or_else(|| ApiError::invalid_value(field, format!("{field} must be an object")))?;
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        ApiError::invalid_value(format!("{field}.type"), "must be a string".into())
    })?;
    match kind {
        "base64" => {
            let media_field = format!("{field}.media_type");
            let media_type = obj
                .get("media_type")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid_value(&media_field, "must be a string".into()))?;
            if !is_supported_video_mime(media_type) {
                return Err(ApiError::unsupported_media_type(format!(
                    "{media_field} '{media_type}' is not supported; use video/mp4 or video/quicktime"
                ))
                .with_param(&media_field));
            }
            let data_field = format!("{field}.data");
            let data = obj.get("data").and_then(Value::as_str).ok_or_else(|| {
                ApiError::invalid_value(&data_field, "must be a base64 string".into())
            })?;
            if data.is_empty() {
                return Err(ApiError::invalid_value(
                    &data_field,
                    "must not be empty".into(),
                ));
            }
            let bytes = decode_bounded_video_base64(data, &data_field)?;
            Ok(VideoPayloadSource::Inline(bytes))
        }
        "url" => {
            let url_field = format!("{field}.url");
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid_value(&url_field, "must be a string".into()))?;
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(ApiError::invalid_value(
                    &url_field,
                    "must be an http(s) URL".into(),
                ));
            }
            Ok(VideoPayloadSource::Reference(url.to_string()))
        }
        other => Err(ApiError::invalid_value(
            format!("{field}.type"),
            format!("'{other}' is not supported; use 'base64' or 'url'"),
        )),
    }
}

fn decode_bounded_video_base64(payload: &str, field: &str) -> Result<Vec<u8>, ApiError> {
    // Reject obviously oversized base64 strings BEFORE allocating decoded bytes.
    let non_ws = payload
        .bytes()
        .filter(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        .count();
    let max_b64_chars = DEFAULT_VIDEO_MAX_INPUT_BYTES.div_ceil(3) * 4;
    if non_ws > max_b64_chars {
        let approx_bytes = (non_ws / 4).saturating_mul(3);
        return Err(ApiError::payload_too_large(format!(
            "compressed video input limit {DEFAULT_VIDEO_MAX_INPUT_BYTES} bytes exceeded by demand {approx_bytes} bytes"
        ))
        .with_param(field));
    }
    let bytes = base64_decode(payload)
        .map_err(|err| ApiError::invalid_value(field, format!("base64 decode failed: {err}")))?;
    if bytes.is_empty() {
        return Err(ApiError::invalid_value(
            field,
            "video payload is empty".into(),
        ));
    }
    if bytes.len() > DEFAULT_VIDEO_MAX_INPUT_BYTES {
        return Err(ApiError::payload_too_large(format!(
            "compressed video input limit {DEFAULT_VIDEO_MAX_INPUT_BYTES} bytes exceeded by demand {} bytes",
            bytes.len()
        ))
        .with_param(field));
    }
    Ok(bytes)
}

/// Map a [`video::VideoDecodeError`] onto the server's HTTP status and error contract:
/// - `InputTooLarge` -> `413 Payload Too Large`
/// - `UnsupportedFormat` -> `415 Unsupported Media Type`
/// - Malformed / zero-duration / decompression-bomb / decode errors -> `400 Bad Request`
/// - `TimedOut` -> `504 Gateway Timeout`
/// - Helper crash / host I/O / unsupported platform -> `500 Internal Server Error`
pub(crate) fn map_video_decode_error(field: &str, err: video::VideoDecodeError) -> ApiError {
    if err.is_payload_too_large() {
        ApiError::payload_too_large(err.to_string()).with_param(field)
    } else if err.is_unsupported_media() {
        ApiError::unsupported_media_type(err.to_string()).with_param(field)
    } else if err.is_client_error() {
        ApiError::invalid_value(field, err.to_string())
    } else if matches!(err, video::VideoDecodeError::TimedOut { .. }) {
        ApiError::gateway_timeout(err.to_string()).with_param(field)
    } else {
        ApiError::internal(err.to_string())
    }
}

/// Convert a [`video::DecodedVideo`] into a [`VisualPart`] (`FrameSequence`)
/// with each sampled RGB24 frame encoded as a lossless stored-DEFLATE PNG.
pub(crate) fn decoded_video_to_visual_part(
    field: &str,
    decoded: video::DecodedVideo,
) -> Result<VisualPart, ApiError> {
    if decoded.frames.is_empty() {
        return Err(ApiError::invalid_value(
            field,
            "video decoded to zero sampled frames".to_string(),
        ));
    }
    let mut frames = Vec::with_capacity(decoded.frames.len());
    for frame in decoded.frames {
        let png = encode_rgb24_to_stored_png(decoded.width, decoded.height, &frame.rgb_bytes)
            .map_err(|reason| {
                ApiError::internal(format!("failed encoding decoded video frame: {reason}"))
            })?;
        frames.push(RawFrame {
            seconds: frame.timestamp_secs,
            source: VisualSource::Inline(png),
        });
    }
    Ok(VisualPart {
        kind: VisualKind::FrameSequence,
        frames,
    })
}

/// Media markers found during a single fast pass over a `> max_body_bytes`
/// generation request body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MediaPayloadMarkers {
    has_video: bool,
    has_image: bool,
}

/// Scan a generation HTTP request body once for video or image JSON/MIME
/// markers (ASCII case-insensitive), anchoring on JSON quote (`"`), data-URI
/// colon (`:`), or MIME slash (`/`).
///
/// Base64 payloads contain none of `"` or `:` and only rare `e/` / `o/` pairs,
/// keeping multi-MiB inline image/video scans effectively O(N) single-byte
/// inspection with near-zero marker comparisons.
///
/// Deliberately includes the Anthropic block marker `"image"` so unsupported
/// image MIME types still reach Phase 3/parser validation (HTTP 415 instead of
/// 413); Phase 3 (`enforce_parsed_generation_body_limit`) strictly enforces
/// `max_body_bytes` for any parsed request lacking actual image/video parts,
/// while `large_body_slots` bounds concurrent in-memory buffering.
fn scan_media_payload_markers(buf: &[u8]) -> MediaPayloadMarkers {
    const QUOTED_VIDEO_MARKERS: &[&[u8]] = &[b"\"video_url\"", b"\"input_video\"", b"\"video\""];
    const QUOTED_IMAGE_MARKERS: &[&[u8]] = &[b"\"image_url\"", b"\"input_image\"", b"\"image\""];
    const VIDEO_MIME_SUFFIXES: &[&[u8]] = &[b"/mp4", b"/quicktime"];
    const IMAGE_MIME_SUFFIXES: &[&[u8]] = &[b"/png", b"/jpeg", b"/webp", b"/gif"];

    let mut found = MediaPayloadMarkers {
        has_video: false,
        has_image: false,
    };

    for (idx, &byte) in buf.iter().enumerate() {
        match byte {
            b'"' => {
                let tail = &buf[idx..];
                if !found.has_video
                    && tail.len() >= 7
                    && matches!(tail[1], b'v' | b'V' | b'i' | b'I')
                    && QUOTED_VIDEO_MARKERS
                        .iter()
                        .any(|m| tail.len() >= m.len() && tail[..m.len()].eq_ignore_ascii_case(m))
                {
                    found.has_video = true;
                    // Video cap is the widest tier, so scanning can stop immediately.
                    return found;
                }
                if !found.has_image
                    && tail.len() >= 7
                    && matches!(tail[1], b'i' | b'I')
                    && QUOTED_IMAGE_MARKERS
                        .iter()
                        .any(|m| tail.len() >= m.len() && tail[..m.len()].eq_ignore_ascii_case(m))
                {
                    found.has_image = true;
                }
            }
            b':' => {
                if !found.has_image
                    && idx >= 4
                    && buf[idx - 4..idx].eq_ignore_ascii_case(b"data")
                    && buf.len() >= idx + 7
                    && buf[idx + 1..idx + 7].eq_ignore_ascii_case(b"image/")
                {
                    found.has_image = true;
                }
            }
            b'/' => {
                let tail = &buf[idx..];
                if !found.has_video
                    && idx >= 5
                    && matches!(buf[idx - 1], b'o' | b'O')
                    && buf[idx - 5..idx].eq_ignore_ascii_case(b"video")
                    && VIDEO_MIME_SUFFIXES
                        .iter()
                        .any(|s| tail.len() >= s.len() && tail[..s.len()].eq_ignore_ascii_case(s))
                {
                    found.has_video = true;
                    return found;
                }
                if !found.has_image
                    && idx >= 5
                    && matches!(buf[idx - 1], b'e' | b'E')
                    && buf[idx - 5..idx].eq_ignore_ascii_case(b"image")
                    && IMAGE_MIME_SUFFIXES
                        .iter()
                        .any(|s| tail.len() >= s.len() && tail[..s.len()].eq_ignore_ascii_case(s))
                {
                    found.has_image = true;
                }
            }
            _ => {}
        }
    }

    found
}

/// Fail-closed Phase 3 post-parse structural body-size verification shared by
/// generation endpoints (`/v1/chat/completions`, `/v1/responses`,
/// `/v1/messages`, `/v1/messages/count_tokens`).
///
/// - Requests `<= max_body_bytes` (`1 MiB` default) always pass.
/// - Requests carrying parsed videos pass up to `max(max_body_bytes, max_video_body_bytes)`.
/// - Requests carrying parsed images pass up to `max(max_body_bytes, max_image_body_bytes)`.
/// - Pure-text requests `> max_body_bytes` (including smuggled prose containing
///   `"image_url"` or `"video_url"`) fail with HTTP `413` naming `max_body_bytes`.
pub(crate) fn enforce_parsed_generation_body_limit(
    body_len: usize,
    max_body_bytes: usize,
    max_image_body_bytes: usize,
    max_video_body_bytes: usize,
    has_videos: bool,
    has_images: bool,
) -> Result<(), ApiError> {
    if body_len <= max_body_bytes {
        return Ok(());
    }
    if has_videos {
        let cap = max_body_bytes.max(max_video_body_bytes);
        return if body_len <= cap {
            Ok(())
        } else {
            Err(ApiError::body_too_large(cap))
        };
    }
    if has_images {
        let cap = max_body_bytes.max(max_image_body_bytes);
        return if body_len <= cap {
            Ok(())
        } else {
            Err(ApiError::body_too_large(cap))
        };
    }
    Err(ApiError::body_too_large(max_body_bytes))
}

/// Short bounded wait when all concurrent large-body slots are occupied,
/// avoiding spurious 503s under brief bursts while preserving the memory cap.
const LARGE_BODY_SLOT_ACQUIRE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

/// Stream a generation endpoint request body with a route-scoped tiered cap:
///
/// 1. Fast `Content-Length` check against the maximum admitted generation cap
///    (`max(max_body_bytes, max_image_body_bytes, max_video_body_bytes)`).
/// 2. Stream up to that cap behind `large_body_slots` concurrency bounding so
///    multi-turn or multi-image requests with `> max_body_bytes` (`1 MiB`) of
///    inline base64 images (`<= 32 MiB`) or trailing videos (`<= 96 MiB`) are
///    admitted cleanly without memory-amplification DoS.
/// 3. If the completed body exceeds `max_body_bytes` (`1 MiB`), enforce:
///    - `max_video_body_bytes` when a video marker is present,
///    - `max_image_body_bytes` when an image marker is present,
///    - `max_body_bytes` (HTTP `413`) otherwise.
/// 4. Callers perform fail-closed Phase 3 post-parse structural verification via
///    [`enforce_parsed_generation_body_limit`], while non-generation routes
///    remain capped strictly at `max_body_bytes`.
pub(crate) async fn read_bounded_generation_body(
    headers: &HeaderMap,
    body: Body,
    max_body_bytes: usize,
    max_image_body_bytes: usize,
    max_video_body_bytes: usize,
    large_body_slots: &tokio::sync::Semaphore,
) -> Result<Bytes, ApiError> {
    let effective_image_cap = max_body_bytes.max(max_image_body_bytes);
    let effective_video_cap = max_body_bytes.max(max_video_body_bytes);
    let effective_stream_cap = effective_image_cap.max(effective_video_cap);

    if let Some(content_length) = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
    {
        if content_length > effective_stream_cap as u64 {
            return Err(ApiError::body_too_large(effective_stream_cap));
        }
    }

    let mut stream = body.into_data_stream();
    let mut buf: Vec<u8> = Vec::new();
    let mut large_body_permit: Option<tokio::sync::SemaphorePermit<'_>> = None;

    while let Some(frame_res) = std::future::poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await
    {
        let chunk = frame_res
            .map_err(|err| ApiError::malformed(format!("failed reading request body: {err}")))?;
        if chunk.is_empty() {
            continue;
        }
        let next_len = buf.len().saturating_add(chunk.len());
        if next_len > effective_stream_cap {
            return Err(ApiError::body_too_large(effective_stream_cap));
        }
        if next_len > max_body_bytes && large_body_permit.is_none() {
            // Bound concurrent > max_body_bytes in-memory buffering so crafted
            // requests cannot amplify server memory across many parallel streams.
            let permit =
                tokio::time::timeout(LARGE_BODY_SLOT_ACQUIRE_TIMEOUT, large_body_slots.acquire())
                    .await
                    .map_err(|_| {
                        ApiError::overloaded_with_detail(
                            "too many concurrent large multimodal request bodies in flight"
                                .to_string(),
                        )
                    })?
                    .map_err(|_| {
                        ApiError::overloaded_with_detail(
                            "too many concurrent large multimodal request bodies in flight"
                                .to_string(),
                        )
                    })?;
            large_body_permit = Some(permit);
        }
        buf.extend_from_slice(&chunk);
    }

    if buf.len() > max_body_bytes {
        let markers = scan_media_payload_markers(&buf);
        if markers.has_video {
            if buf.len() > effective_video_cap {
                return Err(ApiError::body_too_large(effective_video_cap));
            }
        } else if markers.has_image {
            if buf.len() > effective_image_cap {
                return Err(ApiError::body_too_large(effective_image_cap));
            }
        } else {
            return Err(ApiError::body_too_large(max_body_bytes));
        }
    }

    drop(large_body_permit);
    Ok(Bytes::from(buf))
}

/// Encode tightly packed 8-bit RGB24 pixels (`width * height * 3`) into a
/// valid lossless 8-bit Truecolor PNG using uncompressed stored DEFLATE blocks.
///
/// Pure safe Rust with zero external crates: runs at memcpy speed and decodes
/// bit-for-bit identically through `vision::decode::decode_to_rgb`.
pub(crate) fn encode_rgb24_to_stored_png(
    width: u32,
    height: u32,
    rgb_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("PNG width and height must be non-zero".to_string());
    }
    let row_bytes = (width as usize)
        .checked_mul(3)
        .ok_or_else(|| "PNG row width overflowed".to_string())?;
    let expected_rgb = (height as usize)
        .checked_mul(row_bytes)
        .ok_or_else(|| "PNG pixel buffer size overflowed".to_string())?;
    if rgb_bytes.len() != expected_rgb {
        return Err(format!(
            "RGB buffer length {} does not match {}x{}x3 ({expected_rgb})",
            rgb_bytes.len(),
            width,
            height
        ));
    }

    let scanline_len = row_bytes
        .checked_add(1)
        .ok_or_else(|| "PNG scanline length overflowed".to_string())?;
    let raw_len = (height as usize)
        .checked_mul(scanline_len)
        .ok_or_else(|| "PNG raw stream size overflowed".to_string())?;

    // Build uncompressed PNG scanlines (`filter = 0` per row) and compute Adler-32.
    let mut raw = Vec::with_capacity(raw_len);
    for row in rgb_bytes.chunks_exact(row_bytes) {
        raw.push(0u8);
        raw.extend_from_slice(row);
    }

    // Wrap `raw` in a zlib stream with stored DEFLATE blocks (max 65,535 bytes each).
    const MAX_STORED_BLOCK: usize = u16::MAX as usize;
    let block_count = raw.len().div_ceil(MAX_STORED_BLOCK).max(1);
    let mut zlib = Vec::with_capacity(2 + raw.len() + block_count * 5 + 4);
    zlib.push(0x78); // CMF: DEFLATE, 32 KiB window
    zlib.push(0x01); // FLG: FCHECK (0x7801 % 31 == 0), no dict, fastest level

    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(MAX_STORED_BLOCK);
        let is_final = offset + len == raw.len();
        zlib.push(u8::from(is_final)); // BFINAL | BTYPE=00 (stored)
        let len16 = len as u16;
        let nlen16 = !len16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&nlen16.to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolor RGB
    ihdr[10] = 0; // compression: deflate
    ihdr[11] = 0; // filter: adaptive
    ihdr[12] = 0; // interlace: none

    let mut png = Vec::with_capacity(8 + (12 + ihdr.len()) + (12 + zlib.len()) + 12);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_png(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_png(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::protocol::base64_encode;

    use super::*;

    #[test]
    fn parses_video_url_data_uris_and_maps_400_413_415() {
        let payload = b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom";
        let b64 = base64_encode(payload);

        let mp4 = parse_video_url_value(
            &json!({"url": format!("data:video/mp4;base64,{b64}")}),
            "messages[0].content[0].video_url",
        )
        .unwrap();
        assert_eq!(mp4, VideoPayloadSource::Inline(payload.to_vec()));

        let mov = parse_video_url_value(
            &json!(format!("data:video/quicktime;base64,{b64}")),
            "messages[0].content[0].video_url",
        )
        .unwrap();
        assert_eq!(mov, VideoPayloadSource::Inline(payload.to_vec()));

        let remote = parse_video_url_value(
            &json!({"url": "https://example.com/clip.mp4"}),
            "messages[0].content[0].video_url",
        )
        .unwrap();
        assert_eq!(
            remote,
            VideoPayloadSource::Reference("https://example.com/clip.mp4".to_string())
        );

        // Unsupported MIME -> 415
        let webm_err = parse_video_url_value(
            &json!({"url": format!("data:video/webm;base64,{b64}")}),
            "messages[0].content[0].video_url",
        )
        .unwrap_err();
        assert_eq!(webm_err.status, 415);
        assert_eq!(webm_err.code, "unsupported_media_type");

        // Anthropic unsupported MIME -> 415
        let anthropic_err = parse_anthropic_video_source(
            &json!({"type": "base64", "media_type": "video/x-matroska", "data": b64}),
            "messages[0].content[0].source",
        )
        .unwrap_err();
        assert_eq!(anthropic_err.status, 415);

        // Non-http scheme -> 400
        let file_err = parse_video_url_value(
            &json!({"url": "file:///etc/passwd"}),
            "messages[0].content[0].video_url",
        )
        .unwrap_err();
        assert_eq!(file_err.status, 400);

        // Invalid base64 -> 400
        let bad_b64 = parse_video_url_value(
            &json!({"url": "data:video/mp4;base64,!!!"}),
            "messages[0].content[0].video_url",
        )
        .unwrap_err();
        assert_eq!(bad_b64.status, 400);

        // Oversized > 64 MiB base64 payload -> 413 without decoding
        let huge_b64 = "A".repeat(DEFAULT_VIDEO_MAX_INPUT_BYTES.div_ceil(3) * 4 + 4);
        let huge_err = parse_video_url_value(
            &json!({"url": format!("data:video/mp4;base64,{huge_b64}")}),
            "messages[0].content[0].video_url",
        )
        .unwrap_err();
        assert_eq!(huge_err.status, 413);
        assert_eq!(huge_err.code, "request_too_large");
    }

    #[test]
    fn maps_every_video_decode_error_variant_to_expected_http_status() {
        let cases = [
            (
                video::VideoDecodeError::InputTooLarge {
                    limit_bytes: 64,
                    demand_bytes: 65,
                },
                413,
            ),
            (
                video::VideoDecodeError::UnsupportedFormat {
                    reason: "webm".into(),
                },
                415,
            ),
            (
                video::VideoDecodeError::MalformedContainer {
                    reason: "truncated moov".into(),
                },
                400,
            ),
            (video::VideoDecodeError::ZeroDuration, 400),
            (video::VideoDecodeError::NoVideoTrack, 400),
            (
                video::VideoDecodeError::DecompressionBomb {
                    metric: "duration * fps * pixels".into(),
                    limit: 1,
                    demand: 2,
                },
                400,
            ),
            (video::VideoDecodeError::TimedOut { timeout_ms: 1000 }, 504),
            (
                video::VideoDecodeError::HelperCrashed {
                    detail: "signal".into(),
                },
                500,
            ),
        ];
        for (err, expected_status) in cases {
            let api_err = map_video_decode_error("video", err);
            assert_eq!(api_err.status, expected_status);
        }
    }

    #[test]
    fn stored_png_encoder_produces_valid_crc_and_zlib_roundtrip_even_across_64k_blocks() {
        // 200x120 RGB24 = 72,000 bytes (> 65,535 stored DEFLATE block boundary).
        let (width, height) = (200u32, 120u32);
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for i in 0..(width * height) {
            rgb.push((i % 251) as u8);
            rgb.push(((i * 3) % 251) as u8);
            rgb.push(((i * 7) % 251) as u8);
        }
        let png = encode_rgb24_to_stored_png(width, height, &rgb).unwrap();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // Walk PNG chunks, verify every chunk CRC-32, extract IDAT zlib stream.
        let mut pos = 8usize;
        let mut idat = Vec::new();
        let mut saw_ihdr = false;
        let mut saw_iend = false;
        while pos < png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let chunk_type: [u8; 4] = png[pos + 4..pos + 8].try_into().unwrap();
            let data = &png[pos + 8..pos + 8 + len];
            let stored_crc =
                u32::from_be_bytes(png[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            assert_eq!(stored_crc, crc32_png(&chunk_type, data));
            match &chunk_type {
                b"IHDR" => {
                    saw_ihdr = true;
                    assert_eq!(u32::from_be_bytes(data[0..4].try_into().unwrap()), width);
                    assert_eq!(u32::from_be_bytes(data[4..8].try_into().unwrap()), height);
                    assert_eq!(&data[8..13], &[8, 2, 0, 0, 0]);
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => saw_iend = true,
                _ => {}
            }
            pos += 12 + len;
        }
        assert!(saw_ihdr && saw_iend);
        assert_eq!((u16::from(idat[0]) * 256 + u16::from(idat[1])) % 31, 0);

        // Inflate stored DEFLATE blocks and verify Adler-32 + exact pixel recovery.
        let mut zpos = 2usize;
        let mut inflated = Vec::new();
        loop {
            let hdr = idat[zpos];
            zpos += 1;
            let bfinal = hdr & 1;
            assert_eq!(hdr >> 1, 0, "must be stored DEFLATE block");
            let blen = u16::from_le_bytes(idat[zpos..zpos + 2].try_into().unwrap());
            let bnlen = u16::from_le_bytes(idat[zpos + 2..zpos + 4].try_into().unwrap());
            assert_eq!(blen, !bnlen);
            zpos += 4;
            inflated.extend_from_slice(&idat[zpos..zpos + usize::from(blen)]);
            zpos += usize::from(blen);
            if bfinal == 1 {
                break;
            }
        }
        let stored_adler = u32::from_be_bytes(idat[zpos..zpos + 4].try_into().unwrap());
        assert_eq!(zpos + 4, idat.len());
        assert_eq!(stored_adler, adler32(&inflated));

        let mut recovered = Vec::with_capacity(rgb.len());
        for scanline in inflated.chunks_exact((width * 3 + 1) as usize) {
            assert_eq!(scanline[0], 0);
            recovered.extend_from_slice(&scanline[1..]);
        }
        assert_eq!(recovered, rgb);
    }

    #[tokio::test]
    async fn bounded_generation_body_allows_trailing_video_past_max_body_and_rejects_non_video() {
        let max_body = 1024 * 1024;
        let max_video = 4 * 1024 * 1024;
        let leading_text = "x".repeat(max_body + 32_768);

        // 1. > 1 MiB leading text followed by trailing OpenAI `"video_url"` passes.
        let trailing_video_url = serde_json::to_vec(&json!({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": leading_text},
                    {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}
                ]
            }]
        }))
        .unwrap();
        assert!(trailing_video_url.len() > max_body);
        let max_image = DEFAULT_IMAGE_MAX_BODY_BYTES;
        let slots = tokio::sync::Semaphore::new(MAX_CONCURRENT_LARGE_VIDEO_BODIES);
        let ok_url = read_bounded_generation_body(
            &HeaderMap::new(),
            Body::from(trailing_video_url.clone()),
            max_body,
            max_image,
            max_video,
            &slots,
        )
        .await
        .expect("trailing video_url past 1 MiB must pass");
        assert_eq!(ok_url.len(), trailing_video_url.len());

        // 2. > 1 MiB leading text followed by trailing Anthropic `"video"` URL block passes.
        let trailing_anthropic_video = serde_json::to_vec(&json!({
            "model": "m",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": leading_text},
                    {"type": "video", "source": {"type": "url", "url": "https://example.com/clip.mov"}}
                ]
            }]
        }))
        .unwrap();
        assert!(trailing_anthropic_video.len() > max_body);
        let ok_anthropic = read_bounded_generation_body(
            &HeaderMap::new(),
            Body::from(trailing_anthropic_video.clone()),
            max_body,
            max_image,
            max_video,
            &slots,
        )
        .await
        .expect("trailing Anthropic video block past 1 MiB must pass");
        assert_eq!(ok_anthropic.len(), trailing_anthropic_video.len());

        // 3. > 1 MiB non-media payload is rejected with 413 naming max_body_bytes.
        let non_video = serde_json::to_vec(&json!({
            "model": "m",
            "messages": [{"role": "user", "content": leading_text}]
        }))
        .unwrap();
        assert!(non_video.len() > max_body);
        let err = read_bounded_generation_body(
            &HeaderMap::new(),
            Body::from(non_video),
            max_body,
            max_image,
            max_video,
            &slots,
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, 413);
        assert_eq!(err.code, "request_too_large");
        assert!(err.message.contains(&max_body.to_string()));

        // 4. Exhausted large-body concurrency semaphore returns 503 overloaded instead of
        //    amplifying memory across unbounded concurrent > max_body_bytes buffers.
        let zero_slots = tokio::sync::Semaphore::new(0);
        let overloaded = read_bounded_generation_body(
            &HeaderMap::new(),
            Body::from(trailing_video_url),
            max_body,
            max_image,
            max_video,
            &zero_slots,
        )
        .await
        .unwrap_err();
        assert_eq!(overloaded.status, 503);
        assert_eq!(overloaded.code, "overloaded");

        // 5. > 1 MiB image payload passes up to max_image_body_bytes and rejects above it.
        let big_image_payload = serde_json::to_vec(&json!({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", "A".repeat(1_200_000))}}
                ]
            }]
        }))
        .unwrap();
        assert!(big_image_payload.len() > max_body);
        let ok_img = read_bounded_generation_body(
            &HeaderMap::new(),
            Body::from(big_image_payload.clone()),
            max_body,
            max_image,
            max_video,
            &slots,
        )
        .await
        .expect(">1 MiB image_url body within max_image_body_bytes must pass");
        assert_eq!(ok_img.len(), big_image_payload.len());

        let tight_image_cap = 1_100_000;
        let err_img = read_bounded_generation_body(
            &HeaderMap::new(),
            Body::from(big_image_payload),
            max_body,
            tight_image_cap,
            max_video,
            &slots,
        )
        .await
        .unwrap_err();
        assert_eq!(err_img.status, 413);
        assert!(err_img.message.contains(&tight_image_cap.to_string()));
    }
}
