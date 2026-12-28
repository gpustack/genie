//! The HTTP surface: routing, handlers, and the streaming pipeline.
//!
//! The engine runs a burst of requests as one group, and the group shares
//! one device step, so the concurrency the server offers is the engine's
//! group limit rather than one request at a time. A request that arrives
//! when the engine's queue is full still gets a stable 503 error, because
//! the queue is bounded and the bound is the admission cap.
//! Streaming requests pipe the engine through a bounded channel: the
//! producer blocks when the client is slow, so memory stays bounded, and a
//! failed channel send proves the client went away, which sets the cancel
//! token for the engine to honor at its next token boundary.
//!
//! Raw engine deltas flow through the tool assembler before they reach a
//! sink: reasoning, prose, and native tool-call fragments become separate
//! response items, and every tool-output failure path is a named error
//! instead of a fabricated success.

use std::collections::VecDeque;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::multipart::MultipartRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Response, Sse};
use axum::routing::{get, post};
use axum::Router;
use tokio_stream::Stream;

use crate::anthropic::{self, AnthropicError, AnthropicSseState};
use crate::audio::{self, DEFAULT_AUDIO_MAX_BODY_BYTES};
use crate::engine::{
    AudioEngine, CancelToken, DecisionEngine, Engine, EngineError, EngineErrorKind, GenerateParams,
    Job, ModelKind, ModelRouter, Overloaded, RequestTokenEstimate, ResolveModelError,
    ResolvedModel, SingleModelRouter, SystemOneImageInput, SystemOneRequest, Usage,
};
use crate::error::ApiError;
use crate::parsers::{self, Assembler, OutEvent, ToolError};
use crate::protocol::{self, AssistantMessage, CompletionStop, ResolvedToolChoice};
use crate::responses::{self, ResponsesSseState};
use crate::systemone::{self, SystemOneError, SYSTEMONE_MAX_BODY_BYTES};
use crate::timing::{RequestTimer, TimedJob, Timings};
use crate::video_ingress::{
    self, PendingVideo, VideoDecodeFn, VideoPayloadSource, DEFAULT_IMAGE_MAX_BODY_BYTES,
    DEFAULT_VIDEO_MAX_BODY_BYTES, DEFAULT_VIDEO_MAX_INPUT_BYTES,
};
use crate::Limits;

/// Default SSE keep-alive comment interval during long prefills.
pub const DEFAULT_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// How many stream events may sit between the engine and a slow client.
///
/// The bound is what makes a stalled client harmless: the producer stops
/// pulling from the engine instead of caching an unbounded response.
const STREAM_BUFFER_EVENTS: usize = 16;

/// The server state shared by every connection.
pub struct Shared {
    /// Dynamic or static model catalog and wake router.
    pub router: Arc<dyn ModelRouter>,
    /// Maximum accepted HTTP request body size in bytes for plain-text requests.
    pub max_body_bytes: usize,
    /// Maximum accepted HTTP request body size in bytes for image-bearing
    /// generation requests (`32 MiB` default).
    pub max_image_body_bytes: usize,
    /// Maximum accepted HTTP request body size in bytes for video-bearing
    /// generation requests (`96 MiB` default).
    pub max_video_body_bytes: usize,
    /// Maximum accepted multipart audio upload body size in bytes (`/v1/audio/*`).
    pub max_audio_body_bytes: usize,
    /// Optional parser output-format override (used by single-model tests).
    output_format_override: Option<parsers::OutputFormat>,
    /// When `true`, reject remote image URLs that resolve to loopback, private,
    /// link-local, metadata, or other non-public IP addresses (`--no-private-image-urls`).
    block_private_image_urls: bool,
    /// When `true` (default), reject remote video URLs that resolve to loopback,
    /// private, link-local, metadata, or other non-public IP addresses.
    block_private_video_urls: bool,
    /// Video decoder function invoked for MP4/QuickTime `video_url` payloads
    /// (defaults to out-of-process [`video::decode_video_isolated`]).
    video_decoder: VideoDecodeFn,
    /// Concurrency limiter for `> max_body_bytes` generation request buffers.
    large_video_body_slots: Arc<tokio::sync::Semaphore>,
    /// Set once shutdown starts; handlers stop admitting work and the
    /// producer stops pulling.
    pub shutdown: AtomicBool,
    /// Cancel tokens of every running generation, so shutdown can cancel
    /// them all.
    pub active: Mutex<Vec<CancelToken>>,
    /// Keep-alive comment interval in microseconds (default 15 s).
    keep_alive_us: AtomicU64,
}

impl Shared {
    pub fn new(engine: Arc<dyn Engine>, model_id: String, limits: Limits) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        let output_format = engine.output_format();
        let router: Arc<dyn ModelRouter> = Arc::new(SingleModelRouter::new(
            engine,
            model_id,
            created,
            limits,
            output_format,
        ));
        Self::with_router(router, limits.max_body_bytes)
            .with_max_audio_body_bytes(limits.max_audio_body_bytes)
    }

    /// Construct shared HTTP state backed by a single [`DecisionEngine`].
    pub fn new_decision(engine: Arc<dyn DecisionEngine>, model_id: String, limits: Limits) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        let router: Arc<dyn ModelRouter> = Arc::new(SingleModelRouter::new_decision(
            engine, model_id, created, limits,
        ));
        Self::with_router(router, limits.max_body_bytes)
            .with_max_audio_body_bytes(limits.max_audio_body_bytes)
    }

    /// Construct shared HTTP state backed by a single [`AudioEngine`].
    pub fn new_audio(engine: Arc<dyn AudioEngine>, model_id: String, limits: Limits) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        let router: Arc<dyn ModelRouter> = Arc::new(SingleModelRouter::new_audio(
            engine, model_id, created, limits,
        ));
        Self::with_router(router, limits.max_body_bytes)
            .with_max_audio_body_bytes(limits.max_audio_body_bytes)
    }

    /// Construct shared HTTP state backed by a dynamic multi-model [`ModelRouter`].
    pub fn with_router(router: Arc<dyn ModelRouter>, max_body_bytes: usize) -> Self {
        Self {
            router,
            max_body_bytes,
            max_image_body_bytes: DEFAULT_IMAGE_MAX_BODY_BYTES,
            max_video_body_bytes: DEFAULT_VIDEO_MAX_BODY_BYTES,
            max_audio_body_bytes: DEFAULT_AUDIO_MAX_BODY_BYTES,
            output_format_override: None,
            block_private_image_urls: false,
            block_private_video_urls: true,
            video_decoder: video_ingress::default_video_decoder(),
            large_video_body_slots: Arc::new(tokio::sync::Semaphore::new(
                video_ingress::MAX_CONCURRENT_LARGE_VIDEO_BODIES,
            )),
            shutdown: AtomicBool::new(false),
            active: Mutex::new(Vec::new()),
            keep_alive_us: AtomicU64::new(DEFAULT_KEEP_ALIVE_INTERVAL.as_micros() as u64),
        }
    }

    /// Override the maximum accepted body size for image-bearing generation requests.
    pub fn with_max_image_body_bytes(mut self, max_image_body_bytes: usize) -> Self {
        self.max_image_body_bytes = max_image_body_bytes;
        self
    }

    /// Override the maximum accepted body size for video-bearing generation requests.
    pub fn with_max_video_body_bytes(mut self, max_video_body_bytes: usize) -> Self {
        self.max_video_body_bytes = max_video_body_bytes;
        self
    }

    /// Override the maximum accepted multipart body size for `/v1/audio/*`.
    pub fn with_max_audio_body_bytes(mut self, max_audio_body_bytes: usize) -> Self {
        self.max_audio_body_bytes = max_audio_body_bytes;
        self
    }

    /// Reject remote `http(s)://` image URLs resolving to non-public IPs.
    pub fn with_block_private_image_urls(mut self, block: bool) -> Self {
        self.block_private_image_urls = block;
        self
    }

    /// Whether remote `http(s)://` image URLs resolving to non-public IPs are blocked.
    pub fn blocks_private_image_urls(&self) -> bool {
        self.block_private_image_urls
    }

    /// Configure whether remote `http(s)://` video URLs resolving to non-public
    /// IPs are blocked (enabled by default).
    pub fn with_block_private_video_urls(mut self, block: bool) -> Self {
        self.block_private_video_urls = block;
        self
    }

    /// Whether remote `http(s)://` video URLs resolving to non-public IPs are blocked.
    pub fn blocks_private_video_urls(&self) -> bool {
        self.block_private_video_urls
    }

    /// Override the video decoder used for MP4/QuickTime `video_url` inputs
    /// (defaults to out-of-process [`video::decode_video_isolated`]).
    pub fn with_video_decoder(mut self, decoder: VideoDecodeFn) -> Self {
        self.video_decoder = decoder;
        self
    }

    /// Override the native output parser format (for tests or custom adapters).
    pub fn with_output_format(mut self, output_format: parsers::OutputFormat) -> Self {
        self.output_format_override = Some(output_format);
        self
    }

    /// Configure the SSE keep-alive interval (for tests or custom deployments).
    pub fn with_keep_alive_interval(self, interval: Duration) -> Self {
        self.set_keep_alive_interval(interval);
        self
    }

    /// Update the SSE keep-alive interval.
    pub fn set_keep_alive_interval(&self, interval: Duration) {
        let micros = u64::try_from(interval.as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        self.keep_alive_us.store(micros, Ordering::Relaxed);
    }

    /// Configured SSE keep-alive interval.
    pub fn keep_alive_interval(&self) -> Duration {
        Duration::from_micros(self.keep_alive_us.load(Ordering::Relaxed))
    }

    fn effective_output_format(
        &self,
        model_format: parsers::OutputFormat,
    ) -> parsers::OutputFormat {
        self.output_format_override.unwrap_or(model_format)
    }
}

/// The router for the text API.
pub fn router(shared: Arc<Shared>) -> Router {
    let max_body_bytes = shared.max_body_bytes;
    let max_audio_body_bytes = shared.max_audio_body_bytes;
    let systemone_max_body_bytes = max_body_bytes.max(SYSTEMONE_MAX_BODY_BYTES);
    Router::new()
        .route(
            "/v1/models",
            get(models).fallback(models_method_not_allowed),
        )
        .route(
            "/v1/models/{model_id}",
            get(model_by_id).fallback(models_method_not_allowed),
        )
        .route(
            "/v1/chat/completions",
            post(chat)
                .fallback(chat_method_not_allowed)
                .layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/messages",
            post(messages)
                .fallback(messages_method_not_allowed)
                .layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens)
                .fallback(messages_method_not_allowed)
                .layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/responses",
            post(responses_handler)
                .fallback(chat_method_not_allowed)
                .layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/v1/systemone",
            post(systemone_handler)
                .fallback(systemone_method_not_allowed)
                .layer(DefaultBodyLimit::max(systemone_max_body_bytes)),
        )
        .route(
            "/v1/audio/transcriptions",
            post(audio_transcriptions_handler)
                .fallback(audio_method_not_allowed)
                .layer(DefaultBodyLimit::max(max_audio_body_bytes)),
        )
        .route(
            "/v1/audio/alignments",
            post(audio_alignments_handler)
                .fallback(audio_method_not_allowed)
                .layer(DefaultBodyLimit::max(max_audio_body_bytes)),
        )
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(middleware::from_fn(
            move |req: Request, next: Next| async move {
                let path = req.uri().path();
                let is_anthropic = path.starts_with("/v1/messages");
                let is_systemone = path == "/v1/systemone";
                let is_audio = path == "/v1/audio/transcriptions" || path == "/v1/audio/alignments";
                if is_audio {
                    if let Some(content_length) = req
                        .headers()
                        .get(header::CONTENT_LENGTH)
                        .and_then(|value| value.to_str().ok())
                        .and_then(|text| text.trim().parse::<u64>().ok())
                    {
                        if content_length > max_audio_body_bytes as u64 {
                            return error_response(&ApiError::body_too_large(max_audio_body_bytes));
                        }
                    }
                }
                let response = next.run(req).await;
                let already_json = response
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .map(|text| {
                        text.split(';')
                            .next()
                            .unwrap_or("")
                            .trim()
                            .eq_ignore_ascii_case("application/json")
                    })
                    .unwrap_or(false);
                if response.status() == StatusCode::PAYLOAD_TOO_LARGE && !already_json {
                    if is_audio {
                        error_response(&ApiError::body_too_large(max_audio_body_bytes))
                    } else if is_systemone {
                        SystemOneError::body_too_large(systemone_max_body_bytes).into_response()
                    } else {
                        let err = ApiError::body_too_large(max_body_bytes);
                        if is_anthropic {
                            AnthropicError::from_api_error(&err).into_response()
                        } else {
                            error_response(&err)
                        }
                    }
                } else {
                    response
                }
            },
        ))
        .with_state(shared)
}

/// Default expected output tokens when the request omits `max_tokens`.
const DEFAULT_ESTIMATED_DECODE_TOKENS: usize = 256;
/// Upper clip on estimated expected decode tokens (mirrors SGLang's decode
/// budget clipping so a huge ceiling like `max_tokens: 32768` does not distort
/// multi-model queue scoring).
const MAX_ESTIMATED_DECODE_TOKENS: usize = 1024;
/// Approximate fixed JSON envelope bytes subtracted before estimating prompt tokens.
const JSON_ENVELOPE_FLOOR_BYTES: usize = 48;
/// Sentinel model name passed only to fallback protocol parsers when `"model"`
/// is missing or non-string so malformed bodies produce exact 400 validation errors
/// without ever matching a real or empty model string.
const UNMATCHED_MODEL_SENTINEL: &str = "\0__genie_unmatched_model__";

enum PeekModelValue {
    Str(String),
    NonString,
}

impl<'de> serde::Deserialize<'de> for PeekModelValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = PeekModelValue;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(PeekModelValue::Str(v.to_string()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(PeekModelValue::Str(v))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(PeekModelValue::NonString)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(PeekModelValue::NonString)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(PeekModelValue::NonString)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(PeekModelValue::NonString)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(PeekModelValue::NonString)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(PeekModelValue::NonString)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(PeekModelValue::NonString)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(PeekModelValue::NonString)
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct PeekOptUsize(Option<usize>);

impl<'de> serde::Deserialize<'de> for PeekOptUsize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = PeekOptUsize;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(usize::try_from(v).ok()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(usize::try_from(v).ok()))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(None))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(PeekOptUsize(None))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(PeekOptUsize(None))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(PeekOptUsize(None))
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct RequestPeek {
    model: Option<PeekModelValue>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    max_output_tokens: Option<usize>,
}

impl<'de> serde::Deserialize<'de> for RequestPeek {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = RequestPeek;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = RequestPeek {
                    model: None,
                    max_tokens: None,
                    max_completion_tokens: None,
                    max_output_tokens: None,
                };
                // Last-key-wins semantics match `serde_json::Value` on duplicate JSON keys.
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "model" => {
                            out.model = Some(map.next_value::<PeekModelValue>()?);
                        }
                        "max_tokens" => {
                            out.max_tokens = map.next_value::<PeekOptUsize>()?.0;
                        }
                        "max_completion_tokens" => {
                            out.max_completion_tokens = map.next_value::<PeekOptUsize>()?.0;
                        }
                        "max_output_tokens" => {
                            out.max_output_tokens = map.next_value::<PeekOptUsize>()?.0;
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_map(V)
    }
}

struct PeekedRequest {
    model: String,
    explicit_decode_tokens: Option<usize>,
}

/// Peek the top-level `"model"` string and optional decode budget in a single
/// streaming zero-DOM pass (never allocates a full `Value` tree for 128K-token
/// prompts, honors last-key-wins on duplicate keys, and preserves exact 400/404
/// protocol errors on malformed or missing-model bodies).
fn peek_requested_model(body: &[u8]) -> Option<PeekedRequest> {
    let peek: RequestPeek = serde_json::from_slice(body).ok()?;
    let PeekModelValue::Str(model) = peek.model? else {
        return None;
    };
    let explicit_decode_tokens = peek
        .max_completion_tokens
        .or(peek.max_output_tokens)
        .or(peek.max_tokens);
    Some(PeekedRequest {
        model,
        explicit_decode_tokens,
    })
}

/// Estimate prefill and decode token counts directly from raw UTF-8 request bytes
/// without loading a sleeping model's tokenizer or re-parsing JSON.
///
/// Only called when `try_acquire_loaded` returns `None` (cold wake or contended
/// multi-model scheduling), adding zero work to the hot single-model fast path.
fn estimate_request_tokens(
    body: &[u8],
    explicit_decode_tokens: Option<usize>,
) -> RequestTokenEstimate {
    let payload_bytes = body.len().saturating_sub(JSON_ENVELOPE_FLOOR_BYTES);
    // Sample up to 64 KiB for ASCII vs non-ASCII byte ratio so even 1 MiB bodies
    // finish in single-digit microseconds.
    let sample = if body.len() > 65_536 {
        &body[..65_536]
    } else {
        body
    };
    let sample_non_ascii = sample.iter().filter(|&&b| b >= 0x80).count();
    let non_ascii_bytes = if sample.is_empty() {
        0
    } else {
        (payload_bytes as u128 * sample_non_ascii as u128 / sample.len() as u128) as usize
    };
    let ascii_bytes = payload_bytes.saturating_sub(non_ascii_bytes);
    // ASCII prose + JSON structure averages ~4 bytes/token; CJK UTF-8 averages
    // ~2 bytes/token (3-byte codepoints at ~1.5 tokens/char).
    let prefill_tokens = (ascii_bytes / 4).saturating_add(non_ascii_bytes / 2).max(1);

    let decode_tokens = explicit_decode_tokens
        .map(|n| n.clamp(1, MAX_ESTIMATED_DECODE_TOKENS))
        .unwrap_or(DEFAULT_ESTIMATED_DECODE_TOKENS);

    RequestTokenEstimate {
        prefill_tokens,
        decode_tokens,
    }
}

/// Drop guard that registers a wake/queue cancel token in `shared.active` so
/// both HTTP client disconnect and server `SIGTERM` shutdown cancel blocked
/// wakes immediately instead of stalling teardown or loading new models.
struct WakeCancelGuard {
    shared: Arc<Shared>,
    cancel: CancelToken,
    armed: bool,
}

impl WakeCancelGuard {
    fn register(shared: Arc<Shared>, cancel: CancelToken) -> Result<Self, ApiError> {
        if let Ok(mut active) = shared.active.lock() {
            active.push(Arc::clone(&cancel));
        }
        let guard = Self {
            shared,
            cancel,
            armed: true,
        };
        if guard.shared.shutdown.load(Ordering::SeqCst) {
            return Err(ApiError::shutting_down());
        }
        Ok(guard)
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WakeCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::SeqCst);
        }
        if let Ok(mut active) = self.shared.active.lock() {
            active.retain(|token| !Arc::ptr_eq(token, &self.cancel));
        }
    }
}

fn model_kind_mismatch_error(model_id: &str, actual: ModelKind, expected: ModelKind) -> ApiError {
    let supported = match actual {
        ModelKind::Generation => "/v1/chat/completions, /v1/responses, or /v1/messages",
        ModelKind::Decision => "/v1/systemone",
        ModelKind::Transcription => "/v1/audio/transcriptions or /v1/audio/alignments",
    };
    ApiError::invalid_value(
        "model",
        format!(
            "Model '{model_id}' has kind '{actual}' and does not support '{expected}' requests; use {supported}"
        ),
    )
}

fn map_resolve_error(shared: &Shared, err: ResolveModelError) -> ApiError {
    match err {
        ResolveModelError::NotFound(name) => ApiError::model_not_found(&name),
        ResolveModelError::KindMismatch {
            model,
            actual,
            expected,
        } => model_kind_mismatch_error(&model, actual, expected),
        ResolveModelError::Overloaded(detail) => {
            if shared.shutdown.load(Ordering::SeqCst) {
                ApiError::shutting_down()
            } else {
                ApiError::overloaded_with_detail(detail)
            }
        }
        ResolveModelError::ShuttingDown => ApiError::shutting_down(),
        ResolveModelError::Internal(detail) => ApiError::internal(detail),
    }
}

async fn acquire_model_async(
    shared: &Arc<Shared>,
    model_id: &str,
    expected_kind: ModelKind,
    estimate_fn: impl FnOnce() -> RequestTokenEstimate,
) -> Result<ResolvedModel, ApiError> {
    // Pre-wake kind validation: check attached model metadata BEFORE waking
    // any sleeping model so endpoint/kind mismatches fail fast with 400.
    let Some(entry) = shared.router.lookup_model(model_id) else {
        return Err(ApiError::model_not_found(model_id));
    };
    if entry.kind_verified && entry.kind != expected_kind {
        return Err(model_kind_mismatch_error(
            &entry.id,
            entry.kind,
            expected_kind,
        ));
    }
    // Zero-hop fast path when the requested model is already loaded and uncontended.
    if let Some(fast) = shared.router.try_acquire_loaded(model_id) {
        let resolved = fast.map_err(|err| map_resolve_error(shared, err))?;
        if resolved.kind() != expected_kind {
            return Err(model_kind_mismatch_error(
                &resolved.id,
                resolved.kind(),
                expected_kind,
            ));
        }
        return Ok(resolved);
    }
    let estimate = estimate_fn();
    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let mut wake_guard = WakeCancelGuard::register(Arc::clone(shared), Arc::clone(&cancel))?;
    let router = Arc::clone(&shared.router);
    let requested_model = model_id.to_string();
    let acquired = tokio::task::spawn_blocking(move || {
        router.acquire_model(&requested_model, estimate, cancel)
    })
    .await
    .map_err(|err| ApiError::internal(format!("model wake task failed: {err}")))?;
    wake_guard.disarm();
    let resolved = acquired.map_err(|err| map_resolve_error(shared, err))?;
    if resolved.kind() != expected_kind {
        return Err(model_kind_mismatch_error(
            &resolved.id,
            resolved.kind(),
            expected_kind,
        ));
    }
    Ok(resolved)
}

async fn models(State(shared): State<Arc<Shared>>) -> Response {
    let entries = shared.router.list_models();
    let body = protocol::models_list_json(&entries);
    json_response(StatusCode::OK, body)
}

async fn model_by_id(
    State(shared): State<Arc<Shared>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let Some(entry) = shared.router.lookup_model(&model_id) else {
        let err = ApiError::model_not_found(&model_id);
        return if headers.contains_key("anthropic-version") {
            AnthropicError::from_api_error(&err).into_response()
        } else {
            error_response(&err)
        };
    };
    let body = protocol::model_entry_json(&entry);
    json_response(StatusCode::OK, body)
}

fn request_starts_in_thinking(
    output_format: parsers::OutputFormat,
    params: &GenerateParams,
) -> bool {
    output_format
        .request_starts_in_thinking(params.enable_thinking, params.reasoning_effort.as_deref())
}

fn enforce_generation_body_limit<'a>(
    shared: &Shared,
    body_len: usize,
    contents: impl IntoIterator<Item = &'a crate::engine::Content>,
    pending_videos: &[video_ingress::PendingVideo],
) -> Result<(), ApiError> {
    let has_images = contents.into_iter().any(|content| {
        content.parts().iter().any(|part| {
            matches!(
                part,
                crate::engine::ContentPart::Visual(v) if v.kind == crate::engine::VisualKind::Image
            )
        })
    });
    video_ingress::enforce_parsed_generation_body_limit(
        body_len,
        shared.max_body_bytes,
        shared.max_image_body_bytes,
        shared.max_video_body_bytes,
        !pending_videos.is_empty(),
        has_images,
    )
}

async fn chat(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Body) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return error_response(&ApiError::shutting_down());
    }
    let body = match video_ingress::read_bounded_generation_body(
        &headers,
        body,
        shared.max_body_bytes,
        shared.max_image_body_bytes,
        shared.max_video_body_bytes,
        &shared.large_video_body_slots,
    )
    .await
    {
        Ok(body) => body,
        Err(error) => return error_response(&error),
    };
    let Some(peeked) = peek_requested_model(&body) else {
        if body.len() > shared.max_body_bytes {
            return error_response(&ApiError::body_too_large(shared.max_body_bytes));
        }
        let err = match protocol::parse_chat_request_for_format(
            &body,
            UNMATCHED_MODEL_SENTINEL,
            &Limits::default(),
            parsers::OutputFormat::QwenXml,
        ) {
            Err(err) => err,
            Ok(_) => ApiError::model_not_found(""),
        };
        return error_response(&err);
    };
    let resolved = match acquire_model_async(&shared, &peeked.model, ModelKind::Generation, || {
        estimate_request_tokens(&body, peeked.explicit_decode_tokens)
    })
    .await
    {
        Ok(resolved) => resolved,
        Err(error) => return error_response(&error),
    };
    let output_format = shared.effective_output_format(resolved.output_format);
    let mut request = match protocol::parse_chat_request_for_format(
        &body,
        &resolved.id,
        &resolved.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error_response(&error),
    };
    if let Err(error) = enforce_generation_body_limit(
        &shared,
        body.len(),
        request.messages.iter().map(|msg| &msg.content),
        &request.pending_videos,
    ) {
        return error_response(&error);
    }
    let pending_videos = std::mem::take(&mut request.pending_videos);
    let wants_stream = request.stream;
    let include_usage = request
        .stream_options
        .and_then(|opts| opts.include_usage)
        .unwrap_or(true);
    let declared_tools = declared_tools_for_choice(&request.tools, &request.tool_choice);
    let choice = request.tool_choice.clone();
    let params = request.into_generate();
    // The template treats an unset thinking switch as enabled, and its
    // generation prompt then opens `<think>` / `<think:opensource>` — so the
    // output starts in reasoning when neither `enable_thinking` nor
    // `reasoning_effort` explicitly disables thinking.
    let starts_in_thinking = request_starts_in_thinking(output_format, &params);
    let model_id = resolved.id;
    let created = resolved.created;
    let engine = match resolved.runtime.into_generation() {
        Ok(engine) => engine,
        Err(other) => {
            return error_response(&model_kind_mismatch_error(
                &model_id,
                other.kind(),
                ModelKind::Generation,
            ));
        }
    };

    let (receiver, cancel) = match start_generation(
        &shared,
        engine,
        output_format,
        resolved.lease,
        params,
        pending_videos,
        declared_tools,
        choice,
        starts_in_thinking,
        wants_stream,
    )
    .await
    {
        Ok(started) => started,
        Err(error) => return error.into_chat_response(),
    };

    let render = Render {
        id: completion_id(),
        created,
        model: model_id,
    };
    let keep_alive = shared.keep_alive_interval();

    if wants_stream {
        chat_streaming_response(receiver, render, include_usage, cancel, keep_alive)
    } else {
        chat_collected_response(receiver, render).await
    }
}

async fn messages(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Body) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return AnthropicError::from_api_error(&ApiError::shutting_down()).into_response();
    }
    let body = match video_ingress::read_bounded_generation_body(
        &headers,
        body,
        shared.max_body_bytes,
        shared.max_image_body_bytes,
        shared.max_video_body_bytes,
        &shared.large_video_body_slots,
    )
    .await
    {
        Ok(body) => body,
        Err(error) => return AnthropicError::from_api_error(&error).into_response(),
    };
    let Some(peeked) = peek_requested_model(&body) else {
        if body.len() > shared.max_body_bytes {
            return AnthropicError::from_api_error(&ApiError::body_too_large(
                shared.max_body_bytes,
            ))
            .into_response();
        }
        let err = match anthropic::parse_messages_request_for_format(
            &body,
            UNMATCHED_MODEL_SENTINEL,
            &Limits::default(),
            parsers::OutputFormat::QwenXml,
        ) {
            Err(err) => err,
            Ok(_) => AnthropicError::from_api_error(&ApiError::model_not_found("")),
        };
        return err.into_response();
    };
    let resolved = match acquire_model_async(&shared, &peeked.model, ModelKind::Generation, || {
        estimate_request_tokens(&body, peeked.explicit_decode_tokens)
    })
    .await
    {
        Ok(resolved) => resolved,
        Err(error) => return AnthropicError::from_api_error(&error).into_response(),
    };
    let output_format = shared.effective_output_format(resolved.output_format);
    let mut request = match anthropic::parse_messages_request_for_format(
        &body,
        &resolved.id,
        &resolved.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    if let Err(error) = enforce_generation_body_limit(
        &shared,
        body.len(),
        request.messages.iter().map(|msg| &msg.content),
        &request.pending_videos,
    ) {
        return AnthropicError::from_api_error(&error).into_response();
    }
    let pending_videos = std::mem::take(&mut request.pending_videos);
    let wants_stream = request.stream;
    let estimated_input_tokens = request.estimated_input_tokens;
    let declared_tools = declared_tools_for_choice(&request.tools, &request.tool_choice);
    let choice = request.tool_choice.clone();
    let params = request.into_generate();
    let starts_in_thinking = request_starts_in_thinking(output_format, &params);
    let model = resolved.id;
    let engine = match resolved.runtime.into_generation() {
        Ok(engine) => engine,
        Err(other) => {
            return AnthropicError::from_api_error(&model_kind_mismatch_error(
                &model,
                other.kind(),
                ModelKind::Generation,
            ))
            .into_response();
        }
    };

    let (receiver, cancel) = match start_generation(
        &shared,
        engine,
        output_format,
        resolved.lease,
        params,
        pending_videos,
        declared_tools,
        choice,
        starts_in_thinking,
        wants_stream,
    )
    .await
    {
        Ok(started) => started,
        Err(error) => return error.into_messages_response(),
    };

    let id = anthropic::message_id();
    let keep_alive = shared.keep_alive_interval();

    if wants_stream {
        let state = AnthropicSseState::new(id, model, estimated_input_tokens);
        sse_keep_alive_response(SseAdapter::new(receiver, state), cancel, keep_alive)
    } else {
        match collect_stream_items(receiver).await {
            Ok((message, stop, usage, _timings)) => json_response(
                StatusCode::OK,
                anthropic::message_json(&id, &model, &message, stop, &usage),
            ),
            Err(CollectedFailure::Failed {
                kind,
                code,
                message,
            }) => anthropic::failure_to_anthropic_error(kind, code, message).into_response(),
            Err(CollectedFailure::Shutdown) => {
                AnthropicError::from_api_error(&ApiError::shutting_down()).into_response()
            }
            Err(CollectedFailure::UnexpectedEnd) => AnthropicError::from_api_error(
                &ApiError::internal("the engine stream ended unexpectedly".to_string()),
            )
            .into_response(),
        }
    }
}

async fn count_tokens(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return AnthropicError::from_api_error(&ApiError::shutting_down()).into_response();
    }
    let body = match video_ingress::read_bounded_generation_body(
        &headers,
        body,
        shared.max_body_bytes,
        shared.max_image_body_bytes,
        shared.max_video_body_bytes,
        &shared.large_video_body_slots,
    )
    .await
    {
        Ok(body) => body,
        Err(error) => return AnthropicError::from_api_error(&error).into_response(),
    };
    let Some(peeked) = peek_requested_model(&body) else {
        if body.len() > shared.max_body_bytes {
            return AnthropicError::from_api_error(&ApiError::body_too_large(
                shared.max_body_bytes,
            ))
            .into_response();
        }
        let err = match anthropic::parse_count_tokens_request(
            &body,
            UNMATCHED_MODEL_SENTINEL,
            &Limits::default(),
        ) {
            Err(err) => err,
            Ok(_) => AnthropicError::from_api_error(&ApiError::model_not_found("")),
        };
        return err.into_response();
    };
    let Some(entry) = shared.router.lookup_model(&peeked.model) else {
        let err = ApiError::model_not_found(&peeked.model);
        return AnthropicError::from_api_error(&err).into_response();
    };
    if entry.kind != ModelKind::Generation {
        return AnthropicError::from_api_error(&model_kind_mismatch_error(
            &entry.id,
            entry.kind,
            ModelKind::Generation,
        ))
        .into_response();
    }
    let output_format = shared.effective_output_format(entry.output_format);
    let request = match anthropic::parse_count_tokens_request_for_format(
        &body,
        &entry.id,
        &entry.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    if let Err(error) = enforce_generation_body_limit(
        &shared,
        body.len(),
        request.messages.iter().map(|msg| &msg.content),
        &request.pending_videos,
    ) {
        return AnthropicError::from_api_error(&error).into_response();
    }
    json_response(
        StatusCode::OK,
        serde_json::json!({ "input_tokens": request.estimated_input_tokens }).to_string(),
    )
}

async fn responses_handler(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return error_response(&ApiError::shutting_down());
    }
    let body = match video_ingress::read_bounded_generation_body(
        &headers,
        body,
        shared.max_body_bytes,
        shared.max_image_body_bytes,
        shared.max_video_body_bytes,
        &shared.large_video_body_slots,
    )
    .await
    {
        Ok(body) => body,
        Err(error) => return error_response(&error),
    };
    let Some(peeked) = peek_requested_model(&body) else {
        if body.len() > shared.max_body_bytes {
            return error_response(&ApiError::body_too_large(shared.max_body_bytes));
        }
        let err = match responses::parse_responses_request_for_format(
            &body,
            UNMATCHED_MODEL_SENTINEL,
            &Limits::default(),
            parsers::OutputFormat::QwenXml,
        ) {
            Err(err) => err,
            Ok(_) => ApiError::model_not_found(""),
        };
        return error_response(&err);
    };
    let resolved = match acquire_model_async(&shared, &peeked.model, ModelKind::Generation, || {
        estimate_request_tokens(&body, peeked.explicit_decode_tokens)
    })
    .await
    {
        Ok(resolved) => resolved,
        Err(error) => return error_response(&error),
    };
    let output_format = shared.effective_output_format(resolved.output_format);
    let mut request = match responses::parse_responses_request_for_format(
        &body,
        &resolved.id,
        &resolved.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error_response(&error),
    };
    if let Err(error) = enforce_generation_body_limit(
        &shared,
        body.len(),
        request.messages.iter().map(|msg| &msg.content),
        &request.pending_videos,
    ) {
        return error_response(&error);
    }
    let pending_videos = std::mem::take(&mut request.pending_videos);
    let wants_stream = request.stream;
    let declared_tools = declared_tools_for_choice(&request.tools, &request.tool_choice);
    let tool_namespaces = request.tool_namespaces.clone();
    let choice = request.tool_choice.clone();
    let params = request.into_generate();
    let starts_in_thinking = request_starts_in_thinking(output_format, &params);
    let created_at = resolved.created;
    let model = resolved.id;
    let engine = match resolved.runtime.into_generation() {
        Ok(engine) => engine,
        Err(other) => {
            return error_response(&model_kind_mismatch_error(
                &model,
                other.kind(),
                ModelKind::Generation,
            ));
        }
    };

    let (receiver, cancel) = match start_generation(
        &shared,
        engine,
        output_format,
        resolved.lease,
        params,
        pending_videos,
        declared_tools,
        choice,
        starts_in_thinking,
        wants_stream,
    )
    .await
    {
        Ok(started) => started,
        Err(error) => return error.into_responses_response(),
    };

    let id = responses::response_id();
    let keep_alive = shared.keep_alive_interval();

    if wants_stream {
        let state = ResponsesSseState::with_namespaces(id, created_at, model, tool_namespaces);
        sse_keep_alive_response(SseAdapter::new(receiver, state), cancel, keep_alive)
    } else {
        match collect_stream_items(receiver).await {
            Ok((message, stop, usage, _timings)) => json_response(
                StatusCode::OK,
                responses::response_json_with_namespaces(
                    &id,
                    created_at,
                    &model,
                    &message,
                    stop,
                    &usage,
                    &tool_namespaces,
                ),
            ),
            Err(CollectedFailure::Failed {
                kind,
                code,
                message,
            }) => error_response(&responses::failure_to_api_error(kind, code, message)),
            Err(CollectedFailure::Shutdown) => error_response(&ApiError::shutting_down()),
            Err(CollectedFailure::UnexpectedEnd) => error_response(&ApiError::internal(
                "the engine stream ended unexpectedly".to_string(),
            )),
        }
    }
}

async fn systemone_handler(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return SystemOneError::service_unavailable("The server is shutting down.").into_response();
    }
    if let Err(error) = systemone::validate_content_type(&headers) {
        return error.into_response();
    }
    let mut request = match systemone::parse_systemone_request(&body) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    // Pre-wake model & kind validation BEFORE fetching remote image URLs or
    // waking any sleeping model.
    let Some(entry) = shared.router.lookup_model(&request.model) else {
        return SystemOneError::from_api_error(&ApiError::model_not_found(&request.model))
            .into_response();
    };
    if entry.kind_verified && entry.kind != ModelKind::Decision {
        return SystemOneError::from_api_error(&model_kind_mismatch_error(
            &entry.id,
            entry.kind,
            ModelKind::Decision,
        ))
        .into_response();
    }
    // Estimate input tokens from the original wire body BEFORE inlining remote
    // image URLs so fetched image bytes are not subtracted from `body.len()`.
    // Bounded URL validation/fetching also runs intentionally before waking so
    // malformed URLs fail fast with 400 without triggering a GPU wake or
    // multi-GB uncached HF snapshot download.
    let estimated_tokens = systemone::estimate_systemone_tokens(&body, &request);
    if let Err(error) = resolve_systemone_image_references(
        &mut request,
        shared.blocks_private_image_urls(),
        entry.limits.max_images,
    )
    .await
    {
        return error.into_response();
    }
    let resolved =
        match acquire_model_async(&shared, &request.model, ModelKind::Decision, move || {
            estimated_tokens
        })
        .await
        {
            Ok(resolved) => resolved,
            Err(error) => return SystemOneError::from_api_error(&error).into_response(),
        };
    let model_id = resolved.id;
    let decision_engine = match resolved.runtime.into_decision() {
        Ok(engine) => engine,
        Err(other) => {
            return SystemOneError::from_api_error(&model_kind_mismatch_error(
                &model_id,
                other.kind(),
                ModelKind::Decision,
            ))
            .into_response();
        }
    };

    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = match WakeCancelGuard::register(Arc::clone(&shared), Arc::clone(&cancel))
    {
        Ok(guard) => guard,
        Err(error) => return SystemOneError::from_api_error(&error).into_response(),
    };
    let lease = resolved.lease;
    let outcome = tokio::task::spawn_blocking(move || {
        let _lease = lease;
        decision_engine.decide(request, cancel)
    })
    .await;
    cancel_guard.disarm();

    match outcome {
        Ok(Ok(mut response)) => {
            if response.model.is_empty() {
                response.model = model_id;
            }
            response.usage.output_tokens = 0;
            json_response(StatusCode::OK, systemone::response_json(&response))
        }
        Ok(Err(engine_err)) => {
            let shutting_down = shared.shutdown.load(Ordering::SeqCst);
            systemone::failure_to_systemone_error(engine_err, shutting_down).into_response()
        }
        Err(join_err) => {
            SystemOneError::internal(format!("the decision engine task failed: {join_err}"))
                .into_response()
        }
    }
}

enum SystemOneImageSlot {
    Asset(usize),
    Image(usize),
}

/// Aggregate wall-clock budget across all remote image URL fetches in one
/// `/v1/systemone` request.
const SYSTEMONE_URL_FETCH_DEADLINE: Duration = Duration::from_secs(30);

async fn resolve_systemone_image_references(
    request: &mut SystemOneRequest,
    block_private_image_urls: bool,
    max_images: usize,
) -> Result<(), SystemOneError> {
    let mut refs: Vec<(SystemOneImageSlot, String, String)> = Vec::new();
    for (idx, asset) in request.assets.iter().enumerate() {
        if let SystemOneImageInput::Url(url) = &asset.image {
            refs.push((
                SystemOneImageSlot::Asset(idx),
                format!("assets.{}", asset.key),
                url.clone(),
            ));
        }
    }
    for (idx, image) in request.images.iter().enumerate() {
        if let SystemOneImageInput::Url(url) = image {
            refs.push((
                SystemOneImageSlot::Image(idx),
                format!("images[{idx}]"),
                url.clone(),
            ));
        }
    }
    if refs.len() > max_images {
        return Err(SystemOneError::bad_request(format!(
            "too many remote image URLs ({}); at most {max_images} per request",
            refs.len()
        )));
    }
    let total_images = request.assets.len().saturating_add(request.images.len());
    if total_images > max_images {
        return Err(SystemOneError::bad_request(format!(
            "too many images ({total_images}); at most {max_images} per request"
        )));
    }
    if refs.is_empty() {
        return Ok(());
    }

    let fetched = tokio::task::spawn_blocking(move || {
        let deadline = Instant::now() + SYSTEMONE_URL_FETCH_DEADLINE;
        let mut resolved = Vec::with_capacity(refs.len());
        for (slot, field, url) in refs {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(SystemOneError::bad_request(
                    "timed out fetching image URLs (exceeded 30s aggregate deadline)",
                ));
            }
            let per_req_secs = remaining.as_secs().clamp(1, 15).to_string();
            let bytes =
                fetch_visual_reference_with_policy(&url, &per_req_secs, block_private_image_urls)
                    .map_err(|reason| {
                    SystemOneError::bad_request(format!(
                        "failed to fetch image URL for '{field}' ('{url}'): {reason}"
                    ))
                })?;
            let media_type = systemone::detect_image_media_type(&bytes).map(str::to_string);
            resolved.push((slot, bytes, media_type));
        }
        Ok::<_, SystemOneError>(resolved)
    })
    .await
    .map_err(|join_err| {
        SystemOneError::internal(format!("image URL fetch task failed: {join_err}"))
    })??;

    for (slot, data, media_type) in fetched {
        let inlined = SystemOneImageInput::Inline { data, media_type };
        match slot {
            SystemOneImageSlot::Asset(idx) => request.assets[idx].image = inlined,
            SystemOneImageSlot::Image(idx) => request.images[idx] = inlined,
        }
    }
    Ok(())
}

/// Maximum size (in bytes) accepted when fetching a remote `http(s)://` image.
const MAX_VISUAL_REFERENCE_BYTES: usize = 20 * 1024 * 1024;
const VISUAL_FETCH_CONNECT_TIMEOUT_SECS: &str = "5";
const VISUAL_FETCH_MAX_TIME_SECS: &str = "15";
const VIDEO_FETCH_MAX_TIME_SECS: u64 = 30;
const MAX_VISUAL_REDIRECTS: usize = 5;
const CURL_META_PREFIX: &str = "GENIE_CURL_META ";
const CURL_EXIT_OPERATION_TIMEDOUT: i32 = 28;
const CURL_EXIT_FILESIZE_EXCEEDED: i32 = 63;

fn is_supported_image_header(bytes: &[u8]) -> bool {
    systemone::detect_image_media_type(bytes).is_some()
}

struct ParsedHttpTarget {
    host: String,
    port: u16,
}

fn parse_http_url_target(url: &str) -> Result<ParsedHttpTarget, String> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("visual URL must not contain whitespace or control characters".to_string());
    }
    let (default_port, rest) = if let Some(rest) = url.strip_prefix("http://") {
        (80u16, rest)
    } else if let Some(rest) = url.strip_prefix("https://") {
        (443u16, rest)
    } else {
        return Err("only http:// and https:// visual URLs are supported".to_string());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err("visual URL is missing a host".to_string());
    }
    if authority.contains('@') {
        return Err("visual URL must not contain userinfo credentials".to_string());
    }
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let close = after_bracket
            .find(']')
            .ok_or_else(|| "visual URL has an unterminated IPv6 literal".to_string())?;
        let ipv6_host = &after_bracket[..close];
        let suffix = &after_bracket[close + 1..];
        let port = if suffix.is_empty() {
            default_port
        } else if let Some(port_str) = suffix.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("visual URL has an invalid port '{port_str}'"))?
        } else {
            return Err("visual URL has trailing characters after IPv6 literal".to_string());
        };
        (ipv6_host, port)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let port = port_str
            .parse::<u16>()
            .ok()
            .filter(|&p| p > 0)
            .ok_or_else(|| format!("visual URL has an invalid port '{port_str}'"))?;
        (h, port)
    } else {
        (authority, default_port)
    };
    if host.is_empty() {
        return Err("visual URL is missing a host".to_string());
    }
    Ok(ParsedHttpTarget {
        host: host.to_string(),
        port,
    })
}

fn is_non_public_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        // 0.0.0.0/8 ("this network")
        || o[0] == 0
        // 100.64.0.0/10 (RFC 6598 shared/CGNAT)
        || (o[0] == 100 && (o[1] & 0xC0) == 64)
        // 192.0.0.0/24 (IETF protocol assignments)
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        // 198.18.0.0/15 (benchmarking)
        || (o[0] == 198 && (o[1] & 0xFE) == 18)
        // 240.0.0.0/4 (reserved / future use)
        || o[0] >= 240
}

fn is_non_public_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_non_public_ipv4(v4);
    }
    let s = ip.segments();
    // NAT64 well-known prefix 64:ff9b::/96 embeds an IPv4 address in the low 32 bits.
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        let v4 = Ipv4Addr::from(((u32::from(s[6])) << 16) | u32::from(s[7]));
        return is_non_public_ipv4(v4);
    }
    // Deprecated IPv4-compatible addresses ::/96 (includes :: and ::1).
    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        return true;
    }
    // 6to4 2002::/16 embeds an IPv4 address in bits 16-47.
    if s[0] == 0x2002 {
        let v4 = Ipv4Addr::new((s[1] >> 8) as u8, s[1] as u8, (s[2] >> 8) as u8, s[2] as u8);
        return is_non_public_ipv4(v4);
    }
    // Teredo 2001:0::/32 (conservatively block the whole prefix; client IPv4 is obfuscated).
    if s[0] == 0x2001 && s[1] == 0 {
        return true;
    }
    // RFC 8215 local-use NAT64 64:ff9b:1::/48.
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001 {
        return true;
    }
    // RFC 6666 discard-only prefix 100::/64.
    if s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0 {
        return true;
    }
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        // Unique Local Addresses fc00::/7
        || (s[0] & 0xfe00) == 0xfc00
        // Link-local unicast fe80::/10
        || (s[0] & 0xffc0) == 0xfe80
        // Deprecated site-local fec0::/10
        || (s[0] & 0xffc0) == 0xfec0
        // Documentation 2001:db8::/32
        || (s[0] == 0x2001 && s[1] == 0x0db8)
}

fn is_non_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_non_public_ipv4(v4),
        IpAddr::V6(v6) => is_non_public_ipv6(v6),
    }
}

/// Resolve `url`'s host and confirm every resolved IP is globally routable.
/// Returns an optional curl `--resolve` entry (`host:port:ip`) for DNS names to
/// prevent DNS-rebinding TOCTOU between validation and curl's connection.
fn validate_and_pin_public_url(url: &str) -> Result<Option<String>, String> {
    let target = parse_http_url_target(url)?;
    if let Ok(ip) = target.host.parse::<IpAddr>() {
        if is_non_public_ip(ip) {
            return Err(format!(
                "visual URL host '{}' is a non-public IP address (blocked by --no-private-image-urls)",
                target.host
            ));
        }
        return Ok(None);
    }
    let resolved: Vec<IpAddr> = (target.host.as_str(), target.port)
        .to_socket_addrs()
        .map_err(|error| {
            format!(
                "failed to resolve visual URL host '{}': {error}",
                target.host
            )
        })?
        .map(|addr| addr.ip())
        .collect();
    if resolved.is_empty() {
        return Err(format!(
            "visual URL host '{}' did not resolve to any address",
            target.host
        ));
    }
    for &ip in &resolved {
        if is_non_public_ip(ip) {
            return Err(format!(
                "visual URL host '{}' resolves to non-public address {ip} (blocked by --no-private-image-urls)",
                target.host
            ));
        }
    }
    let pinned = match resolved[0] {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => format!("[{v6}]"),
    };
    Ok(Some(format!("{}:{}:{pinned}", target.host, target.port)))
}

fn fetch_visual_reference_with_policy(
    url: &str,
    max_time_secs: &str,
    block_private_image_urls: bool,
) -> Result<Vec<u8>, String> {
    if !block_private_image_urls {
        return fetch_visual_reference_unrestricted(url, max_time_secs);
    }
    fetch_visual_reference_public_only(url, max_time_secs)
}

fn fetch_visual_reference_public_only(url: &str, max_time_secs: &str) -> Result<Vec<u8>, String> {
    let max_size_str = MAX_VISUAL_REFERENCE_BYTES.to_string();
    let mut current_url = url.to_string();
    for hop in 0..=MAX_VISUAL_REDIRECTS {
        let resolve_pin = validate_and_pin_public_url(&current_url)?;
        let mut cmd = Command::new("/usr/bin/curl");
        cmd.args([
            "-sS",
            "--max-redirs",
            "0",
            "--proto",
            "=http,https",
            "--connect-timeout",
            VISUAL_FETCH_CONNECT_TIMEOUT_SECS,
            "--max-time",
            max_time_secs,
            "--max-filesize",
            &max_size_str,
            "-w",
            "%{stderr}\nGENIE_CURL_META %{http_code} %{redirect_url}\n",
        ]);
        if let Some(pin) = resolve_pin.as_deref() {
            cmd.args(["--resolve", pin]);
        }
        cmd.args(["--", &current_url]);

        let (bytes, status, err_text) = run_bounded_curl(cmd, MAX_VISUAL_REFERENCE_BYTES)
            .map_err(|err| err.into_message("image"))?;
        let mut http_code: Option<u16> = None;
        let mut redirect_url = String::new();
        let mut clean_err = Vec::new();
        for line in err_text.lines() {
            if let Some(rest) = line.strip_prefix(CURL_META_PREFIX) {
                let mut parts = rest.splitn(2, ' ');
                if let Some(code_str) = parts.next() {
                    http_code = code_str.trim().parse::<u16>().ok();
                }
                if let Some(redir) = parts.next() {
                    redirect_url = redir.trim().to_string();
                }
            } else if !line.trim().is_empty() {
                clean_err.push(line);
            }
        }
        if !status.success() {
            let detail = if clean_err.is_empty() {
                format!("exit status {status}")
            } else {
                clean_err.join("; ")
            };
            return Err(detail);
        }
        let code = http_code.unwrap_or(0);
        if (300..400).contains(&code) {
            if redirect_url.is_empty() {
                return Err(format!("HTTP {code} redirect missing Location header"));
            }
            if hop == MAX_VISUAL_REDIRECTS {
                return Err(format!("exceeded maximum {MAX_VISUAL_REDIRECTS} redirects"));
            }
            current_url = redirect_url;
            continue;
        }
        if !(200..300).contains(&code) {
            return Err(format!("HTTP status {code}"));
        }
        if bytes.is_empty() {
            return Err("response body was empty".to_string());
        }
        if !is_supported_image_header(&bytes) {
            return Err(
                "response is not a supported image format; expected image/jpeg, image/png, or image/webp"
                    .to_string(),
            );
        }
        return Ok(bytes);
    }
    Err(format!("exceeded maximum {MAX_VISUAL_REDIRECTS} redirects"))
}

fn fetch_visual_reference_unrestricted(url: &str, max_time_secs: &str) -> Result<Vec<u8>, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("only http:// and https:// visual URLs are supported".to_string());
    }
    let max_size_str = MAX_VISUAL_REFERENCE_BYTES.to_string();
    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args([
        "-sS",
        "-f",
        "-L",
        "--max-redirs",
        "5",
        "--proto",
        "=http,https",
        "--proto-redir",
        "=http,https",
        "--connect-timeout",
        VISUAL_FETCH_CONNECT_TIMEOUT_SECS,
        "--max-time",
        max_time_secs,
        "--max-filesize",
        &max_size_str,
        "--",
        url,
    ]);
    let (bytes, status, err_text) = run_bounded_curl(cmd, MAX_VISUAL_REFERENCE_BYTES)
        .map_err(|err| err.into_message("image"))?;
    if !status.success() {
        let detail = if err_text.is_empty() {
            format!("exit status {status}")
        } else {
            err_text
        };
        return Err(detail);
    }
    if bytes.is_empty() {
        return Err("response body was empty".to_string());
    }
    if !is_supported_image_header(&bytes) {
        return Err(
            "response is not a supported image format; expected image/jpeg, image/png, or image/webp"
                .to_string(),
        );
    }
    Ok(bytes)
}

enum CurlRunError {
    PayloadTooLarge { limit_bytes: usize },
    Io(String),
}

impl CurlRunError {
    fn into_message(self, kind: &str) -> String {
        match self {
            Self::PayloadTooLarge { limit_bytes } => format!(
                "{kind} payload exceeds the {} MiB limit",
                limit_bytes / (1024 * 1024)
            ),
            Self::Io(msg) => msg,
        }
    }
}

fn run_bounded_curl(
    mut cmd: Command,
    max_bytes: usize,
) -> Result<(Vec<u8>, std::process::ExitStatus, String), CurlRunError> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| CurlRunError::Io(format!("failed to launch /usr/bin/curl: {error}")))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| CurlRunError::Io("missing stdout pipe from /usr/bin/curl".to_string()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| CurlRunError::Io("missing stderr pipe from /usr/bin/curl".to_string()))?;

    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.take(8192).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    let mut bytes = Vec::new();
    let read_result = stdout
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut bytes);
    if bytes.len() > max_bytes {
        let _ = child.kill();
        let _ = child.wait();
        let _ = stderr_handle.join();
        return Err(CurlRunError::PayloadTooLarge {
            limit_bytes: max_bytes,
        });
    }
    let status = child
        .wait()
        .map_err(|error| CurlRunError::Io(format!("failed waiting for /usr/bin/curl: {error}")))?;
    let err_text = stderr_handle.join().unwrap_or_default();
    if let Err(error) = read_result {
        return Err(CurlRunError::Io(format!(
            "failed reading remote media response: {error}"
        )));
    }
    Ok((bytes, status, err_text))
}

fn is_admissible_remote_video_content_type(content_type: &str) -> bool {
    let base = content_type.split(';').next().unwrap_or("").trim();
    if base.is_empty() {
        return true;
    }
    video_ingress::is_supported_video_mime(base)
        || base.eq_ignore_ascii_case("application/octet-stream")
        || base.eq_ignore_ascii_case("binary/octet-stream")
}

fn fetch_video_reference_with_policy(
    url: &str,
    field: &str,
    block_private_video_urls: bool,
    deadline: Instant,
    canceled: &AtomicBool,
) -> Result<Vec<u8>, ApiError> {
    let max_size_str = DEFAULT_VIDEO_MAX_INPUT_BYTES.to_string();
    let mut current_url = url.to_string();

    for hop in 0..=MAX_VISUAL_REDIRECTS {
        let Some(remaining_ms) = remaining_video_budget_ms(deadline, canceled) else {
            return Err(ApiError::gateway_timeout(format!(
                "timed out resolving video inputs after {}s",
                video_ingress::REQUEST_VIDEO_RESOLUTION_TIMEOUT.as_secs()
            )));
        };
        let (connect_timeout_str, max_time_str) = format_curl_video_timeouts(remaining_ms);

        let resolve_pin = if block_private_video_urls {
            validate_and_pin_public_url(&current_url).map_err(|reason| {
                ApiError::invalid_value(
                    field,
                    format!("failed to fetch video URL '{url}': {reason}"),
                )
            })?
        } else {
            let _ = parse_http_url_target(&current_url).map_err(|reason| {
                ApiError::invalid_value(
                    field,
                    format!("failed to fetch video URL '{url}': {reason}"),
                )
            })?;
            None
        };

        let mut cmd = Command::new("/usr/bin/curl");
        cmd.args([
            "-sS",
            "--max-redirs",
            "0",
            "--proto",
            "=http,https",
            "--connect-timeout",
            &connect_timeout_str,
            "--max-time",
            &max_time_str,
            "--max-filesize",
            &max_size_str,
            "-w",
            "%{stderr}\nGENIE_CURL_META %{http_code}|%{content_type}|%{redirect_url}\n",
        ]);
        if let Some(pin) = resolve_pin.as_deref() {
            cmd.args(["--resolve", pin]);
        }
        cmd.args(["--", &current_url]);

        let (bytes, status, err_text) = run_bounded_curl(cmd, DEFAULT_VIDEO_MAX_INPUT_BYTES)
            .map_err(|err| match err {
                CurlRunError::PayloadTooLarge { limit_bytes } => {
                    ApiError::payload_too_large(format!(
                        "remote video payload exceeds the {limit_bytes} byte ({} MiB) limit",
                        limit_bytes / (1024 * 1024)
                    ))
                    .with_param(field)
                }
                CurlRunError::Io(msg) => ApiError::invalid_value(
                    field,
                    format!("failed to fetch video URL '{url}': {msg}"),
                ),
            })?;

        let mut http_code: Option<u16> = None;
        let mut content_type = String::new();
        let mut redirect_url = String::new();
        let mut clean_err = Vec::new();
        for line in err_text.lines() {
            if let Some(rest) = line.strip_prefix(CURL_META_PREFIX) {
                let mut parts = rest.splitn(3, '|');
                if let Some(code_str) = parts.next() {
                    http_code = code_str.trim().parse::<u16>().ok();
                }
                if let Some(ct) = parts.next() {
                    content_type = ct.trim().to_string();
                }
                if let Some(redir) = parts.next() {
                    redirect_url = redir.trim().to_string();
                }
            } else if !line.trim().is_empty() {
                clean_err.push(line);
            }
        }

        if !status.success() {
            let detail = if clean_err.is_empty() {
                format!("exit status {status}")
            } else {
                clean_err.join("; ")
            };
            return match status.code() {
                Some(CURL_EXIT_FILESIZE_EXCEEDED) => Err(ApiError::payload_too_large(format!(
                    "remote video payload exceeds the {DEFAULT_VIDEO_MAX_INPUT_BYTES} byte limit: {detail}"
                ))
                .with_param(field)),
                Some(CURL_EXIT_OPERATION_TIMEDOUT) => Err(ApiError::gateway_timeout(format!(
                    "timed out fetching video URL '{url}': {detail}"
                ))
                .with_param(field)),
                _ => Err(ApiError::invalid_value(
                    field,
                    format!("failed to fetch video URL '{url}': {detail}"),
                )),
            };
        }

        let code = http_code.unwrap_or(0);
        if (300..400).contains(&code) {
            if redirect_url.is_empty() {
                return Err(ApiError::invalid_value(
                    field,
                    format!("HTTP {code} redirect missing Location header for video URL '{url}'"),
                ));
            }
            if hop == MAX_VISUAL_REDIRECTS {
                return Err(ApiError::invalid_value(
                    field,
                    format!(
                        "exceeded maximum {MAX_VISUAL_REDIRECTS} redirects for video URL '{url}'"
                    ),
                ));
            }
            current_url = redirect_url;
            continue;
        }
        if !(200..300).contains(&code) {
            return Err(ApiError::invalid_value(
                field,
                format!("failed to fetch video URL '{url}': HTTP status {code}"),
            ));
        }
        if !is_admissible_remote_video_content_type(&content_type) {
            return Err(ApiError::unsupported_media_type(format!(
                "remote video Content-Type '{content_type}' is not supported; expected video/mp4 or video/quicktime"
            ))
            .with_param(field));
        }
        if bytes.is_empty() {
            return Err(ApiError::invalid_value(
                field,
                format!("remote video URL '{url}' returned an empty body"),
            ));
        }
        video::sniff_container_format(&bytes)
            .map_err(|err| video_ingress::map_video_decode_error(field, err))?;
        return Ok(bytes);
    }

    Err(ApiError::invalid_value(
        field,
        format!("exceeded maximum {MAX_VISUAL_REDIRECTS} redirects for video URL '{url}'"),
    ))
}

async fn resolve_pending_videos(
    messages: &mut [crate::engine::Message],
    pending_videos: Vec<PendingVideo>,
    block_private_video_urls: bool,
    video_decoder: VideoDecodeFn,
) -> Result<(), ApiError> {
    use crate::engine::{ContentPart, VisualKind};

    if pending_videos.is_empty() {
        return Ok(());
    }

    let mut slots: Vec<(usize, usize)> = Vec::with_capacity(pending_videos.len());
    for (msg_idx, message) in messages.iter().enumerate() {
        for (part_idx, part) in message.content.parts().iter().enumerate() {
            if let ContentPart::Visual(visual) = part {
                if visual.kind == VisualKind::FrameSequence && visual.frames.is_empty() {
                    slots.push((msg_idx, part_idx));
                }
            }
        }
    }
    if slots.len() != pending_videos.len() {
        return Err(ApiError::internal(format!(
            "internal video slot mismatch: {} placeholders vs {} pending videos",
            slots.len(),
            pending_videos.len()
        )));
    }

    if pending_videos.len() > video_ingress::DEFAULT_MAX_VIDEOS {
        return Err(ApiError::invalid_value(
            "messages",
            format!(
                "at most {} videos are allowed per request (got {})",
                video_ingress::DEFAULT_MAX_VIDEOS,
                pending_videos.len()
            ),
        ));
    }

    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let canceled = Arc::new(AtomicBool::new(false));
    let cancel_guard = CancelOnDrop(Arc::clone(&canceled));
    let deadline = Instant::now() + video_ingress::REQUEST_VIDEO_RESOLUTION_TIMEOUT;
    let worker_canceled = Arc::clone(&canceled);
    let decoded_parts = tokio::time::timeout(
        video_ingress::REQUEST_VIDEO_RESOLUTION_TIMEOUT,
        tokio::task::spawn_blocking(move || {
            let mut resolved = Vec::with_capacity(pending_videos.len());
            for pending in pending_videos {
                if remaining_video_budget_ms(deadline, &worker_canceled).is_none() {
                    return Err(ApiError::gateway_timeout(format!(
                        "timed out resolving video inputs after {}s",
                        video_ingress::REQUEST_VIDEO_RESOLUTION_TIMEOUT.as_secs()
                    )));
                }
                let raw_bytes = match pending.source {
                    VideoPayloadSource::Inline(bytes) => bytes,
                    VideoPayloadSource::Reference(url) => fetch_video_reference_with_policy(
                        &url,
                        &pending.field,
                        block_private_video_urls,
                        deadline,
                        &worker_canceled,
                    )?,
                };
                let Some(remaining_ms) = remaining_video_budget_ms(deadline, &worker_canceled)
                else {
                    return Err(ApiError::gateway_timeout(format!(
                        "timed out resolving video inputs after {}s",
                        video_ingress::REQUEST_VIDEO_RESOLUTION_TIMEOUT.as_secs()
                    )));
                };
                let limits = clamp_video_decode_limits(remaining_ms);
                let decoded = (video_decoder)(&raw_bytes, &limits)
                    .map_err(|err| video_ingress::map_video_decode_error(&pending.field, err))?;
                let visual_part =
                    video_ingress::decoded_video_to_visual_part(&pending.field, decoded)?;
                resolved.push(visual_part);
            }
            Ok::<_, ApiError>(resolved)
        }),
    )
    .await
    .map_err(|_| {
        ApiError::gateway_timeout(format!(
            "timed out resolving video inputs after {}s",
            video_ingress::REQUEST_VIDEO_RESOLUTION_TIMEOUT.as_secs()
        ))
    })?
    .map_err(|join_error| {
        ApiError::internal(format!("video decode task failed: {join_error}"))
    })??;
    drop(cancel_guard);

    for ((msg_idx, part_idx), visual_part) in slots.into_iter().zip(decoded_parts) {
        messages[msg_idx].content.parts_mut()[part_idx] = ContentPart::Visual(visual_part);
    }
    Ok(())
}

/// Remaining wall-clock milliseconds before `deadline`, returning `None`
/// when canceled or when less than 1 ms remains (the physical granularity of
/// both curl `--max-time` and `VideoDecodeLimits.timeout_ms`).
fn remaining_video_budget_ms(deadline: Instant, canceled: &AtomicBool) -> Option<u64> {
    if canceled.load(Ordering::Relaxed) {
        return None;
    }
    let remaining_ms = deadline
        .saturating_duration_since(Instant::now())
        .as_millis()
        .min(u64::MAX as u128) as u64;
    (remaining_ms > 0).then_some(remaining_ms)
}

/// Formats `(connect_timeout, max_time)` arguments for curl in fractional
/// seconds capped strictly at `remaining_ms` so curl never overshoots the
/// remaining request budget.
fn format_curl_video_timeouts(remaining_ms: u64) -> (String, String) {
    let max_ms = remaining_ms.min(VIDEO_FETCH_MAX_TIME_SECS.saturating_mul(1000));
    let connect_ms = max_ms.min(5_000);
    let fmt = |ms: u64| format!("{}.{:03}", ms / 1000, ms % 1000);
    (fmt(connect_ms), fmt(max_ms))
}

fn clamp_video_decode_limits(remaining_ms: u64) -> video::VideoDecodeLimits {
    let mut limits = video::VideoDecodeLimits::default();
    limits.timeout_ms = limits.timeout_ms.min(remaining_ms).max(1);
    limits
}

async fn resolve_visual_references(
    messages: &mut [crate::engine::Message],
    block_private_image_urls: bool,
) -> Result<(), ApiError> {
    use crate::engine::{ContentPart, VisualSource};

    let mut refs: Vec<(usize, usize, usize, String)> = Vec::new();
    for (msg_idx, message) in messages.iter().enumerate() {
        for (part_idx, part) in message.content.parts().iter().enumerate() {
            if let ContentPart::Visual(visual) = part {
                for (frame_idx, frame) in visual.frames.iter().enumerate() {
                    if let VisualSource::Reference(url) = &frame.source {
                        refs.push((msg_idx, part_idx, frame_idx, url.clone()));
                    }
                }
            }
        }
    }
    if refs.is_empty() {
        return Ok(());
    }

    let fetched = tokio::task::spawn_blocking(move || {
        let mut resolved = Vec::with_capacity(refs.len());
        for (msg_idx, part_idx, frame_idx, url) in refs {
            let bytes = fetch_visual_reference_with_policy(
                &url,
                VISUAL_FETCH_MAX_TIME_SECS,
                block_private_image_urls,
            )
            .map_err(|reason| {
                ApiError::invalid_value(
                    format!("messages[{msg_idx}].content[{part_idx}]"),
                    format!("failed to fetch visual URL '{url}': {reason}"),
                )
            })?;
            resolved.push((msg_idx, part_idx, frame_idx, bytes));
        }
        Ok::<_, ApiError>(resolved)
    })
    .await
    .map_err(|join_error| {
        ApiError::internal(format!("visual URL fetch task failed: {join_error}"))
    })??;

    for (msg_idx, part_idx, frame_idx, bytes) in fetched {
        if let ContentPart::Visual(visual) = &mut messages[msg_idx].content.parts_mut()[part_idx] {
            visual.frames[frame_idx].source = VisualSource::Inline(bytes);
        }
    }
    Ok(())
}

fn declared_tools_for_choice(
    tools: &[crate::engine::ToolSpec],
    choice: &ResolvedToolChoice,
) -> Vec<crate::engine::ToolSpec> {
    if matches!(choice, ResolvedToolChoice::None) {
        Vec::new()
    } else {
        tools.to_vec()
    }
}

enum StartGenerationError {
    Api(ApiError),
    EngineClient {
        kind: EngineErrorKind,
        message: String,
    },
}

impl StartGenerationError {
    fn into_chat_response(self) -> Response {
        match self {
            Self::Api(error) => error_response(&error),
            Self::EngineClient { kind, message } => error_response(&chat_failure_to_api_error(
                Some(kind),
                "internal_error",
                message,
            )),
        }
    }

    fn into_messages_response(self) -> Response {
        match self {
            Self::Api(error) => AnthropicError::from_api_error(&error).into_response(),
            Self::EngineClient { kind, message } => {
                anthropic::failure_to_anthropic_error(Some(kind), "internal_error", message)
                    .into_response()
            }
        }
    }

    fn into_responses_response(self) -> Response {
        match self {
            Self::Api(error) => error_response(&error),
            Self::EngineClient { kind, message } => error_response(
                &responses::failure_to_api_error(Some(kind), "internal_error", message),
            ),
        }
    }
}

impl From<ApiError> for StartGenerationError {
    fn from(error: ApiError) -> Self {
        Self::Api(error)
    }
}

/// Shared submission, pre-prefill admission preflight, and blocking producer
/// spawn for every generation endpoint.
#[allow(clippy::too_many_arguments)]
async fn start_generation(
    shared: &Arc<Shared>,
    engine: Arc<dyn Engine>,
    output_format: parsers::OutputFormat,
    lease: Option<Box<dyn Send + Sync>>,
    mut params: GenerateParams,
    pending_videos: Vec<PendingVideo>,
    declared_tools: Vec<crate::engine::ToolSpec>,
    choice: ResolvedToolChoice,
    starts_in_thinking: bool,
    wants_stream: bool,
) -> Result<(tokio::sync::mpsc::Receiver<StreamItem>, CancelToken), StartGenerationError> {
    // The clock starts when the request reaches the handler, so the time to
    // first token is measured against the request rather than against the
    // engine's own admission.
    let timer = RequestTimer::start();
    // Neutralize Muse Glimmer control-header prompt injection in user/tool messages.
    if output_format == parsers::OutputFormat::MuseGlimmer {
        parsers::muse_glimmer_atem::sanitize_messages_for_muse_glimmer(&mut params.messages);
    }
    // Resolve any pending MP4/QuickTime `video_url` payloads via bounded fetch
    // and out-of-process `crates/video` decoding into `FrameSequence` frames.
    resolve_pending_videos(
        &mut params.messages,
        pending_videos,
        shared.blocks_private_video_urls(),
        Arc::clone(&shared.video_decoder),
    )
    .await?;
    // Resolve any remote `http(s)://` visual URLs into inline bytes at the
    // HTTP boundary before engine admission.
    resolve_visual_references(&mut params.messages, shared.blocks_private_image_urls()).await?;

    let ignore_eos = params.ignore_eos;
    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let mut preflight_guard = WakeCancelGuard::register(Arc::clone(shared), Arc::clone(&cancel))?;
    let submit_cancel = cancel.clone();
    let preflight_cancel = cancel.clone();
    let preflight_shared = Arc::clone(shared);
    let preflight_timer = timer.clone();
    let submitted = tokio::task::spawn_blocking(move || {
        let job = engine
            .submit(params, submit_cancel)
            .map_err(|Overloaded| StartGenerationError::Api(ApiError::overloaded()))?;
        // The wrapper marks the clock when the first sampled token arrives. It
        // sits on the stream rather than on one code path, so pre-prefill
        // admission preflight and the producer mark the same instant.
        let mut job = TimedJob::new(job, preflight_timer);
        preflight_admission(&mut job, &preflight_cancel, &preflight_shared)?;
        Ok::<_, StartGenerationError>((job, lease))
    })
    .await;
    let (mut job, lease) = match submitted {
        Ok(Ok(ready)) => ready,
        Ok(Err(error)) => return Err(error),
        Err(join_error) => {
            return Err(StartGenerationError::Api(ApiError::internal(format!(
                "the engine task failed: {join_error}"
            ))));
        }
    };

    preflight_guard.disarm();
    drop(preflight_guard);
    let guard = ActiveGuard::register(shared.clone(), cancel.clone(), lease);
    if shared.shutdown.load(Ordering::SeqCst) {
        cancel.store(true, Ordering::SeqCst);
        return Err(StartGenerationError::Api(ApiError::shutting_down()));
    }
    let (sender, receiver) = tokio::sync::mpsc::channel::<StreamItem>(STREAM_BUFFER_EVENTS);

    if wants_stream && sender.send(StreamItem::Role).await.is_err() {
        return Err(StartGenerationError::Api(ApiError::internal(
            "the client stream closed before the first event".to_string(),
        )));
    }

    let parse_tools = !declared_tools.is_empty() && !matches!(choice, ResolvedToolChoice::None);
    let assembler = Assembler::new(
        declared_tools,
        choice,
        parsers::parser_for_request(output_format, starts_in_thinking, parse_tools),
    );
    let producer_cancel = cancel.clone();
    let producer_timer = timer.clone();
    let producer_shared = shared.clone();
    tokio::task::spawn_blocking(move || {
        producer(
            &mut job,
            &sender,
            producer_cancel,
            guard,
            producer_shared,
            assembler,
            producer_timer,
            ignore_eos,
        );
    });

    Ok((receiver, cancel))
}

/// Blocking pre-prefill admission preflight: pull the first event off the job
/// and decide whether the request is rejected before HTTP 200 headers are
/// flushed. Returns `Err(...)` when a 400 / shutdown response must be sent
/// now; `Ok(())` when admission succeeded (`StreamEvent::Admitted`) or when an
/// in-band event / server-side error should be replayed into `producer`.
///
/// No timeout: the wait is bounded only by `cancel` and `shutdown`.
///
/// `kind: Cancelled` alone does **not** route the request to `shutting_down`.
/// The `Cancelled` variant from the engine can also report an unexpected
/// closed stream; only `cancel || shutdown` proves a client disconnect or
/// server shutdown.
fn preflight_admission(
    job: &mut TimedJob,
    cancel: &CancelToken,
    shared: &Shared,
) -> Result<(), StartGenerationError> {
    let first = job.next_event();
    match first {
        Ok(Some(crate::engine::StreamEvent::Admitted)) => Ok(()),
        Ok(Some(crate::engine::StreamEvent::Delta(_)))
        | Ok(Some(crate::engine::StreamEvent::Finished { .. }))
        | Ok(None) => {
            // Backwards-compatible path for engines or test doubles that emit
            // output directly without an explicit `Admitted` event.
            job_boxed_with_first(job, first);
            Ok(())
        }
        Err(failure) => {
            let client_cancelled =
                cancel.load(Ordering::SeqCst) || shared.shutdown.load(Ordering::SeqCst);
            if matches!(failure.kind, EngineErrorKind::Cancelled) && client_cancelled {
                return Err(StartGenerationError::Api(ApiError::shutting_down()));
            }
            match failure.kind {
                EngineErrorKind::InvalidRequest
                | EngineErrorKind::Unsupported
                | EngineErrorKind::PromptTooLong => Err(StartGenerationError::EngineClient {
                    kind: failure.kind,
                    message: failure.message,
                }),
                // Cancelled (no client cancel / no shutdown), Device,
                // NoCandidates, Tokenizer: replay to producer so it flows
                // through the 500 internal_error path.
                _ => {
                    job_boxed_with_first(job, Err(failure));
                    Ok(())
                }
            }
        }
    }
}

/// Replace the job's engine with a `OneEventJob` that replays `first` on its
/// first `next_event` call and then delegates to the original. The
/// function name reflects the fact that `*job` is borrowed mutably
/// and the wrapper takes ownership of the boxed job by value.
fn job_boxed_with_first(
    job: &mut TimedJob,
    first: Result<Option<crate::engine::StreamEvent>, EngineError>,
) {
    let inner = std::mem::replace(job.inner_mut(), Box::new(NullJob));
    *job.inner_mut() = Box::new(OneEventJob {
        inner,
        pending: Some(first),
    });
}

struct OneEventJob {
    inner: Box<dyn crate::engine::Job + Send>,
    pending: Option<Result<Option<crate::engine::StreamEvent>, EngineError>>,
}

impl crate::engine::Job for OneEventJob {
    fn next_event(&mut self) -> Result<Option<crate::engine::StreamEvent>, EngineError> {
        if let Some(first) = self.pending.take() {
            return first;
        }
        self.inner.next_event()
    }
}

struct NullJob;

impl crate::engine::Job for NullJob {
    fn next_event(&mut self) -> Result<Option<crate::engine::StreamEvent>, EngineError> {
        // The placeholder is replaced before any `next_event` is taken
        // out of it; reaching here is a programmer error.
        panic!("NullJob.next_event must not be called")
    }
}

/// Raw items flowing from the producer to a response sink.
pub(crate) enum StreamItem {
    /// The assistant-role delta that opens every stream.
    Role,
    /// Prose content.
    Content(String),
    Reasoning(String),
    /// A rendered `delta.tool_calls` entry for one complete call.
    ToolCall(serde_json::Value),
    Finished {
        stop: CompletionStop,
        usage: Usage,
        timings: Timings,
    },
    Failed {
        kind: Option<EngineErrorKind>,
        code: &'static str,
        message: String,
    },
    Shutdown,
    /// Terminal marker after `Finished`, `Failed` or `Shutdown`.
    Done,
}

/// The rendering context for OpenAI response bodies.
struct Render {
    id: String,
    created: u64,
    model: String,
}

/// How the producer loop ended.
enum ProducerEnd {
    Completed,
    Failed(ToolError),
    Shutdown,
    Disconnected,
}

/// The engine-to-client pump.
///
/// Runs on a blocking thread and reports with `blocking_send`, which parks
/// the thread while the client catches up, so a slow client bounds memory
/// instead of growing it. Every exit path sets the cancel token first, so
/// the engine never keeps generating for a gone client. A send failure is
/// the disconnect signal: the response stream has been dropped, which
/// happens exactly when the client goes away.
#[allow(clippy::too_many_arguments)]
fn producer(
    job: &mut TimedJob,
    sender: &tokio::sync::mpsc::Sender<StreamItem>,
    cancel: CancelToken,
    guard: ActiveGuard,
    shared: Arc<Shared>,
    mut assembler: Assembler,
    timer: Arc<RequestTimer>,
    ignore_eos: bool,
) {
    let end = loop {
        if shared.shutdown.load(Ordering::SeqCst) {
            cancel.store(true, Ordering::SeqCst);
            break ProducerEnd::Shutdown;
        }
        match job.next_event() {
            Ok(Some(crate::engine::StreamEvent::Admitted)) => {}
            Ok(Some(crate::engine::StreamEvent::Delta(text))) => {
                let events = match assembler.on_text(&text) {
                    Ok(events) => events,
                    Err(_) if ignore_eos => vec![OutEvent::Content(text)],
                    Err(failure) => {
                        cancel.store(true, Ordering::SeqCst);
                        break ProducerEnd::Failed(failure);
                    }
                };
                let mut disconnected = false;
                for event in events {
                    if send_event(sender, event).is_err() {
                        disconnected = true;
                        break;
                    }
                }
                if disconnected {
                    cancel.store(true, Ordering::SeqCst);
                    break ProducerEnd::Disconnected;
                }
            }
            Ok(Some(crate::engine::StreamEvent::Finished { reason, usage })) => {
                let (events, stop) = match assembler.finish(reason) {
                    Ok(result) => result,
                    Err(_) if ignore_eos => (
                        Vec::new(),
                        match reason {
                            crate::engine::FinishReason::Stop => CompletionStop::Stop,
                            crate::engine::FinishReason::Length => CompletionStop::Length,
                        },
                    ),
                    Err(failure) => break ProducerEnd::Failed(failure),
                };
                let mut disconnected = false;
                for event in events {
                    if send_event(sender, event).is_err() {
                        disconnected = true;
                        break;
                    }
                }
                if disconnected {
                    cancel.store(true, Ordering::SeqCst);
                    break ProducerEnd::Disconnected;
                }
                let _ = sender.blocking_send(StreamItem::Finished {
                    stop,
                    usage,
                    timings: timer.timings(),
                });
                let _ = sender.blocking_send(StreamItem::Done);
                break ProducerEnd::Completed;
            }
            Ok(None) => {
                cancel.store(true, Ordering::SeqCst);
                let _ = sender.blocking_send(StreamItem::Failed {
                    kind: None,
                    code: "internal_error",
                    message: "the engine stream ended without a finish event".to_string(),
                });
                let _ = sender.blocking_send(StreamItem::Done);
                break ProducerEnd::Completed;
            }
            Err(EngineError { kind, message }) => {
                // Read the cancellation state before raising the flag.
                // `guard.cancel` is this same token, so storing first made the
                // question below answer itself and `internal_error` was
                // unreachable: every engine error looked like a client that
                // had already gone away.
                let cancelled = was_cancelled(&guard, &shared);
                cancel.store(true, Ordering::SeqCst);
                if cancelled {
                    break ProducerEnd::Shutdown;
                }
                let _ = sender.blocking_send(StreamItem::Failed {
                    kind: Some(kind),
                    code: "internal_error",
                    message,
                });
                let _ = sender.blocking_send(StreamItem::Done);
                break ProducerEnd::Completed;
            }
        }
    };
    match end {
        ProducerEnd::Failed(failure) => {
            let _ = sender.blocking_send(tool_failure_item(failure));
            let _ = sender.blocking_send(StreamItem::Done);
        }
        ProducerEnd::Shutdown => {
            let _ = sender.blocking_send(StreamItem::Shutdown);
            let _ = sender.blocking_send(StreamItem::Done);
        }
        ProducerEnd::Completed | ProducerEnd::Disconnected => {}
    }
    report_timings(&timer);
    drop(guard);
}

/// Whether the probe switch is on.
///
/// The probe switch is the workspace's one verbosity knob: it turns on the
/// extra standard-error lines that explain what a run did. The server reads
/// the same switch the command line's probe reads, so one setting covers
/// the whole binary.
fn probe_on() -> bool {
    std::env::var("GENIE_TRACE_PROBE").is_ok()
}

/// Report the request's timings on standard error, when the probe is on.
///
/// The line is the request's own end time, which is a little later than the
/// generation's end time the response carries. The first token's time is the
/// same in both, because the mark happens once.
fn report_timings(timer: &RequestTimer) {
    if !probe_on() {
        return;
    }
    let timings = timer.timings();
    let ttft = match timings.ttft_ms {
        Some(value) => format!("{value:.3} ms"),
        None => "none".to_string(),
    };
    crate::log::server_debug!(model = "", "ttft {ttft}, total {:.3} ms", timings.total_ms);
}

/// A failure is only a real failure when nobody asked for cancellation.
///
/// Engines may surface an orderly cancel as an error; the server must not
/// report that as a 500.
fn was_cancelled(guard: &ActiveGuard, shared: &Shared) -> bool {
    guard.cancel.load(Ordering::SeqCst) || shared.shutdown.load(Ordering::SeqCst)
}

fn send_event(sender: &tokio::sync::mpsc::Sender<StreamItem>, event: OutEvent) -> Result<(), ()> {
    let item = match event {
        OutEvent::Content(text) => StreamItem::Content(text),
        OutEvent::Reasoning(text) => StreamItem::Reasoning(text),
        OutEvent::ToolCall(call) => StreamItem::ToolCall(call),
    };
    sender.blocking_send(item).map_err(|_| ())
}

fn tool_failure_item(failure: ToolError) -> StreamItem {
    let error = match failure {
        ToolError::Malformed(detail) => ApiError::malformed_tool_call(detail),
        ToolError::Unsatisfied { choice } => ApiError::tool_choice_unsatisfied(choice),
    };
    StreamItem::Failed {
        kind: None,
        code: error.code,
        message: error.message,
    }
}

enum CollectedFailure {
    Failed {
        kind: Option<EngineErrorKind>,
        code: &'static str,
        message: String,
    },
    Shutdown,
    UnexpectedEnd,
}

async fn collect_stream_items(
    mut receiver: tokio::sync::mpsc::Receiver<StreamItem>,
) -> Result<(AssistantMessage, CompletionStop, Usage, Timings), CollectedFailure> {
    let mut message = AssistantMessage::default();
    while let Some(item) = receiver.recv().await {
        match item {
            StreamItem::Role => {}
            StreamItem::Content(text) => message.content.push_str(&text),
            StreamItem::Reasoning(text) => message
                .reasoning_content
                .get_or_insert_with(String::new)
                .push_str(&text),
            StreamItem::ToolCall(call) => message.tool_calls.push(call),
            StreamItem::Finished {
                stop,
                usage,
                timings,
            } => return Ok((message, stop, usage, timings)),
            StreamItem::Failed {
                kind,
                code,
                message,
            } => {
                return Err(CollectedFailure::Failed {
                    kind,
                    code,
                    message,
                })
            }
            StreamItem::Shutdown => return Err(CollectedFailure::Shutdown),
            StreamItem::Done => break,
        }
    }
    Err(CollectedFailure::UnexpectedEnd)
}

fn chat_failure_to_api_error(
    kind: Option<EngineErrorKind>,
    code: &'static str,
    message: String,
) -> ApiError {
    match kind {
        Some(
            EngineErrorKind::PromptTooLong
            | EngineErrorKind::InvalidRequest
            | EngineErrorKind::Unsupported,
        ) => ApiError::invalid_value("messages", message),
        _ => ApiError::server(code, message),
    }
}

/// The non-streaming sink for `/v1/chat/completions`: accumulate the message, respond once.
async fn chat_collected_response(
    receiver: tokio::sync::mpsc::Receiver<StreamItem>,
    render: Render,
) -> Response {
    match collect_stream_items(receiver).await {
        Ok((message, stop, usage, timings)) => {
            let body = protocol::completion_json(
                &render.id,
                render.created,
                &render.model,
                &message,
                stop,
                &usage,
                Some(&timings),
            );
            json_response(StatusCode::OK, body)
        }
        Err(CollectedFailure::Failed {
            kind,
            code,
            message,
        }) => error_response(&chat_failure_to_api_error(kind, code, message)),
        Err(CollectedFailure::Shutdown) => error_response(&ApiError::shutting_down()),
        Err(CollectedFailure::UnexpectedEnd) => error_response(&ApiError::internal(
            "the engine stream ended unexpectedly".to_string(),
        )),
    }
}

struct ChatSseState {
    render: Render,
    include_usage: bool,
}

impl SseMapper for ChatSseState {
    fn on_item(&mut self, item: StreamItem, out: &mut VecDeque<Event>, _ended: &mut bool) {
        let payload = match item {
            StreamItem::Role => protocol::chunk_json(
                &self.render.id,
                self.render.created,
                &self.render.model,
                serde_json::json!({"role": "assistant", "content": ""}),
                None,
                None,
                None,
            ),
            StreamItem::Content(text) => protocol::chunk_json(
                &self.render.id,
                self.render.created,
                &self.render.model,
                serde_json::json!({ "content": text }),
                None,
                None,
                None,
            ),
            StreamItem::Reasoning(text) => protocol::chunk_json(
                &self.render.id,
                self.render.created,
                &self.render.model,
                serde_json::json!({ "reasoning_content": text }),
                None,
                None,
                None,
            ),
            StreamItem::ToolCall(call) => protocol::chunk_json(
                &self.render.id,
                self.render.created,
                &self.render.model,
                serde_json::json!({ "tool_calls": [call] }),
                None,
                None,
                None,
            ),
            StreamItem::Finished {
                stop,
                usage,
                timings,
            } => protocol::chunk_json(
                &self.render.id,
                self.render.created,
                &self.render.model,
                serde_json::json!({}),
                Some(stop),
                self.include_usage.then_some(&usage),
                Some(&timings),
            ),
            StreamItem::Failed {
                kind,
                code,
                message,
            } => chat_failure_to_api_error(kind, code, message).to_json(),
            StreamItem::Shutdown => {
                protocol::stream_error_json("The server is shutting down.", "shutting_down")
            }
            StreamItem::Done => "[DONE]".to_string(),
        };
        out.push_back(Event::default().data(payload));
    }
}

/// The streaming sink for `/v1/chat/completions`: every item becomes one `data:` line, then `[DONE]`.
fn chat_streaming_response(
    receiver: tokio::sync::mpsc::Receiver<StreamItem>,
    render: Render,
    include_usage: bool,
    cancel: CancelToken,
    keep_alive: Duration,
) -> Response {
    sse_keep_alive_response(
        SseAdapter::new(
            receiver,
            ChatSseState {
                render,
                include_usage,
            },
        ),
        cancel,
        keep_alive,
    )
}

/// Wraps any SSE event stream with disconnect cancellation (`ReleaseOnDrop`)
/// and periodic `: keep-alive` comments during long prefills.
fn sse_keep_alive_response<S>(stream: S, cancel: CancelToken, keep_alive: Duration) -> Response
where
    S: Stream<Item = Result<Event, std::convert::Infallible>> + Send + Unpin + 'static,
{
    Sse::new(ReleasesOnDrop {
        inner: stream,
        _release: ReleaseOnDrop { cancel },
    })
    .keep_alive(KeepAlive::new().interval(keep_alive).text("keep-alive"))
    .into_response()
}

/// Maps internal [`StreamItem`] values to protocol-specific SSE events.
pub(crate) trait SseMapper: Send {
    fn on_item(&mut self, item: StreamItem, out: &mut VecDeque<Event>, ended: &mut bool);
}

/// Adapts a `Receiver<StreamItem>` into a `Stream<Item = Result<Event, Infallible>>`
/// allowing each item to expand into zero, one, or multiple SSE events.
struct SseAdapter<M> {
    receiver: tokio::sync::mpsc::Receiver<StreamItem>,
    pending: VecDeque<Event>,
    ended: bool,
    mapper: M,
}

impl<M> SseAdapter<M> {
    fn new(receiver: tokio::sync::mpsc::Receiver<StreamItem>, mapper: M) -> Self {
        Self {
            receiver,
            pending: VecDeque::new(),
            ended: false,
            mapper,
        }
    }
}

impl<M> Unpin for SseAdapter<M> {}

impl<M: SseMapper> Stream for SseAdapter<M> {
    type Item = Result<Event, std::convert::Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(event) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            if this.ended {
                return Poll::Ready(None);
            }
            match this.receiver.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => {
                    this.ended = true;
                    return Poll::Ready(None);
                }
                Poll::Ready(Some(item)) => {
                    this.mapper
                        .on_item(item, &mut this.pending, &mut this.ended);
                }
            }
        }
    }
}

/// Releases the engine when the response body is dropped.
///
/// The client going away drops the response body, and that is the only
/// prompt signal the server gets while the engine is quiet. The producer
/// notices a disconnect when its next send fails, but a producer blocked
/// on a silent engine makes no send, so the device would stay held until
/// the engine's next token boundary. Dropping the body therefore sets the
/// cancel token, which is what the engine checks.
struct ReleaseOnDrop {
    cancel: CancelToken,
}

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

/// A stream that releases the engine when it is dropped.
struct ReleasesOnDrop<S> {
    inner: S,
    _release: ReleaseOnDrop,
}

impl<S: Stream + Unpin> Stream for ReleasesOnDrop<S> {
    type Item = S::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.get_mut().inner).poll_next(cx)
    }
}

async fn not_found(request: Request) -> Response {
    let path = request.uri().path().to_string();
    let method = request.method().to_string();
    error_response(&ApiError::invalid_url(&method, &path))
}

/// A known path hit with a method it does not serve.
async fn method_not_allowed(method: Method, uri: Uri, allowed: &'static str) -> Response {
    let path = uri.path().to_string();
    let mut response = error_response(&ApiError::method_not_allowed(method.as_ref(), &path));
    if let Ok(value) = HeaderValue::from_str(allowed) {
        response.headers_mut().insert(header::ALLOW, value);
    }
    response
}

async fn models_method_not_allowed(method: Method, uri: Uri, headers: HeaderMap) -> Response {
    if headers.contains_key("anthropic-version") {
        let path = uri.path().to_string();
        let err = ApiError::method_not_allowed(method.as_ref(), &path);
        let mut response = AnthropicError::from_api_error(&err).into_response();
        if let Ok(value) = HeaderValue::from_str("GET") {
            response.headers_mut().insert(header::ALLOW, value);
        }
        return response;
    }
    method_not_allowed(method, uri, "GET").await
}

async fn chat_method_not_allowed(method: Method, uri: Uri) -> Response {
    method_not_allowed(method, uri, "POST").await
}

async fn messages_method_not_allowed(method: Method, uri: Uri) -> Response {
    let path = uri.path().to_string();
    let err = ApiError::method_not_allowed(method.as_ref(), &path);
    let mut response = AnthropicError::from_api_error(&err).into_response();
    if let Ok(value) = HeaderValue::from_str("POST") {
        response.headers_mut().insert(header::ALLOW, value);
    }
    response
}

async fn run_audio_request<T, ParseFut, ParseFn, ExecFn>(
    shared: Arc<Shared>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
    parse: ParseFn,
    model_name: impl FnOnce(&T) -> &str,
    execute: ExecFn,
) -> Response
where
    T: Send + 'static,
    ParseFut: std::future::Future<Output = Result<T, ApiError>>,
    ParseFn: FnOnce(Multipart, usize) -> ParseFut,
    ExecFn: FnOnce(Arc<dyn AudioEngine>, T, CancelToken) -> Result<Response, EngineError>
        + Send
        + 'static,
{
    if shared.shutdown.load(Ordering::SeqCst) {
        return error_response(&ApiError::shutting_down());
    }
    if let Err(error) = audio::validate_multipart_content_type(&headers) {
        return error_response(&error);
    }
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(rejection) => {
            return error_response(&audio::multipart_rejection_to_api_error(
                rejection,
                shared.max_audio_body_bytes,
            ));
        }
    };
    let parsed = match parse(multipart, shared.max_audio_body_bytes).await {
        Ok(parsed) => parsed,
        Err(error) => return error_response(&error),
    };
    let resolved = match acquire_model_async(
        &shared,
        model_name(&parsed),
        ModelKind::Transcription,
        RequestTokenEstimate::default,
    )
    .await
    {
        Ok(resolved) => resolved,
        Err(error) => return error_response(&error),
    };
    let model_id = resolved.id;
    let audio_engine = match resolved.runtime.into_transcription() {
        Ok(engine) => engine,
        Err(other) => {
            return error_response(&model_kind_mismatch_error(
                &model_id,
                other.kind(),
                ModelKind::Transcription,
            ));
        }
    };

    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = match WakeCancelGuard::register(Arc::clone(&shared), Arc::clone(&cancel))
    {
        Ok(guard) => guard,
        Err(error) => return error_response(&error),
    };
    let lease = resolved.lease;
    let outcome = tokio::task::spawn_blocking(move || {
        let _lease = lease;
        execute(audio_engine, parsed, cancel)
    })
    .await;
    cancel_guard.disarm();

    match outcome {
        Ok(Ok(response)) => response,
        Ok(Err(engine_err)) => {
            let shutting_down = shared.shutdown.load(Ordering::SeqCst);
            error_response(&audio::failure_to_api_error(engine_err, shutting_down))
        }
        Err(join_err) => error_response(&ApiError::internal(format!(
            "the audio engine task failed: {join_err}"
        ))),
    }
}

async fn audio_transcriptions_handler(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    run_audio_request(
        shared,
        headers,
        multipart,
        |mut mp, max_bytes| async move {
            audio::parse_transcription_multipart(&mut mp, max_bytes).await
        },
        |parsed| parsed.request.model.as_str(),
        |audio_engine, parsed, cancel| {
            let response = audio_engine.transcribe(parsed.request, cancel)?;
            let body = audio::format_transcription_response(
                &response,
                parsed.response_format,
                &parsed.verbose_granularities,
            );
            Ok((
                StatusCode::OK,
                [(header::CONTENT_TYPE, parsed.response_format.content_type())],
                body,
            )
                .into_response())
        },
    )
    .await
}

async fn audio_alignments_handler(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    run_audio_request(
        shared,
        headers,
        multipart,
        |mut mp, max_bytes| async move {
            audio::parse_alignment_multipart(&mut mp, max_bytes).await
        },
        |parsed| parsed.request.model.as_str(),
        |audio_engine, parsed, cancel| {
            let response = audio_engine.align(parsed.request, cancel)?;
            Ok(json_response(
                StatusCode::OK,
                audio::format_alignment_response(&response),
            ))
        },
    )
    .await
}

async fn audio_method_not_allowed(method: Method, uri: Uri) -> Response {
    method_not_allowed(method, uri, "POST").await
}

async fn systemone_method_not_allowed(method: Method, uri: Uri) -> Response {
    let path = uri.path().to_string();
    let mut response = SystemOneError::method_not_allowed(method.as_ref(), &path).into_response();
    if let Ok(value) = HeaderValue::from_str("POST") {
        response.headers_mut().insert(header::ALLOW, value);
    }
    response
}

fn json_response(status: StatusCode, body: String) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

fn error_response(error: &ApiError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    json_response(status, error.to_json())
}

/// A monotonic completion identifier; uniqueness is all that is required.
pub fn completion_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed) & 0xff_ffff;
    format!("chatcmpl-{nanos:016x}{serial:06x}")
}

/// Removes the cancel token from the active list and releases any active model
/// wake lease when the generation ends.
struct ActiveGuard {
    shared: Arc<Shared>,
    cancel: CancelToken,
    _lease: Option<Box<dyn Send + Sync>>,
}

impl ActiveGuard {
    fn register(
        shared: Arc<Shared>,
        cancel: CancelToken,
        lease: Option<Box<dyn Send + Sync>>,
    ) -> Self {
        if let Ok(mut active) = shared.active.lock() {
            active.push(cancel.clone());
        }
        Self {
            shared,
            cancel,
            _lease: lease,
        }
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if let Ok(mut active) = self.shared.active.lock() {
            active.retain(|token| !Arc::ptr_eq(token, &self.cancel));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_video_decode_limits_honors_remaining_budget() {
        let default_ms = video::VideoDecodeLimits::default().timeout_ms;
        assert_eq!(clamp_video_decode_limits(300_000).timeout_ms, default_ms);
        assert_eq!(clamp_video_decode_limits(750).timeout_ms, 750);
        assert_eq!(clamp_video_decode_limits(1).timeout_ms, 1);

        assert_eq!(
            format_curl_video_timeouts(800),
            ("0.800".to_string(), "0.800".to_string())
        );
        assert_eq!(
            format_curl_video_timeouts(7_500),
            ("5.000".to_string(), "7.500".to_string())
        );
        assert_eq!(
            format_curl_video_timeouts(60_000),
            ("5.000".to_string(), "30.000".to_string())
        );

        let canceled = AtomicBool::new(false);
        assert!(remaining_video_budget_ms(Instant::now(), &canceled).is_none());
        canceled.store(true, Ordering::Relaxed);
        assert!(
            remaining_video_budget_ms(Instant::now() + Duration::from_secs(10), &canceled)
                .is_none()
        );
    }

    #[test]
    fn estimate_request_tokens_handles_ascii_cjk_and_budget_fields() {
        let short =
            br#"{"model":"qwen4","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}"#;
        let peek_short = peek_requested_model(short).expect("valid peek");
        assert_eq!(peek_short.model, "qwen4");
        let est_short = estimate_request_tokens(short, peek_short.explicit_decode_tokens);
        assert_eq!(est_short.decode_tokens, 32);
        assert!(est_short.prefill_tokens >= 1 && est_short.prefill_tokens < 32);

        let huge_budget = br#"{"model":"qwen4","max_completion_tokens":32768,"messages":[{"role":"user","content":"hello world"}]}"#;
        let peek_huge = peek_requested_model(huge_budget).expect("valid peek");
        let est_huge = estimate_request_tokens(huge_budget, peek_huge.explicit_decode_tokens);
        assert_eq!(est_huge.decode_tokens, MAX_ESTIMATED_DECODE_TOKENS);

        let omitted = br#"{"model":"qwen4","messages":[{"role":"user","content":"hello"}]}"#;
        let peek_omitted = peek_requested_model(omitted).expect("valid peek");
        let est_omitted = estimate_request_tokens(omitted, peek_omitted.explicit_decode_tokens);
        assert_eq!(est_omitted.decode_tokens, DEFAULT_ESTIMATED_DECODE_TOKENS);

        // Empty model string and duplicate model keys must never panic.
        let empty_model = br#"{"model":"","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(peek_requested_model(empty_model).unwrap().model, "");
        let dup_model =
            br#"{"model":123,"model":"qwen4","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(peek_requested_model(dup_model).unwrap().model, "qwen4");
        let dup_non_string = br#"{"model":"qwen4","model":123}"#;
        assert!(peek_requested_model(dup_non_string).is_none());

        let ascii_long = format!(
            r#"{{"model":"qwen4","max_output_tokens":128,"input":"{}"}}"#,
            "a".repeat(1200)
        );
        let cjk_long = format!(
            r#"{{"model":"qwen4","max_output_tokens":128,"input":"{}"}}"#,
            "中".repeat(400)
        );
        let peek_ascii = peek_requested_model(ascii_long.as_bytes()).unwrap();
        let peek_cjk = peek_requested_model(cjk_long.as_bytes()).unwrap();
        let est_ascii =
            estimate_request_tokens(ascii_long.as_bytes(), peek_ascii.explicit_decode_tokens);
        let est_cjk = estimate_request_tokens(cjk_long.as_bytes(), peek_cjk.explicit_decode_tokens);
        assert_eq!(est_ascii.decode_tokens, 128);
        assert_eq!(est_cjk.decode_tokens, 128);
        // Same ~1200 payload bytes: CJK carries higher token density (~2 B/tok) than ASCII (~4 B/tok).
        assert!(est_cjk.prefill_tokens > est_ascii.prefill_tokens);
    }

    #[test]
    fn private_image_url_classifier_and_parser_block_ssrf_targets() {
        // Non-public IPv4 ranges must be blocked.
        for addr in [
            "0.0.0.0",
            "0.1.2.3",
            "127.0.0.1",
            "127.255.255.254",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.127.255.254",
            "192.0.0.1",
            "192.0.2.1",
            "198.18.0.1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
        ] {
            let ip: IpAddr = addr.parse().unwrap();
            assert!(is_non_public_ip(ip), "expected non-public IPv4 {addr}");
        }

        // Public IPv4 addresses must be allowed.
        for addr in ["1.1.1.1", "8.8.8.8", "93.184.216.34", "100.128.0.1"] {
            let ip: IpAddr = addr.parse().unwrap();
            assert!(!is_non_public_ip(ip), "expected public IPv4 {addr}");
        }

        // Non-public IPv6 ranges (including IPv4-mapped & NAT64) must be blocked.
        for addr in [
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.5",
            "64:ff9b::10.0.0.1",
            "64:ff9b::169.254.169.254",
            "64:ff9b:1::10.0.0.1",
            "2002:0a00:0001::",
            "2002:7f00:0001::",
            "2002:a9fe:a9fe::",
            "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
            "100::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
            "2001:db8::1",
        ] {
            let ip: IpAddr = addr.parse().unwrap();
            assert!(is_non_public_ip(ip), "expected non-public IPv6 {addr}");
        }

        // Public IPv6 and public IPv4-mapped IPv6 must be allowed.
        for addr in [
            "2606:4700:4700::1111",
            "::ffff:1.1.1.1",
            "64:ff9b::1.1.1.1",
            "2002:0101:0101::",
        ] {
            let ip: IpAddr = addr.parse().unwrap();
            assert!(!is_non_public_ip(ip), "expected public IPv6 {addr}");
        }

        // URL parser rejects userinfo smuggling, non-HTTP schemes, control chars, and port 0.
        assert!(parse_http_url_target("http://public.example@127.0.0.1/img.png").is_err());
        assert!(parse_http_url_target("file:///etc/passwd").is_err());
        assert!(parse_http_url_target("http://example.com:0/img.png").is_err());
        assert!(parse_http_url_target("http://example.com/a b.png").is_err());
        assert!(parse_http_url_target("http://[::1/img.png").is_err());

        let v6 = parse_http_url_target("https://[2606:4700:4700::1111]:8443/a.png").unwrap();
        assert_eq!(v6.host, "2606:4700:4700::1111");
        assert_eq!(v6.port, 8443);

        // validate_and_pin_public_url blocks loopback & metadata literals directly.
        assert!(validate_and_pin_public_url("http://127.0.0.1:8080/x.png").is_err());
        assert!(validate_and_pin_public_url("http://169.254.169.254/latest/meta-data/").is_err());
        assert!(validate_and_pin_public_url("http://[::1]:8080/x.png").is_err());
        assert!(validate_and_pin_public_url("http://[::ffff:127.0.0.1]/x.png").is_err());
        // Public literal IP is allowed without needing a `--resolve` override.
        assert_eq!(
            validate_and_pin_public_url("https://1.1.1.1/img.png").unwrap(),
            None
        );
    }

    struct ScriptedDeepSeekEngine {
        next_events: Mutex<VecDeque<Vec<crate::engine::StreamEvent>>>,
        next_errors: Mutex<VecDeque<EngineError>>,
        last_params: Mutex<Option<GenerateParams>>,
        output_format: parsers::OutputFormat,
    }

    impl ScriptedDeepSeekEngine {
        fn new() -> Arc<Self> {
            Self::with_output_format(parsers::OutputFormat::DeepSeekV4)
        }

        fn with_output_format(output_format: parsers::OutputFormat) -> Arc<Self> {
            Arc::new(Self {
                next_events: Mutex::new(VecDeque::new()),
                next_errors: Mutex::new(VecDeque::new()),
                last_params: Mutex::new(None),
                output_format,
            })
        }

        fn push_error(&self, err: EngineError) {
            self.next_errors.lock().unwrap().push_back(err);
        }

        fn push_stream(&self, deltas: Vec<&str>, reason: crate::engine::FinishReason) {
            let mut events = Vec::with_capacity(deltas.len() + 2);
            events.push(crate::engine::StreamEvent::Admitted);
            for d in deltas {
                events.push(crate::engine::StreamEvent::Delta(d.to_string()));
            }
            events.push(crate::engine::StreamEvent::Finished {
                reason,
                usage: Usage::new(12, 8),
            });
            self.next_events.lock().unwrap().push_back(events);
        }

        fn take_last_params(&self) -> Option<GenerateParams> {
            self.last_params.lock().unwrap().take()
        }
    }

    struct ScriptedJob {
        events: VecDeque<crate::engine::StreamEvent>,
        error: Option<EngineError>,
    }

    impl crate::engine::Job for ScriptedJob {
        fn next_event(&mut self) -> Result<Option<crate::engine::StreamEvent>, EngineError> {
            if let Some(err) = self.error.take() {
                return Err(err);
            }
            Ok(self.events.pop_front())
        }
    }

    impl Engine for ScriptedDeepSeekEngine {
        fn submit(
            &self,
            params: GenerateParams,
            _cancel: CancelToken,
        ) -> Result<Box<dyn crate::engine::Job + Send>, Overloaded> {
            *self.last_params.lock().unwrap() = Some(params);
            if let Some(err) = self.next_errors.lock().unwrap().pop_front() {
                return Ok(Box::new(ScriptedJob {
                    events: VecDeque::new(),
                    error: Some(err),
                }));
            }
            let events = self
                .next_events
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_default()
                .into();
            Ok(Box::new(ScriptedJob {
                events,
                error: None,
            }))
        }

        fn sampling_defaults(&self) -> crate::engine::SamplingDefaults {
            crate::engine::SamplingDefaults {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                suffix_repetition_length: usize::MAX,
            }
        }

        fn context_size(&self) -> usize {
            512
        }

        fn output_format(&self) -> parsers::OutputFormat {
            self.output_format
        }
    }

    async fn post_json(app: &Router, path: &str, body: serde_json::Value) -> (StatusCode, String) {
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let req = axum::http::Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    fn dsml_parallel_payload_chunks() -> Vec<&'static str> {
        vec![
            "Check Tokyo ",
            "and Paris.</think>\nCalling tools.",
            "\n\n<｜DSML｜",
            " calls>\n<｜DSML｜ invoke name=\"get_weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_time\">\n",
            "<｜DSML｜ parameter name=\"tz\" string=\"true\">Europe/Paris</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"meta\" string=\"false\">{\"fmt\":\"24h\"}</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n",
        ]
    }

    fn parse_sse_data_events(raw_sse: &str) -> Vec<serde_json::Value> {
        raw_sse
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .filter(|data| !data.is_empty() && *data != "[DONE]")
            .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
            .collect()
    }

    #[tokio::test]
    async fn http_deepseek_v4_numeric_effort_and_parallel_tools_across_all_three_apis() {
        let engine = ScriptedDeepSeekEngine::new();
        let shared = Arc::new(Shared::new(
            engine.clone(),
            "ds-v4".to_string(),
            Limits::default(),
        ));
        let app = router(shared);
        let tools_openai = serde_json::json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}
        ]);
        let tools_flat = serde_json::json!([
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "function", "name": "get_time", "parameters": {"type": "object"}}
        ]);
        let tools_anthropic = serde_json::json!([
            {"name": "get_weather", "input_schema": {"type": "object"}},
            {"name": "get_time", "input_schema": {"type": "object"}}
        ]);

        // 1. OpenAI Chat Completions: non-streaming with integer `reasoning_effort: 50`
        engine.push_stream(
            dsml_parallel_payload_chunks(),
            crate::engine::FinishReason::Stop,
        );
        let (status, raw) = post_json(
            &app,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "ds-v4",
                "reasoning_effort": 50,
                "tools": tools_openai,
                "messages": [{"role": "user", "content": "weather & time"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "raw={raw}");
        let params = engine.take_last_params().unwrap();
        assert_eq!(params.reasoning_effort.as_deref(), Some("50"));
        assert_eq!(params.enable_thinking, None);
        let body: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body["choices"][0]["message"]["reasoning_content"],
            "Check Tokyo and Paris."
        );
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "Calling tools.\n\n"
        );
        let tcs = body["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap();
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["function"]["name"], "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                tcs[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            serde_json::json!({"city": "Tokyo", "days": 3})
        );
        assert_eq!(tcs[1]["function"]["name"], "get_time");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                tcs[1]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            serde_json::json!({"tz": "Europe/Paris", "meta": {"fmt": "24h"}})
        );

        // 1b. OpenAI Chat Completions: streaming SSE with `"xhigh"` and `0` disable
        engine.push_stream(
            dsml_parallel_payload_chunks(),
            crate::engine::FinishReason::Stop,
        );
        let (status, sse_raw) = post_json(
            &app,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "ds-v4",
                "stream": true,
                "reasoning_effort": "xhigh",
                "tools": tools_openai,
                "messages": [{"role": "user", "content": "weather & time"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("90")
        );
        assert!(sse_raw.contains("data: [DONE]"));
        let sse_events = parse_sse_data_events(&sse_raw);
        let streamed_calls: Vec<&serde_json::Value> = sse_events
            .iter()
            .filter_map(|ev| ev["choices"][0]["delta"]["tool_calls"].as_array())
            .flat_map(|arr| arr.iter())
            .collect();
        assert_eq!(streamed_calls.len(), 2);
        assert_eq!(streamed_calls[0]["function"]["name"], "get_weather");
        assert_eq!(streamed_calls[1]["function"]["name"], "get_time");
        assert!(sse_events
            .iter()
            .any(|ev| ev["choices"][0]["finish_reason"] == "tool_calls"));

        // `reasoning_effort: 0` disables thinking (`starts_in_thinking = false`).
        engine.push_stream(vec!["Direct text"], crate::engine::FinishReason::Stop);
        let (status, raw_off) = post_json(
            &app,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "ds-v4",
                "reasoning_effort": 0,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let off_params = engine.take_last_params().unwrap();
        assert_eq!(off_params.enable_thinking, Some(false));
        assert_eq!(off_params.reasoning_effort, None);
        let off_body: serde_json::Value = serde_json::from_str(&raw_off).unwrap();
        assert!(off_body["choices"][0]["message"]["reasoning_content"].is_null());
        assert_eq!(off_body["choices"][0]["message"]["content"], "Direct text");

        // 2. OpenAI Responses: non-streaming + streaming parallel tool calls + `reasoning.effort`
        engine.push_stream(
            dsml_parallel_payload_chunks(),
            crate::engine::FinishReason::Stop,
        );
        let (status, resp_raw) = post_json(
            &app,
            "/v1/responses",
            serde_json::json!({
                "model": "ds-v4",
                "reasoning": {"effort": 75},
                "tools": tools_flat,
                "input": "weather & time"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "resp_raw={resp_raw}");
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("75")
        );
        let resp_json: serde_json::Value = serde_json::from_str(&resp_raw).unwrap();
        let fc_items: Vec<&serde_json::Value> = resp_json["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call")
            .collect();
        assert_eq!(fc_items.len(), 2);
        assert_eq!(fc_items[0]["name"], "get_weather");
        assert_eq!(fc_items[1]["name"], "get_time");

        engine.push_stream(
            dsml_parallel_payload_chunks(),
            crate::engine::FinishReason::Stop,
        );
        let (status, resp_sse) = post_json(
            &app,
            "/v1/responses",
            serde_json::json!({
                "model": "ds-v4",
                "stream": true,
                "reasoning": {"effort": "max"},
                "tools": tools_flat,
                "input": "weather & time"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("100")
        );
        let resp_sse_events = parse_sse_data_events(&resp_sse);
        let sse_fcs: Vec<&serde_json::Value> = resp_sse_events
            .iter()
            .filter(|ev| {
                ev["type"] == "response.output_item.done" && ev["item"]["type"] == "function_call"
            })
            .collect();
        assert_eq!(sse_fcs.len(), 2);

        // 3. Anthropic Messages: non-streaming + streaming parallel tool calls + `output_config.effort`
        engine.push_stream(
            dsml_parallel_payload_chunks(),
            crate::engine::FinishReason::Stop,
        );
        let (status, ant_raw) = post_json(
            &app,
            "/v1/messages",
            serde_json::json!({
                "model": "ds-v4",
                "max_tokens": 256,
                "output_config": {"effort": 50},
                "tools": tools_anthropic,
                "messages": [{"role": "user", "content": "weather & time"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "ant_raw={ant_raw}");
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("50")
        );
        let ant_json: serde_json::Value = serde_json::from_str(&ant_raw).unwrap();
        assert_eq!(ant_json["stop_reason"], "tool_use");
        let tool_uses: Vec<&serde_json::Value> = ant_json["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|blk| blk["type"] == "tool_use")
            .collect();
        assert_eq!(tool_uses.len(), 2);
        assert_eq!(tool_uses[0]["name"], "get_weather");
        assert_eq!(
            tool_uses[0]["input"],
            serde_json::json!({"city": "Tokyo", "days": 3})
        );
        assert_eq!(tool_uses[1]["name"], "get_time");

        engine.push_stream(
            dsml_parallel_payload_chunks(),
            crate::engine::FinishReason::Stop,
        );
        let (status, ant_sse) = post_json(
            &app,
            "/v1/messages",
            serde_json::json!({
                "model": "ds-v4",
                "max_tokens": 256,
                "stream": true,
                "output_config": {"effort": "low"},
                "tools": tools_anthropic,
                "messages": [{"role": "user", "content": "weather & time"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("25")
        );
        let ant_sse_events = parse_sse_data_events(&ant_sse);
        let ant_tool_starts: Vec<&serde_json::Value> = ant_sse_events
            .iter()
            .filter(|ev| {
                ev["type"] == "content_block_start" && ev["content_block"]["type"] == "tool_use"
            })
            .collect();
        assert_eq!(ant_tool_starts.len(), 2);

        // 4. HTTP 400 rejections on invalid values across all three endpoints.
        for bad in [
            serde_json::json!(50.5),
            serde_json::json!(-1),
            serde_json::json!(101),
            serde_json::json!("101"),
            serde_json::json!("invalid"),
        ] {
            let (s_chat, _) = post_json(
                &app,
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "ds-v4",
                    "reasoning_effort": bad,
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            )
            .await;
            assert_eq!(s_chat, StatusCode::BAD_REQUEST, "chat bad={bad}");

            let (s_resp, _) = post_json(
                &app,
                "/v1/responses",
                serde_json::json!({
                    "model": "ds-v4",
                    "reasoning": {"effort": bad},
                    "input": "hi"
                }),
            )
            .await;
            assert_eq!(s_resp, StatusCode::BAD_REQUEST, "responses bad={bad}");

            let (s_ant, _) = post_json(
                &app,
                "/v1/messages",
                serde_json::json!({
                    "model": "ds-v4",
                    "max_tokens": 64,
                    "output_config": {"effort": bad},
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            )
            .await;
            assert_eq!(s_ant, StatusCode::BAD_REQUEST, "anthropic bad={bad}");
        }
    }

    #[tokio::test]
    async fn http_deepseek_v4_multimodal_routing_and_vision_disabled_400_across_all_three_apis() {
        let engine = ScriptedDeepSeekEngine::new();
        let shared = Arc::new(Shared::new(
            engine.clone(),
            "ds-v4".to_string(),
            Limits::default(),
        ));
        let app = router(shared);
        // Valid 1x1 RGB PNG encoded as base64.
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let data_url = format!("data:image/png;base64,{png_b64}");

        let chat_payload = serde_json::json!({
            "model": "ds-v4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }]
        });
        let responses_payload = serde_json::json!({
            "model": "ds-v4",
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {"type": "input_image", "image_url": data_url}
                ]
            }]
        });
        let anthropic_payload = serde_json::json!({
            "model": "ds-v4",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": png_b64
                    }}
                ]
            }]
        });

        // 1. Vision-enabled: all three APIs forward inline image parts cleanly under DeepSeekV4 parser.
        for (path, payload, label) in [
            ("/v1/chat/completions", &chat_payload, "chat"),
            ("/v1/responses", &responses_payload, "responses"),
            ("/v1/messages", &anthropic_payload, "anthropic"),
        ] {
            engine.push_stream(
                vec!["Looking at image.</think>A single pixel."],
                crate::engine::FinishReason::Stop,
            );
            let (status, raw) = post_json(&app, path, payload.clone()).await;
            assert_eq!(status, StatusCode::OK, "{label} raw={raw}");
            let params = engine.take_last_params().expect("captured params");
            let visual_count = params
                .messages
                .iter()
                .flat_map(|m| m.content.parts().iter())
                .filter(|p| matches!(p, crate::engine::ContentPart::Visual(_)))
                .count();
            assert_eq!(visual_count, 1, "{label} must forward 1 visual part");
        }

        // 2. Vision-disabled: engine InvalidRequest maps to HTTP 400 across all three APIs.
        let disabled_msg = "DeepSeek-V4.1-Flash vision is unavailable: no compatible deepseek41v mmproj loaded (or --no-vision is set)";
        for (path, payload, label) in [
            ("/v1/chat/completions", &chat_payload, "chat"),
            ("/v1/responses", &responses_payload, "responses"),
            ("/v1/messages", &anthropic_payload, "anthropic"),
        ] {
            engine.push_error(EngineError {
                kind: crate::engine::EngineErrorKind::InvalidRequest,
                message: disabled_msg.to_string(),
            });
            let (status, raw) = post_json(&app, path, payload.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{label} raw={raw}");
            assert!(
                raw.contains("vision is unavailable"),
                "{label} error must surface vision refusal: {raw}"
            );
        }
    }

    #[tokio::test]
    async fn http_large_inline_image_passes_up_to_32_mib_while_smuggled_text_fails_at_1_mib() {
        let engine = ScriptedDeepSeekEngine::new();
        let shared = Arc::new(Shared::new(
            engine.clone(),
            "ds-v4".to_string(),
            Limits::default(),
        ));
        let app = router(shared);

        // Build a valid base64 payload > 1 MiB (1.2 MiB decoded -> ~1.6 MiB base64)
        // mirroring multi-MiB MMMU-Pro inline PNGs.
        let raw_png_like = {
            let mut v = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
            v.resize(1_200_000, 0x42);
            v
        };
        let b64 = {
            const TABLE: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity(raw_png_like.len().div_ceil(3) * 4);
            for chunk in raw_png_like.chunks(3) {
                let b0 = u32::from(chunk[0]);
                let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
                let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
                out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
                out.push(if chunk.len() > 1 {
                    TABLE[((n >> 6) & 0x3f) as usize] as char
                } else {
                    '='
                });
                out.push(if chunk.len() > 2 {
                    TABLE[(n & 0x3f) as usize] as char
                } else {
                    '='
                });
            }
            out
        };
        assert!(b64.len() > Limits::default().max_body_bytes);
        let data_url = format!("data:image/png;base64,{b64}");

        let chat_payload = serde_json::json!({
            "model": "ds-v4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }]
        });
        let responses_payload = serde_json::json!({
            "model": "ds-v4",
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {"type": "input_image", "image_url": data_url}
                ]
            }]
        });
        let anthropic_payload = serde_json::json!({
            "model": "ds-v4",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": b64
                    }}
                ]
            }]
        });

        // 1. >1 MiB inline image passes across Chat, Responses, Anthropic Messages, and count_tokens.
        for (path, payload, label) in [
            ("/v1/chat/completions", &chat_payload, "chat"),
            ("/v1/responses", &responses_payload, "responses"),
            ("/v1/messages", &anthropic_payload, "anthropic"),
        ] {
            engine.push_stream(vec!["OK"], crate::engine::FinishReason::Stop);
            let (status, raw) = post_json(&app, path, payload.clone()).await;
            assert_eq!(status, StatusCode::OK, "{label} raw={raw}");
        }
        let (ct_status, ct_raw) =
            post_json(&app, "/v1/messages/count_tokens", anthropic_payload.clone()).await;
        assert_eq!(ct_status, StatusCode::OK, "count_tokens raw={ct_raw}");

        // 2. Smuggled >1 MiB plain-text containing `"image_url"` / `data:image/png` in prose
        //    is caught by Phase 3 post-parse verification and rejected at 1 MiB (413).
        let smuggled = format!(
            "prose mentioning \"image_url\" and data:image/png {}",
            "a".repeat(1_200_000)
        );
        for (path, payload, label) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "ds-v4", "messages": [{"role": "user", "content": smuggled}]}),
                "chat",
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "ds-v4", "input": smuggled}),
                "responses",
            ),
            (
                "/v1/messages",
                serde_json::json!({"model": "ds-v4", "max_tokens": 32, "messages": [{"role": "user", "content": smuggled}]}),
                "anthropic",
            ),
        ] {
            let (status, raw) = post_json(&app, path, payload).await;
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{label} raw={raw}");
            assert!(
                raw.contains("1048576"),
                "{label} must report 1 MiB text limit: {raw}"
            );
        }

        // 3. Inline image exceeding configured max_image_body_bytes fails with 413 naming that limit.
        let tight_cap = 1_400_000usize;
        let tight_shared = Arc::new(
            Shared::new(engine, "ds-v4".to_string(), Limits::default())
                .with_max_image_body_bytes(tight_cap),
        );
        let tight_app = router(tight_shared);
        let (status, raw) = post_json(&tight_app, "/v1/chat/completions", chat_payload).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "tight raw={raw}");
        assert!(
            raw.contains(&tight_cap.to_string()),
            "tight cap error must name {tight_cap}: {raw}"
        );
    }

    #[tokio::test]
    async fn http_qwen4_medium_effort_think_xml_tools_and_multimodal_across_all_three_apis() {
        let engine = ScriptedDeepSeekEngine::with_output_format(parsers::OutputFormat::Qwen4);
        let shared = Arc::new(Shared::new(
            engine.clone(),
            "qwen4exp".to_string(),
            Limits::default(),
        ));
        let app = router(shared);

        let tools_openai = serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"}
                        }
                    }
                }
            }
        ]);
        let tools_flat = serde_json::json!([
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        ]);
        let tools_anthropic = serde_json::json!([
            {
                "name": "get_weather",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        ]);

        let xml_tool_chunks = || {
            vec![
                "Check Tokyo ",
                "weather.</think>\nCalling tool.\n",
                "<tool_call>\n<function=get_weather>\n",
                "<parameter=city>Tokyo</parameter>\n",
                "<parameter=days>3</parameter>\n",
                "</function>\n</tool_call>",
            ]
        };

        // 1. OpenAI Chat Completions: non-streaming + streaming with `reasoning_effort = "medium"`.
        engine.push_stream(xml_tool_chunks(), crate::engine::FinishReason::Stop);
        let (status, raw) = post_json(
            &app,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen4exp",
                "reasoning_effort": "medium",
                "tools": tools_openai,
                "messages": [{"role": "user", "content": "weather in Tokyo"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "raw={raw}");
        let params = engine.take_last_params().unwrap();
        assert_eq!(params.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(params.enable_thinking, None);
        let body: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body["choices"][0]["message"]["reasoning_content"],
            "Check Tokyo weather."
        );
        assert_eq!(body["choices"][0]["message"]["content"], "Calling tool.\n");
        let tcs = body["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0]["function"]["name"], "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                tcs[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            serde_json::json!({"city": "Tokyo", "days": 3})
        );

        engine.push_stream(xml_tool_chunks(), crate::engine::FinishReason::Stop);
        let (status, sse_raw) = post_json(
            &app,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen4exp",
                "stream": true,
                "reasoning_effort": "medium",
                "tools": tools_openai,
                "messages": [{"role": "user", "content": "weather in Tokyo"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("medium")
        );
        let sse_events = parse_sse_data_events(&sse_raw);
        let streamed_calls: Vec<&serde_json::Value> = sse_events
            .iter()
            .filter_map(|ev| ev["choices"][0]["delta"]["tool_calls"].as_array())
            .flat_map(|arr| arr.iter())
            .collect();
        assert_eq!(streamed_calls.len(), 1);
        assert_eq!(streamed_calls[0]["function"]["name"], "get_weather");

        // 2. OpenAI Responses: `reasoning.effort = "medium"` + `<think>` + XML `<tool_call>`.
        engine.push_stream(xml_tool_chunks(), crate::engine::FinishReason::Stop);
        let (status, resp_raw) = post_json(
            &app,
            "/v1/responses",
            serde_json::json!({
                "model": "qwen4exp",
                "reasoning": {"effort": "medium"},
                "tools": tools_flat,
                "input": "weather in Tokyo"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "resp_raw={resp_raw}");
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("medium")
        );
        let resp_json: serde_json::Value = serde_json::from_str(&resp_raw).unwrap();
        let fc_items: Vec<&serde_json::Value> = resp_json["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call")
            .collect();
        assert_eq!(fc_items.len(), 1);
        assert_eq!(fc_items[0]["name"], "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(fc_items[0]["arguments"].as_str().unwrap())
                .unwrap(),
            serde_json::json!({"city": "Tokyo", "days": 3})
        );

        // 3. Anthropic Messages: `output_config.effort = "medium"` + `<think>` + XML `<tool_call>`.
        engine.push_stream(xml_tool_chunks(), crate::engine::FinishReason::Stop);
        let (status, ant_raw) = post_json(
            &app,
            "/v1/messages",
            serde_json::json!({
                "model": "qwen4exp",
                "max_tokens": 256,
                "output_config": {"effort": "medium"},
                "tools": tools_anthropic,
                "messages": [{"role": "user", "content": "weather in Tokyo"}]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "ant_raw={ant_raw}");
        assert_eq!(
            engine
                .take_last_params()
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("medium")
        );
        let ant_json: serde_json::Value = serde_json::from_str(&ant_raw).unwrap();
        assert_eq!(ant_json["stop_reason"], "tool_use");
        let thinking_blocks: Vec<&serde_json::Value> = ant_json["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|blk| blk["type"] == "thinking")
            .collect();
        assert_eq!(thinking_blocks.len(), 1);
        assert_eq!(thinking_blocks[0]["thinking"], "Check Tokyo weather.");
        let tool_uses: Vec<&serde_json::Value> = ant_json["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|blk| blk["type"] == "tool_use")
            .collect();
        assert_eq!(tool_uses.len(), 1);
        assert_eq!(tool_uses[0]["name"], "get_weather");
        assert_eq!(
            tool_uses[0]["input"],
            serde_json::json!({"city": "Tokyo", "days": 3})
        );

        // 4. Multimodal image forwarding across all three APIs under `OutputFormat::Qwen4`.
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let data_url = format!("data:image/png;base64,{png_b64}");
        let payloads = [
            (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "qwen4exp",
                    "reasoning_effort": "medium",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": data_url}}
                        ]
                    }]
                }),
                "chat",
            ),
            (
                "/v1/responses",
                serde_json::json!({
                    "model": "qwen4exp",
                    "reasoning": {"effort": "medium"},
                    "input": [{
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "describe"},
                            {"type": "input_image", "image_url": data_url}
                        ]
                    }]
                }),
                "responses",
            ),
            (
                "/v1/messages",
                serde_json::json!({
                    "model": "qwen4exp",
                    "max_tokens": 64,
                    "output_config": {"effort": "medium"},
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image", "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": png_b64
                            }}
                        ]
                    }]
                }),
                "anthropic",
            ),
        ];
        for (path, payload, label) in payloads {
            engine.push_stream(
                vec!["Inspecting pixel.</think>A single pixel."],
                crate::engine::FinishReason::Stop,
            );
            let (status, raw) = post_json(&app, path, payload).await;
            assert_eq!(status, StatusCode::OK, "{label} raw={raw}");
            let captured = engine.take_last_params().expect("captured params");
            assert_eq!(
                captured.reasoning_effort.as_deref(),
                Some("medium"),
                "{label} must preserve medium reasoning effort"
            );
            let visual_count = captured
                .messages
                .iter()
                .flat_map(|m| m.content.parts().iter())
                .filter(|p| matches!(p, crate::engine::ContentPart::Visual(_)))
                .count();
            assert_eq!(visual_count, 1, "{label} must forward 1 visual part");
        }
    }
}
