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
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Response, Sse};
use axum::routing::{get, post};
use axum::Router;
use tokio_stream::Stream;

use crate::anthropic::{self, AnthropicError, AnthropicSseState};
use crate::engine::{
    CancelToken, DecisionEngine, Engine, EngineError, EngineErrorKind, GenerateParams, Job,
    ModelKind, ModelRouter, Overloaded, RequestTokenEstimate, ResolveModelError, ResolvedModel,
    SingleModelRouter, SystemOneImageInput, SystemOneRequest, Usage,
};
use crate::error::ApiError;
use crate::parsers::{self, Assembler, OutEvent, ToolError};
use crate::protocol::{self, AssistantMessage, CompletionStop, ResolvedToolChoice};
use crate::responses::{self, ResponsesSseState};
use crate::systemone::{self, SystemOneError, SYSTEMONE_MAX_BODY_BYTES};
use crate::timing::{RequestTimer, TimedJob, Timings};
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
    /// Maximum accepted HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Optional parser output-format override (used by single-model tests).
    output_format_override: Option<parsers::OutputFormat>,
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
    }

    /// Construct shared HTTP state backed by a dynamic multi-model [`ModelRouter`].
    pub fn with_router(router: Arc<dyn ModelRouter>, max_body_bytes: usize) -> Self {
        Self {
            router,
            max_body_bytes,
            output_format_override: None,
            shutdown: AtomicBool::new(false),
            active: Mutex::new(Vec::new()),
            keep_alive_us: AtomicU64::new(DEFAULT_KEEP_ALIVE_INTERVAL.as_micros() as u64),
        }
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
            post(chat).fallback(chat_method_not_allowed),
        )
        .route(
            "/v1/messages",
            post(messages).fallback(messages_method_not_allowed),
        )
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens).fallback(messages_method_not_allowed),
        )
        .route(
            "/v1/responses",
            post(responses_handler).fallback(chat_method_not_allowed),
        )
        .route(
            "/v1/systemone",
            post(systemone_handler)
                .fallback(systemone_method_not_allowed)
                .layer(DefaultBodyLimit::max(systemone_max_body_bytes)),
        )
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(middleware::from_fn(
            move |req: Request, next: Next| async move {
                let path = req.uri().path();
                let is_anthropic = path.starts_with("/v1/messages");
                let is_systemone = path == "/v1/systemone";
                let response = next.run(req).await;
                if response.status() == StatusCode::PAYLOAD_TOO_LARGE {
                    if is_systemone {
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

fn request_starts_in_thinking(params: &GenerateParams) -> bool {
    params.enable_thinking != Some(false)
        && !matches!(
            params.reasoning_effort.as_deref(),
            Some("no_think" | "none")
        )
}

async fn chat(State(shared): State<Arc<Shared>>, body: Bytes) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return error_response(&ApiError::shutting_down());
    }
    let Some(peeked) = peek_requested_model(&body) else {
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
    let request = match protocol::parse_chat_request_for_format(
        &body,
        &resolved.id,
        &resolved.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error_response(&error),
    };
    let wants_stream = request.stream;
    let include_usage = request
        .stream_options
        .and_then(|opts| opts.include_usage)
        .unwrap_or(true);
    let filtered_tools = request.filtered_tools();
    let choice = request.tool_choice.clone();
    let params = request.into_generate();
    // The template treats an unset thinking switch as enabled, and its
    // generation prompt then opens `<think>` / `<think:opensource>` — so the
    // output starts in reasoning when neither `enable_thinking` nor
    // `reasoning_effort` explicitly disables thinking.
    let starts_in_thinking = request_starts_in_thinking(&params);
    let model_id = resolved.id;
    let created = resolved.created;
    let Ok(engine) = resolved.runtime.into_generation() else {
        return error_response(&model_kind_mismatch_error(
            &model_id,
            ModelKind::Decision,
            ModelKind::Generation,
        ));
    };

    let (receiver, cancel) = match start_generation(
        &shared,
        engine,
        output_format,
        resolved.lease,
        params,
        filtered_tools,
        choice,
        starts_in_thinking,
        wants_stream,
    )
    .await
    {
        Ok(started) => started,
        Err(error) => return error_response(&error),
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

async fn messages(State(shared): State<Arc<Shared>>, body: Bytes) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return AnthropicError::from_api_error(&ApiError::shutting_down()).into_response();
    }
    let Some(peeked) = peek_requested_model(&body) else {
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
    let request = match anthropic::parse_messages_request_for_format(
        &body,
        &resolved.id,
        &resolved.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let wants_stream = request.stream;
    let estimated_input_tokens = request.estimated_input_tokens;
    let filtered_tools = request.filtered_tools();
    let choice = request.tool_choice.clone();
    let params = request.into_generate();
    let starts_in_thinking = request_starts_in_thinking(&params);
    let model = resolved.id;
    let Ok(engine) = resolved.runtime.into_generation() else {
        return AnthropicError::from_api_error(&model_kind_mismatch_error(
            &model,
            ModelKind::Decision,
            ModelKind::Generation,
        ))
        .into_response();
    };

    let (receiver, cancel) = match start_generation(
        &shared,
        engine,
        output_format,
        resolved.lease,
        params,
        filtered_tools,
        choice,
        starts_in_thinking,
        wants_stream,
    )
    .await
    {
        Ok(started) => started,
        Err(error) => return AnthropicError::from_api_error(&error).into_response(),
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

async fn count_tokens(State(shared): State<Arc<Shared>>, body: Bytes) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return AnthropicError::from_api_error(&ApiError::shutting_down()).into_response();
    }
    let Some(peeked) = peek_requested_model(&body) else {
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
    json_response(
        StatusCode::OK,
        serde_json::json!({ "input_tokens": request.estimated_input_tokens }).to_string(),
    )
}

async fn responses_handler(State(shared): State<Arc<Shared>>, body: Bytes) -> Response {
    if shared.shutdown.load(Ordering::SeqCst) {
        return error_response(&ApiError::shutting_down());
    }
    let Some(peeked) = peek_requested_model(&body) else {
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
    let request = match responses::parse_responses_request_for_format(
        &body,
        &resolved.id,
        &resolved.limits,
        output_format,
    ) {
        Ok(request) => request,
        Err(error) => return error_response(&error),
    };
    let wants_stream = request.stream;
    let filtered_tools = request.filtered_tools();
    let tool_namespaces = request.tool_namespaces.clone();
    let choice = request.tool_choice.clone();
    let params = request.into_generate();
    let starts_in_thinking = request_starts_in_thinking(&params);
    let created_at = resolved.created;
    let model = resolved.id;
    let Ok(engine) = resolved.runtime.into_generation() else {
        return error_response(&model_kind_mismatch_error(
            &model,
            ModelKind::Decision,
            ModelKind::Generation,
        ));
    };

    let (receiver, cancel) = match start_generation(
        &shared,
        engine,
        output_format,
        resolved.lease,
        params,
        filtered_tools,
        choice,
        starts_in_thinking,
        wants_stream,
    )
    .await
    {
        Ok(started) => started,
        Err(error) => return error_response(&error),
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
    if let Err(error) = resolve_systemone_image_references(&mut request).await {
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
    let Ok(decision_engine) = resolved.runtime.into_decision() else {
        return SystemOneError::from_api_error(&model_kind_mismatch_error(
            &model_id,
            ModelKind::Generation,
            ModelKind::Decision,
        ))
        .into_response();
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

/// Maximum number of remote `http(s)://` image references allowed in a single
/// `/v1/systemone` request.
const MAX_SYSTEMONE_URL_IMAGES: usize = 16;
/// Aggregate wall-clock budget across all remote image URL fetches in one
/// `/v1/systemone` request.
const SYSTEMONE_URL_FETCH_DEADLINE: Duration = Duration::from_secs(30);

async fn resolve_systemone_image_references(
    request: &mut SystemOneRequest,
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
    if refs.is_empty() {
        return Ok(());
    }
    if refs.len() > MAX_SYSTEMONE_URL_IMAGES {
        return Err(SystemOneError::bad_request(format!(
            "too many remote image URLs ({}); at most {MAX_SYSTEMONE_URL_IMAGES} per request",
            refs.len()
        )));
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
                fetch_visual_reference_with_timeout(&url, &per_req_secs).map_err(|reason| {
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

fn is_supported_image_header(bytes: &[u8]) -> bool {
    systemone::detect_image_media_type(bytes).is_some()
}

fn fetch_visual_reference(url: &str) -> Result<Vec<u8>, String> {
    fetch_visual_reference_with_timeout(url, VISUAL_FETCH_MAX_TIME_SECS)
}

fn fetch_visual_reference_with_timeout(url: &str, max_time_secs: &str) -> Result<Vec<u8>, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("only http:// and https:// visual URLs are supported".to_string());
    }
    let max_size_str = MAX_VISUAL_REFERENCE_BYTES.to_string();
    let mut child = Command::new("/usr/bin/curl")
        .args([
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
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("failed to launch /usr/bin/curl: {error}"))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "missing stdout pipe from /usr/bin/curl".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "missing stderr pipe from /usr/bin/curl".to_string())?;

    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.take(4096).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    let mut bytes = Vec::new();
    let read_result = stdout
        .by_ref()
        .take((MAX_VISUAL_REFERENCE_BYTES + 1) as u64)
        .read_to_end(&mut bytes);
    if bytes.len() > MAX_VISUAL_REFERENCE_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        let _ = stderr_handle.join();
        return Err(format!(
            "image payload exceeds the {} MiB limit",
            MAX_VISUAL_REFERENCE_BYTES / (1024 * 1024)
        ));
    }
    let status = child
        .wait()
        .map_err(|error| format!("failed waiting for /usr/bin/curl: {error}"))?;
    let err_text = stderr_handle.join().unwrap_or_default();
    if let Err(error) = read_result {
        return Err(format!("failed reading image response: {error}"));
    }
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

async fn resolve_visual_references(
    messages: &mut [crate::engine::Message],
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
            let bytes = fetch_visual_reference(&url).map_err(|reason| {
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

/// Shared submission, visual preflight, and blocking producer spawn for every
/// generation endpoint.
#[allow(clippy::too_many_arguments)]
async fn start_generation(
    shared: &Arc<Shared>,
    engine: Arc<dyn Engine>,
    output_format: parsers::OutputFormat,
    lease: Option<Box<dyn Send + Sync>>,
    mut params: GenerateParams,
    filtered_tools: Vec<crate::engine::ToolSpec>,
    choice: ResolvedToolChoice,
    starts_in_thinking: bool,
    wants_stream: bool,
) -> Result<(tokio::sync::mpsc::Receiver<StreamItem>, CancelToken), ApiError> {
    // The clock starts when the request reaches the handler, so the time to
    // first token is measured against the request rather than against the
    // engine's own admission.
    let timer = RequestTimer::start();
    // Resolve any remote `http(s)://` visual URLs into inline bytes at the
    // HTTP boundary before engine admission.
    resolve_visual_references(&mut params.messages).await?;
    // Visual requests get a synchronous preflight: the engine's admission
    // can refuse a request before the first token, and a 400 with the
    // engine's named limit and demand is the only way the client can
    // downscale its input. A text request bypasses the preflight
    // completely — its byte-path is unchanged.
    let has_visual = params.messages.iter().any(|message| {
        use crate::engine::ContentPart;
        message
            .content
            .parts()
            .iter()
            .any(|part| matches!(part, ContentPart::Visual(_)))
    });

    let ignore_eos = params.ignore_eos;
    let cancel: CancelToken = Arc::new(AtomicBool::new(false));
    let submitted = {
        let cancel = cancel.clone();
        tokio::task::spawn_blocking(move || engine.submit(params, cancel)).await
    };
    let job = match submitted {
        Ok(Ok(job)) => job,
        Ok(Err(Overloaded)) => return Err(ApiError::overloaded()),
        Err(join_error) => {
            return Err(ApiError::internal(format!(
                "the engine task failed: {join_error}"
            )));
        }
    };
    // The wrapper marks the clock when the first sampled token arrives. It
    // sits on the stream rather than on one code path, so the visual
    // preflight and the producer mark the same instant.
    let mut job = TimedJob::new(job, timer.clone());

    if has_visual {
        if let Some(preflight_error) = preflight_visual(&mut job, &cancel, shared) {
            return Err(preflight_error);
        }
    }

    let guard = ActiveGuard::register(shared.clone(), cancel.clone(), lease);
    let (sender, receiver) = tokio::sync::mpsc::channel::<StreamItem>(STREAM_BUFFER_EVENTS);

    if wants_stream && sender.send(StreamItem::Role).await.is_err() {
        return Err(ApiError::internal(
            "the client stream closed before the first event".to_string(),
        ));
    }

    let assembler = Assembler::new(
        filtered_tools,
        choice,
        parsers::parser_for_format(output_format, starts_in_thinking),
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

/// Synchronous preflight: pull the first event off the job and decide
/// whether the visual request is rejected by admission. Returns
/// `Some(response)` when a 400 / shutdown response must be sent now;
/// `None` when the first event is in-band (a delta, a finish, an empty
/// stream, or an error kind that is not a client fault) and the
/// producer should proceed.
///
/// D4: no timeout. The wait is bounded only by `cancel` and `shutdown`.
/// Slow admission turns into a slow TTFB; the only way to short-circuit
/// it is a client disconnect, which `was_cancelled` already detects.
///
/// `kind: Cancelled` alone does **not** route the request to
/// `shutting_down` (R2b F1 fix). The same principle is stated on the
/// producer's mid-stream `Err` arm: the `Cancelled` variant from the
/// engine does not necessarily mean the *client* cancelled — a closed
/// driven stream or a stream that ended without a finish is also
/// reported as `Cancelled` by the bridge. Only the cancel token (or a
/// shutdown signal) carries the truth about the client, so the gate
/// stays on `cancel || shutdown` alone. Without this, a client that
/// gets a 503 from a 200-equivalent request would be told the server
/// is shutting down when it is not.
fn preflight_visual(job: &mut TimedJob, cancel: &CancelToken, shared: &Shared) -> Option<ApiError> {
    let first = job.next_event();
    match first {
        Ok(Some(crate::engine::StreamEvent::Delta(_)))
        | Ok(Some(crate::engine::StreamEvent::Finished { .. }))
        | Ok(None) => {
            // Admission passed (or the engine finished before a delta);
            // replay this event to the producer. The `first` is an
            // `Ok(...)`; box it back up so the wrapper can replay it
            // without losing the inner value.
            job_boxed_with_first(job, first);
            None
        }
        Err(failure) => {
            // Client-side cancel or server shutdown is the only thing
            // that turns `kind: Cancelled` into a real cancel/shutdown
            // response. Without the `cancel` / `shutdown` check, an
            // engine that simply reports a closed stream (the
            // `Driven` receiver going `Disconnected`, for example)
            // would surface as a misleading 503.
            let client_cancelled =
                cancel.load(Ordering::SeqCst) || shared.shutdown.load(Ordering::SeqCst);
            if matches!(failure.kind, EngineErrorKind::Cancelled) && client_cancelled {
                return Some(ApiError::shutting_down());
            }
            match failure.kind {
                EngineErrorKind::InvalidRequest
                | EngineErrorKind::Unsupported
                | EngineErrorKind::PromptTooLong => {
                    // 400 with the engine's named message. The `param`
                    // is `messages` because admission cannot point at
                    // a specific request field; the engine's text
                    // already names the limit and the demand (D5).
                    Some(ApiError::invalid_value("messages", failure.message))
                }
                // Cancelled (no client cancel / no shutdown), Device,
                // NoCandidates, Tokenizer: the producer's mid-stream
                // path is the right place for these, so replay the
                // failure there. The end result is 500, emitted
                // through the SSE / collected path rather than a
                // synchronous 400.
                _ => {
                    job_boxed_with_first(job, Err(failure));
                    None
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
        ToolError::UnknownTool(name) => ApiError::unknown_tool_call(name),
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
        Err(CollectedFailure::Failed { code, message, .. }) => {
            error_response(&ApiError::server(code, message))
        }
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
            StreamItem::Failed { code, message, .. } => protocol::stream_error_json(&message, code),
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
}
